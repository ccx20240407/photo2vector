"""找字（可选，研究分支，默认关闭）：两个很小的模型回答「照片里哪里有字、读得出是什么」，给自动放大（backend/local_sketch.py）用。只用 CPU。

- PP-OCRv4 检测（4.7 MB）：每个像素像不像字，连成一条条。它会把猫眼、咖啡杯也当成字；
- PP-OCRv4 识别（10.9 MB，中英文）：把每一条拉平了读一遍。读得出、有把握的才算字——这就把误报去掉了；
  读不出的字（太小、太花）放大了也画不清，本来就不必管。
模型都出自 PaddleOCR（Apache-2.0，可以随项目分发），ONNX 版来自 RapidOCR 的安装包。文件不进仓库，用
backend/fetch_models.py --model text 下载（核对 SHA-256）到 models/text/，或用环境变量 P2V_TEXT_DIR 指定目录。另需 onnxruntime。"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DETECT, READ = "ch_PP-OCRv4_det_infer.onnx", "ch_PP-OCRv4_rec_infer.onnx"
FILES = (DETECT, READ)

_SHORT, _LONG = 736, 1600  # 检测时短边放到这么大，长边不超过后者
_PIXEL, _LINE = 0.30, 0.50  # 像素算字的把握；一条的平均把握
_GROW = 1.6  # 模型给的是缩过一圈的字，按面积和周长的比往外扩回来
_TALL = 48  # 识别时每一条的高
_WIDE = 960  # 识别时最宽

_LOCK = threading.Lock()
_NETS: dict = {}


class Unavailable(RuntimeError):
    """找字用不了（缺运行库、缺模型文件，或文件读不了）。消息说明缺什么。"""


def model_dir() -> Path:
    given = os.environ.get("P2V_TEXT_DIR", "").strip()
    return Path(given) if given else ROOT / "models" / "text"


def status() -> dict:
    """{"ready": 能不能用, "reason": 不能用时缺什么}。不加载模型。"""
    import importlib.util

    if importlib.util.find_spec("onnxruntime") is None:
        return {"ready": False, "reason": "没有安装 onnxruntime：pip install onnxruntime"}
    folder = model_dir()
    missing = [name for name in FILES if not (folder / name).is_file()]
    if missing:
        return {"ready": False, "reason": f"{folder} 里没有模型文件 {', '.join(missing)}：先运行 python backend/fetch_models.py --model text"}
    return {"ready": True, "reason": ""}


def _nets() -> tuple:
    state = status()
    if not state["ready"]:
        raise Unavailable(state["reason"])
    folder = model_dir()
    key = str(folder)
    if key not in _NETS:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.enable_cpu_mem_arena = False  # 不留着大块内存不还：一张图只跑一次，慢不了多少
        try:
            detect, read = (ort.InferenceSession(str(folder / name), options, providers=["CPUExecutionProvider"]) for name in FILES)
            letters = ["", *read.get_modelmeta().custom_metadata_map["character"].splitlines(), " "]  # 第 0 个是「这里没有字」
        except Exception as error:  # 文件坏了时各家抛的异常不一样
            raise Unavailable(f"{folder} 里的模型文件读不了，删掉后重新下载：{str(error).splitlines()[0][:200]}") from error
        _NETS.clear()
        _NETS[key] = (detect, read, letters)
    return _NETS[key]


def _ready(bgr: np.ndarray) -> np.ndarray:
    return ((bgr.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]


def find(rgb: np.ndarray) -> list[dict]:
    """照片（uint8 RGB，任意尺寸）→ [{"text", "score", "quad"}]，从大到小。quad：四个角（左上起顺时针），相对坐标；
    score：读的把握（每个字的平均）。读不出的也列着，text 为空；要不要用由调用的人看 score 和 text 定。"""
    rgb = np.ascontiguousarray(np.asarray(rgb)[..., :3])
    height, width = rgb.shape[:2]
    scale = min(max(_SHORT / min(height, width), 1.0), _LONG / max(height, width))
    size = tuple(max(32, round(side * scale / 32) * 32) for side in (width, height))
    with _LOCK:
        detect, read, letters = _nets()
        image = cv2.resize(rgb[..., ::-1], size, interpolation=cv2.INTER_LINEAR if scale >= 1 else cv2.INTER_AREA)
        soft = detect.run(None, {detect.get_inputs()[0].name: _ready(image)})[0][0, 0]
        out = []
        for quad in _lines(soft):
            points = quad / np.array(size, np.float32) * np.array([width, height], np.float32)
            text, score = _read(read, letters, _flat(rgb, points))
            out.append({"text": text, "score": score, "quad": points / np.array([width, height], np.float32)})
    return sorted(out, key=lambda item: -cv2.contourArea(item["quad"].astype(np.float32)))


def _lines(soft: np.ndarray) -> list[np.ndarray]:
    """像不像字的图 → 一条条的四个角（左上起顺时针）。"""
    solid = cv2.dilate((soft > _PIXEL).astype(np.uint8), np.ones((2, 2), np.uint8))
    out = []
    for contour in cv2.findContours(solid, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        middle, (w, h), angle = cv2.minAreaRect(contour)
        if min(w, h) < 3:
            continue
        inside = np.zeros(soft.shape, np.uint8)
        cv2.fillPoly(inside, [cv2.boxPoints((middle, (w, h), angle)).astype(np.int32)], 1)
        if float(soft[inside > 0].mean()) < _LINE:
            continue
        grow = _GROW * w * h / (w + h)
        corners = cv2.boxPoints((middle, (w + grow, h + grow), angle))
        across = corners[np.argsort(corners[:, 0])]
        (a, d), (b, c) = across[:2][np.argsort(across[:2, 1])], across[2:][np.argsort(across[2:, 1])]
        out.append(np.array([a, b, c, d], np.float32))
    return out


def _flat(rgb: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """把一条字拉平、放正（竖着的横过来）。"""
    wide = max(np.linalg.norm(quad[0] - quad[1]), np.linalg.norm(quad[3] - quad[2]), 4.0)
    tall = max(np.linalg.norm(quad[0] - quad[3]), np.linalg.norm(quad[1] - quad[2]), 4.0)
    if tall > 1.5 * wide:
        quad, wide, tall = np.roll(quad, 1, axis=0), tall, wide
    size = (int(np.clip(round(wide * _TALL / tall), 16, _WIDE)), _TALL)
    corners = np.array([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]], np.float32)
    return cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(quad.astype(np.float32), corners), size, flags=cv2.INTER_AREA if tall > _TALL else cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def _read(network, letters: list[str], strip: np.ndarray) -> tuple[str, float]:
    """一条字 → (读出来的, 每个字的平均把握)。"""
    chances = network.run(None, {network.get_inputs()[0].name: _ready(strip[..., ::-1])})[0][0]
    best = chances.argmax(axis=1)
    new = (best > 0) & np.concatenate([[True], best[1:] != best[:-1]])
    if not new.any():
        return "", 0.0
    return "".join(letters[k] if k < len(letters) else "" for k in best[new]), float(chances[np.flatnonzero(new), best[new]].mean())
