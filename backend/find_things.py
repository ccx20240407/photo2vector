"""圈东西（可选，研究分支，默认关闭）：两个很小的模型回答「画面里有哪些东西、各占哪些像素」，给 local_sketch.py 整理成草稿。只用 CPU。

- YOLOE-11s-seg-pf（Ultralytics 发布，40 MB）：不用给提示词，自己从 4585 个词里认；长边 640 跑一次，约 0.1 秒。
  它先判断每个位置有没有东西（seen），再拿那里的特征去乘词表找名字——所以只有几百处要查词表。
- MediaPipe Selfie Multiclass（Google，16 MB）：把一个人的方框分成头发、皮肤、脸、衣服、配饰，每个人约 0.03 秒。
模型文件不进仓库，用 backend/fetch_models.py --model things 下载（核对 SHA-256）到 models/things/，或用环境变量 P2V_THINGS_DIR 指定目录。
另需 onnxruntime 和 ai-edge-litert 两个运行库；缺了任何一样 status() 会说明缺什么，其余功能照常。

许可证：YOLOE 的权重是 AGPL-3.0，与本项目的 MIT 不相容，不能随本项目分发，只供自己试用（同 FastSAM，见 docs/research/objects/README.md）；
人像分割是 Apache-2.0。"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NETWORK, WORDS, PERSON = "yoloe-11s-seg-pf.onnx", "yoloe-11s-seg-pf.npz", "selfie_multiclass_256x256.tflite"
FILES = (NETWORK, WORDS, PERSON)

_SIDE = 640
_SEEN = 0.001  # 有没有东西：低于它的位置不查词表
_SCORE, _OVERLAP, _MOST = 0.08, 0.70, 150  # 分数下限；两个框重叠过后者只留一个（不管叫什么）；最多几个
_PAST = 6  # 往方框外看几个像素（长边 640 时）
_AROUND = 0.08  # 看一个人时方框往外多带一点

_LOCK = threading.Lock()
_NETS: dict = {}


class Unavailable(RuntimeError):
    """圈东西用不了（缺运行库、缺模型文件，或文件读不了）。消息说明缺什么。"""


def model_dir() -> Path:
    given = os.environ.get("P2V_THINGS_DIR", "").strip()
    return Path(given) if given else ROOT / "models" / "things"


def status() -> dict:
    """{"ready": 能不能用, "reason": 不能用时缺什么}。不加载模型。"""
    import importlib.util

    lacking = [name for module, name in (("onnxruntime", "onnxruntime"), ("ai_edge_litert", "ai-edge-litert")) if importlib.util.find_spec(module) is None]
    if lacking:
        return {"ready": False, "reason": f"没有安装 {'、'.join(lacking)}：pip install {' '.join(lacking)}"}
    folder = model_dir()
    missing = [name for name in FILES if not (folder / name).is_file()]
    if missing:
        return {"ready": False, "reason": f"{folder} 里没有模型文件 {', '.join(missing)}：先运行 python backend/fetch_models.py --model things"}
    return {"ready": True, "reason": ""}


def _nets() -> tuple:
    state = status()
    if not state["ready"]:
        raise Unavailable(state["reason"])
    folder = model_dir()
    key = str(folder)
    if key not in _NETS:
        import onnxruntime as ort
        from ai_edge_litert.interpreter import Interpreter

        options = ort.SessionOptions()
        options.log_severity_level = 3
        try:
            network = ort.InferenceSession(str(folder / NETWORK), options, providers=["CPUExecutionProvider"])
            with np.load(folder / WORDS, allow_pickle=False) as data:
                words = {name: data[name] for name in data.files}
            person = Interpreter(str(folder / PERSON), num_threads=min(4, os.cpu_count() or 1))
            person.allocate_tensors()
        except Exception as error:  # 文件坏了时各家抛的异常不一样
            raise Unavailable(f"{folder} 里的模型文件读不了，删掉后重新下载：{str(error).splitlines()[0][:200]}") from error
        _NETS.clear()
        _NETS[key] = (network, words, person)
    return _NETS[key]


def _letterbox(rgb: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """长边缩到 _SIDE，四周补灰到 32 的倍数。返回 (图, 缩放, 左边补的, 上边补的)。"""
    height, width = rgb.shape[:2]
    scale = _SIDE / max(height, width)
    inner = (max(1, round(width * scale)), max(1, round(height * scale)))
    # 缩小要取平均：直接隔几个像素取一个，大照片会冒出锯齿，骑士认成推土机（21 张大图上，换个尺寸圈得一致的程度 0.875 → 0.922）
    small = cv2.resize(rgb, inner, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR) if inner != (width, height) else rgb
    across, down = -inner[0] % 32, -inner[1] % 32
    left, top = across // 2, down // 2
    return cv2.copyMakeBorder(small, top, down - top, left, across - left, cv2.BORDER_CONSTANT, value=(114, 114, 114)), scale, left, top


def _boxes(raw: np.ndarray, at: np.ndarray, stride: int) -> np.ndarray:
    """框：每条边是 16 档距离的分布，取期望。at：在格子上的位置（行、列）。"""
    share = raw.reshape(-1, 4, 16)
    share = np.exp(share - share.max(axis=2, keepdims=True))
    far = (share / share.sum(axis=2, keepdims=True)) @ np.arange(16, dtype=np.float32) * stride
    middle = (at[:, ::-1] + 0.5) * stride
    return np.concatenate([middle - far[:, :2], middle + far[:, 2:]], axis=1)


def find(rgb: np.ndarray) -> list[dict]:
    """照片（uint8 RGB，任意尺寸）→ [{"name", "score", "mask", "box", "cut"}]，按把握从大到小。掩码和框都在长边不超过 640 的同一张小图上；
    cut 是轮廓被方框切断的比例（见 _cut）。"""
    rgb = np.ascontiguousarray(np.asarray(rgb)[..., :3])
    with _LOCK:
        network, words, _person = _nets()
        image, scale, left, top = _letterbox(rgb)
        names = [item.name for item in network.get_outputs()]
        out = dict(zip(names, network.run(None, {"images": image.transpose(2, 0, 1)[None].astype(np.float32) / 255.0})))
    boxes, scores, kinds, coefs = [], [], [], []
    for k, stride in enumerate((8, 16, 32)):
        feat = out[f"feat{k}"][0]
        seen = 1.0 / (1.0 + np.exp(-out[f"seen{k}"][0, 0])) > _SEEN if f"seen{k}" in out else np.ones(feat.shape[1:], bool)
        at = np.argwhere(seen)
        if len(at) == 0:
            continue
        match = feat[:, at[:, 0], at[:, 1]].T @ words[f"weight{k}"].astype(np.float32).T + words[f"bias{k}"]
        kind = match.argmax(axis=1)
        score = 1.0 / (1.0 + np.exp(-match[np.arange(len(at)), kind]))
        good = score > _SCORE
        at = at[good]
        boxes.append(_boxes(out[f"box{k}"][0][:, at[:, 0], at[:, 1]].T, at.astype(np.float32), stride))
        coefs.append(out[f"coef{k}"][0][:, at[:, 0], at[:, 1]].T)
        scores.append(score[good])
        kinds.append(kind[good])
    boxes, scores, kinds, coefs = (np.concatenate(items) if items else np.zeros((0,)) for items in (boxes, scores, kinds, coefs))
    if len(scores) == 0:
        return []
    corner = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], axis=1)
    keep = np.asarray(cv2.dnn.NMSBoxes(corner.tolist(), scores.tolist(), _SCORE, _OVERLAP)).ravel()[:_MOST]
    height, width = round(rgb.shape[0] * scale), round(rgb.shape[1] * scale)
    proto = out["proto"][0]
    found = []
    for k in keep.tolist():
        soft = np.tensordot(coefs[k], proto, axes=1)
        soft = cv2.resize(soft, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)[top : top + height, left : left + width]
        box = np.clip(boxes[k] - [left, top, left, top], 0, [width, height, width, height])
        mask = np.zeros((height, width), bool)
        x0, y0, x1, y1 = (int(round(float(v))) for v in box)
        mask[y0:y1, x0:x1] = soft[y0:y1, x0:x1] > 0.0
        if mask.any():
            found.append({"name": str(words["names"][kinds[k]]), "score": float(scores[k]), "mask": mask, "box": tuple(float(v) for v in box),
                          "cut": _cut(mask, soft > 0.0, (x0, y0, x1, y1))})
    return found


def _cut(mask: np.ndarray, whole: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """方框没罩住整样东西时，掩码会被切出直边。返回被切断的长度占轮廓的比例：框边里侧是它、往外几个像素（掩码网格的一格多）也还是它。
    只看贴不贴框边不行：书、门、海报本来就是方的。whole：没按方框裁的掩码。"""
    height, width = mask.shape
    x0, y0, x1, y1 = box
    length = 0
    for line, beyond, room in ((mask[y0, :], whole[max(y0 - _PAST, 0), :], y0 >= _PAST), (mask[y1 - 1, :], whole[min(y1 - 1 + _PAST, height - 1), :], y1 - 1 + _PAST < height),
                               (mask[:, x0], whole[:, max(x0 - _PAST, 0)], x0 >= _PAST), (mask[:, x1 - 1], whole[:, min(x1 - 1 + _PAST, width - 1)], x1 - 1 + _PAST < width)):
        length += int(np.count_nonzero(line & beyond)) if room else 0
    edge = sum(int(np.count_nonzero(a != b)) for a, b in ((mask[:, 1:], mask[:, :-1]), (mask[1:], mask[:-1])))
    return length / max(edge, 1)


def split(rgb: np.ndarray, item: dict) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """一个人 → (每个像素是背景、头发、皮肤、脸、衣服、配饰的把握 [256, 256, 6], 盖住原图的哪一块（相对坐标）)。item：find 的一项。"""
    height, width = item["mask"].shape
    x0, y0, x1, y1 = item["box"]
    more = _AROUND * max(x1 - x0, y1 - y0) + 4.0
    place = (max(0.0, (x0 - more) / width), max(0.0, (y0 - more) / height), min(1.0, (x1 + more) / width), min(1.0, (y1 + more) / height))
    left, top, right, bottom = (round(v * size) for v, size in zip(place, (rgb.shape[1], rgb.shape[0]) * 2))
    crop = cv2.resize(rgb[top:max(bottom, top + 1), left:max(right, left + 1)], (256, 256), interpolation=cv2.INTER_AREA)
    with _LOCK:
        person = _nets()[2]
        person.set_tensor(person.get_input_details()[0]["index"], crop[None].astype(np.float32) / 255.0)
        person.invoke()
        raw = person.get_tensor(person.get_output_details()[0]["index"])[0]
    chances = np.exp(raw - raw.max(axis=-1, keepdims=True))
    return chances / chances.sum(axis=-1, keepdims=True), place
