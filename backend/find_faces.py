"""自动找脸（可选，研究分支）：用两个小模型回答两个问题——「脸在哪里」和「眉、眼、唇、脸廓在哪几个点上」。

它只给出位置。五官怎么画、画不画、皮肤怎么理顺，全部是传统算法，见 stage3/faces.py；脸的放大重提取沿用重点区域（closeup.py）。
默认不启用；模型文件是可选的，缺了 status() 会说明缺什么，其余功能照常。不用新的依赖：两个模型都由 OpenCV 自带的 DNN 运行，只用 CPU。

- YuNet（ShiqiYu/libfacedetection.train，BSD-3，0.3 MB）：找脸，长边 640 跑一次，约 0.01 秒。
- MediaPipe Face Landmarker 里的关键点模型（Google，Apache-2.0，整包 3.8 MB，只取其中的关键点一份）：每张脸 478 个点，
  约 0.01 秒一遍。按上一遍的点摆正、对中，再跑两遍，侧着躺着的脸也对得准。
模型文件不进仓库，用 backend/fetch_models.py --model faces 下载（核对 SHA-256）到 models/faces/，或用环境变量 P2V_FACE_DIR 指定目录。

误报：YuNet 会把后脑勺、棕榈树认成脸，分数到 0.78；关键点模型另有一个「这真是一张脸」的把握分（sure）。两关过一关才算：
关键点有把握，或者 YuNet 自己很有把握（全侧脸，关键点认不出，只放大、不画五官）。
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DETECTOR, LANDMARKS = "yunet_n_dynamic.onnx", "face_landmarks_detector.tflite"
FILES = (DETECTOR, LANDMARKS)

_SIDE = 640  # 找脸时的长边
_FOUND = 0.60  # YuNet 的分数下限；放得低，误报交给下面两条
SURE = 6.0  # 关键点模型的把握到这么多，关键点才可信
_CLEAR = 0.85  # YuNet 的分数到这么多，关键点认不出也算一张脸
_CROP = 1.5  # 关键点模型看的方块：脸的长边的这么多倍
_PASSES = 3
_POINTS = 478

_LOCK = threading.Lock()
_NETS: dict = {}
_FOUND_CACHE: dict = {}


def model_dir() -> Path:
    given = os.environ.get("P2V_FACE_DIR", "").strip()
    return Path(given) if given else ROOT / "models" / "faces"


def status() -> dict:
    """{"ready": 能不能用, "reason": 不能用时缺什么}。不加载模型。"""
    if not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2.dnn, "readNetFromTFLite"):
        return {"ready": False, "reason": f"OpenCV {cv2.__version__} 太旧，读不了这两个模型：按 backend/requirements.txt 升级"}
    folder = model_dir()
    missing = [name for name in FILES if not (folder / name).is_file()]
    if missing:
        return {"ready": False, "reason": f"{folder} 里没有模型文件 {', '.join(missing)}：先运行 python backend/fetch_models.py --model faces"}
    return {"ready": True, "reason": ""}


class Unavailable(RuntimeError):
    """找脸用不了（没有模型文件，或文件读不了）。消息说明缺什么。"""


def _nets() -> tuple:
    state = status()
    if not state["ready"]:
        raise Unavailable(state["reason"])
    folder = model_dir()
    key = str(folder)
    if key not in _NETS:
        level = cv2.utils.logging.getLogLevel()
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)  # 新引擎会为 CPU 目标打一行没有意义的警告
        try:
            made = (cv2.FaceDetectorYN.create(str(folder / DETECTOR), "", (_SIDE, _SIDE), _FOUND, 0.3, 200),
                    cv2.dnn.readNetFromTFLite(str(folder / LANDMARKS)))
        except cv2.error as error:
            raise Unavailable(f"{folder} 里的模型文件读不了，删掉后重新下载：{str(error).splitlines()[0][:200]}") from error
        finally:
            cv2.utils.logging.setLogLevel(level)
        _NETS.clear()
        _NETS[key] = made
    return _NETS[key]


def find(rgb: np.ndarray) -> list[dict]:
    """照片（uint8 RGB，任意尺寸）→ 脸的列表，从大到小。坐标都是相对的（0–1，左上在前）。每张脸：
    box 脸的框；score YuNet 的分数；sure 关键点模型的把握；points 478×2 关键点；depth 478 个点的前后（与 points 的横向同一单位，
    越小越靠前）；px 脸在原图里多宽（像素）。用不了时抛 Unavailable。只留过了两道关的。"""
    rgb = np.ascontiguousarray(np.asarray(rgb)[..., :3])
    height, width = rgb.shape[:2]
    out = []
    with _LOCK:
        detector, mesh = _nets()
        for box, eyes, score in _detect(detector, rgb):
            points, depth, sure = _landmarks(mesh, rgb, box, eyes)
            if sure < SURE and score < _CLEAR:
                continue
            scale = np.array([width, height], np.float64)
            out.append({"box": tuple(float(v) for v in np.concatenate([box[:2] / scale, box[2:] / scale])), "score": float(score),
                        "sure": float(sure), "points": (points / scale).astype(np.float32), "depth": (depth / width).astype(np.float32),
                        "px": float(box[2] - box[0])})
    return sorted(out, key=lambda item: -(item["box"][2] - item["box"][0]) * (item["box"][3] - item["box"][1]))


def _detect(detector, rgb: np.ndarray) -> list[tuple]:
    """返回 [(框 x0 y0 x1 y1, 两眼 2×2, 分数)]，原图像素。"""
    height, width = rgb.shape[:2]
    scale = _SIDE / max(height, width)
    size = (max(16, round(width * scale)), max(16, round(height * scale)))
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    detector.setInputSize(size)
    _count, rows = detector.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    back = np.array([width / size[0], height / size[1]])
    out = []
    for row in [] if rows is None else rows:
        x, y, w, h = row[:4]
        out.append((np.concatenate([np.array([x, y]) * back, np.array([x + w, y + h]) * back]), row[4:8].reshape(2, 2) * back, float(row[14])))
    return out


def _landmarks(mesh, rgb: np.ndarray, box: np.ndarray, eyes: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """一张脸的 478 个点（原图像素）、前后、把握。每一遍都按上一遍的点重新摆正、对中。"""
    angle = float(np.arctan2(eyes[1, 1] - eyes[0, 1], eyes[1, 0] - eyes[0, 0]))
    center, side = (box[:2] + box[2:]) / 2.0, _CROP * float(max(box[2:] - box[:2]))
    for _ in range(_PASSES):
        crop, matrix, step = _upright(rgb, center, max(side, 8.0), angle)
        mesh.setInput(np.ascontiguousarray((crop.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]))
        found = [np.asarray(value).ravel() for value in mesh.forward(["Identity", "Identity_1"])]
        raw = found[0].reshape(_POINTS, 3).astype(np.float64)
        points = raw[:, :2] @ matrix[:, :2].T + matrix[:, 2]
        low, high = points[:468].min(axis=0), points[:468].max(axis=0)
        center, side = (low + high) / 2.0, _CROP * float(max(high - low))
        angle = float(np.arctan2(points[263, 1] - points[33, 1], points[263, 0] - points[33, 0]))
    return points, raw[:, 2] * step, float(found[1][0])


def _upright(rgb: np.ndarray, center: np.ndarray, side: float, angle: float) -> tuple[np.ndarray, np.ndarray, float]:
    """以 center 为中心、边长 side、转了 angle 的方块取成 256×256。返回 (图, 图 → 原图的仿射, 每个像素合原图多少像素)。"""
    step = side / 256.0
    sin, cos = np.sin(angle) * step, np.cos(angle) * step
    matrix = np.array([[cos, -sin, center[0] - (cos - sin) * 128.0], [sin, cos, center[1] - (sin + cos) * 128.0]])
    image, scale = rgb, 1.0
    if step > 1.6:  # 缩小很多时先整体缩一次，免得锯齿
        scale = 1.4 / step
        image = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    crop = cv2.warpAffine(image, matrix * scale, (256, 256), flags=(cv2.INTER_AREA if step * scale > 1 else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT)
    return crop, matrix, step


def for_params(rgb: np.ndarray, params: dict | None) -> tuple[list[dict] | None, dict]:
    """按阶段三参数决定要不要找脸。返回 (脸的列表或 None, 说明)；说明的 status：
    off 没开（faces=0）；used 找过了（另带张数、耗时）；unavailable 开了但用不了（reason 说明缺什么），按没开继续。
    同一张图的结果缓存几份。"""
    from stage3 import parse_params

    if not int(parse_params(params)["faces"]):
        return None, {"status": "off"}
    key = hashlib.sha1(repr(rgb.shape).encode() + np.ascontiguousarray(rgb).tobytes()).hexdigest()
    with _LOCK:
        found = _FOUND_CACHE.get(key)
    if found is None:
        started = time.perf_counter()
        try:
            faces = find(rgb)
        except Unavailable as error:
            return None, {"status": "unavailable", "reason": str(error)}
        found = (faces, round((time.perf_counter() - started) * 1000.0))
        with _LOCK:
            _FOUND_CACHE[key] = found
            while len(_FOUND_CACHE) > 4:
                _FOUND_CACHE.pop(next(iter(_FOUND_CACHE)))
    return found[0], {"status": "used", "found": len(found[0]), "ms": found[1]}


def describe(note: dict) -> str:
    """说明的一句话版本，给命令行打印；没开时为空。"""
    if note["status"] == "used":
        return f"自动找脸：{note['found']} 张，{note['ms'] / 1000.0:.2f} 秒"
    return f"自动找脸用不了，按不找脸继续：{note['reason']}" if note["status"] == "unavailable" else ""
