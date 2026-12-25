"""分物体（可选，研究分支 research/object-segmentation-mobilesam）：用小模型回答一个问题——「哪些像素是一个东西」。

它只给出一张物体标签图。分区、配色、几何、描线仍由原来的传统算法做，怎么用这张图见 stage3/objectmap.py。
默认不启用；onnxruntime 与模型文件都是可选的，缺了任何一样 status() 会说明缺什么，其余功能照常。只用 CPU。

模型三选一（参数 objects_model），比较见 docs/research/objects/README.md：
- mobilesam（默认，45 MB）：图像编码器每张图跑一次，掩码解码器每个提示点跑一次。
- fastsam-s、fastsam-x（转成 ONNX 后 47、289 MB）：YOLOv8 的分割结构，一次给出全部掩码，不用提示点。权重是 AGPL-3.0。
模型文件不进仓库，用 backend/fetch_models.py 下载（核对 SHA-256）到 models/ 下各自的文件夹，或用环境变量 P2V_MODEL_DIR 指定目录。

MobileSAM 的步骤（4 核约 3 秒）：
- 一：编码。长边缩到 1024，约 0.5 秒。偏暗的照片先按伽马提亮（只给模型看）：黑衣服、暗处的斗篷才认得出来。
- 二：选提示点。解码是大头（每个点约 60 毫秒单核），所以点要少而准：先用传统的图分割（felzenszwalb，长边 256）
  切出颜色相近的块，每块取最靠里的一点；再加一张稀疏网格，照顾「颜色一样、其实是几样东西」的地方（手臂挨着腿）。
  按块的大小从大到小、分批解码；某个点已经被大小相称的掩码盖住时跳过，不再问。
FastSAM 的步骤：同样提亮、缩到 1024，跑一次网络，解出框和掩码，去重。它的掩码按框裁切，框没罩住整样东西时会被切出直边
（天空、草地上的矩形）；这样的掩码排到最后，只用来补没人要的地方，切掉太多的不要。

之后两边相同：
- 三：挑掩码。按得分和稳定度（阈值上下浮动时面积变化多少）排序；几乎相同的取平均，边界更稳；从高到低收，
  与已收的要么套着、要么分开，互相咬一半的不收——得到一棵「人 → 手臂、帽子、鞋」的包含树。
- 四：修边。掩码只有 256 像素宽，棕榈叶、头发这类边缘是糊的；模型拿不准的地方（logit 接近 0）看颜色：
  更像掩码里面的确定部分还是外面的，就归哪边。两边颜色一样时（手臂挨着同色的地面）颜色不说话，仍听模型的。
- 五：画成标签图。大的在下小的在上，每个像素归最小的那个掩码；碎屑归最近的物体，没分到的大块自成一个。
  很多个差不多大的小东西（碎石、草叶）是纹理，不是物体：小掩码太多时只留最大的一些。
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from skimage.measure import label as connected

ROOT = Path(__file__).resolve().parents[1]
# 模型 → (models/ 下的文件夹, 文件)
FILES = {
    "mobilesam": ("mobilesam", ("mobile_sam_image_encoder.onnx", "sam_mask_decoder_multi.onnx")),
    "fastsam-s": ("fastsam", ("FastSAM-s.onnx",)),
    "fastsam-x": ("fastsam", ("FastSAM-x.onnx",)),
}

PROMPTS = 120  # 最多问几个点
_SIDE = 1024  # 模型的输入长边
_LOW = 256  # 解码器输出的边长（长边 1024 的 1/4）
_ROUND = 24  # 每批几个点：批与批之间更新「已经盖住」的判断
_GRID = 7  # 稀疏网格：长边几格
_COVERED = 3.0  # 点已在一个不超过所在块这么多倍大的掩码里：不再问
_IOU_MIN, _STABLE_MIN = 0.80, 0.86  # 模型自报 IoU、稳定度的下限
_STABLE_AT = 1.0  # 稳定度：logit 阈值 ±1 时面积之比
_AREA_MIN, _AREA_MAX = 0.0005, 0.95  # 掩码面积（占画面）
_FAST_CONF, _FAST_NMS, _FAST_MOST = 0.05, 0.90, 300  # FastSAM：分数下限（官方默认 0.4 会漏掉手脚）、框去重的 IoU、最多留几个
_FAST_CUT, _FAST_DROP = 0.25, 1.0  # FastSAM：掩码伸到框外的面积是框内的这么多倍，排到最后；再多就不要
_FAST_LAST = 0.2  # 排到最后：得分乘它
_SAME = 0.80  # 两个掩码的 IoU 不低于它算同一个
_INSIDE, _APART = 0.85, 0.15  # 套着 / 分开：较小的一个有这么大比例在另一个里面 / 不在里面
_LOOSE_MIN = 0.004  # 没有掩码盖住的连通块至少这么大（占画面）才自成一个物体，更小的归最近的物体
_LOOSE_THICK = 0.02  # 而且最厚处至少这么厚（占长边）：画布边上剩下的一圈细框不算东西
_BIT_MIN = 0.0004  # 标签图上小于它的碎屑归最近的物体
_SMALL = 0.002  # 小掩码（占画面）最多留 _SMALL_MAX 个，再多就是纹理
_SMALL_MAX = 40
_EDGE_PULL = 2.5  # 修边：颜色一边倒时，相当于把 logit 推这么多
_EDGE_SURE = 1.5  # 修边：logit 的绝对值超过它的像素拿来估两边的颜色
_EDGE_REACH = 5.0  # 修边：估颜色的邻域（256 网格上的高斯 σ）
_EDGE_DE = 0.06  # 修边：两边颜色相差到这么多（OKLab），颜色才有完整的发言权
_BRIGHT, _GAMMA_MIN = 0.4, 0.45  # 亮度中位数低于 _BRIGHT 的照片提亮到它附近，伽马不低于 _GAMMA_MIN

_LOCK = threading.Lock()
_SESSIONS: dict = {}
_MAPS: dict = {}


def model_dir(model: str = "mobilesam") -> Path:
    given = os.environ.get("P2V_MODEL_DIR", "").strip()
    return Path(given) if given else ROOT / "models" / FILES[model][0]


def status(model: str = "mobilesam") -> dict:
    """{"ready": 能不能用, "reason": 不能用时缺什么}。不加载模型。"""
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return {"ready": False, "reason": "没有安装 onnxruntime（可选依赖）：pip install onnxruntime"}
    folder = model_dir(model)
    missing = [name for name in FILES[model][1] if not (folder / name).is_file()]
    if missing:
        how = "python backend/fetch_models.py" + ("" if model == "mobilesam" else f" --model {model}")
        return {"ready": False, "reason": f"{folder} 里没有模型文件 {', '.join(missing)}：先运行 {how}"}
    return {"ready": True, "reason": ""}


class Unavailable(RuntimeError):
    """分物体用不了（没装 onnxruntime 或没有模型文件）。消息说明缺什么。"""


def _threads() -> int:
    try:
        return max(1, int(os.environ.get("P2V_OBJECT_THREADS", "")))
    except ValueError:
        return max(1, min(8, os.cpu_count() or 1))


def _sessions(model: str) -> list:
    state = status(model)
    if not state["ready"]:
        raise Unavailable(state["reason"])
    import onnxruntime as ort

    folder, threads = model_dir(model), _threads()
    key = (model, str(folder), threads)
    with _LOCK:
        if key not in _SESSIONS:
            made = []
            for name in FILES[model][1]:
                options = ort.SessionOptions()
                # 解码器每次单线程，由外面的线程池并行（比一次调用内部并行快约三倍）；其余的一次用满线程
                options.intra_op_num_threads = 1 if "decoder" in name else threads
                options.inter_op_num_threads = 1
                made.append(ort.InferenceSession(str(folder / name), options, providers=["CPUExecutionProvider"]))
            _SESSIONS.clear()
            _SESSIONS[key] = made
        return _SESSIONS[key]


def segment(rgb: np.ndarray, size: tuple[int, int] | None = None, prompts: int = PROMPTS, model: str = "mobilesam") -> dict:
    """照片（uint8 RGB）→ {"labels": 物体标签图（int32，从 0 起，铺满画面）, "parent": 上一级（见 paint）, "stats": 统计}。
    size=(宽, 高) 是标签图的尺寸，默认长边 896（与阶段三的工作尺寸相同）。model 见 FILES。用不了时抛 Unavailable。"""
    sessions = _sessions(model)
    started = time.perf_counter()
    rgb = np.asarray(rgb)[..., :3]
    height, width = rgb.shape[:2]
    if model == "mobilesam":
        logits, scores, stats = _ask_mobilesam(rgb, sessions, prompts)
    else:
        logits, scores, stats = _ask_fastsam(rgb, sessions[0])
    asked = time.perf_counter()
    if size is None:
        shrink = min(1.0, 896.0 / max(height, width))
        size = (max(1, int(round(width * shrink))), max(1, int(round(height * shrink))))
    chosen = select(np.stack(logits), np.array(scores)) if logits else []
    labels, parent = paint(chosen, size, cv2.resize(rgb, size, interpolation=cv2.INTER_AREA) if chosen else None)
    done = time.perf_counter()
    stats["ms"].update({"assemble": round((done - asked) * 1000.0), "total": round((done - started) * 1000.0)})
    stats.update({"model": model, "objects": int(labels.max()) + 1, "masks": len(chosen), "candidates": len(logits)})
    return {"labels": labels, "parent": parent, "stats": stats}


def _ask_mobilesam(rgb: np.ndarray, sessions: list, prompts: int) -> tuple[list, list, dict]:
    """返回 (掩码 logit（长边 256）, 得分, 统计)。"""
    encoder, decoder = sessions
    started = time.perf_counter()
    height, width = rgb.shape[:2]
    scale = _SIDE / max(height, width)
    net_w, net_h = max(1, round(width * scale)), max(1, round(height * scale))
    image = _lift(cv2.resize(rgb, (net_w, net_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC))
    embedding = encoder.run(None, {"input_image": image.astype(np.float32)})[0]
    encoded = time.perf_counter()
    low_w, low_h = max(1, round(net_w / 4)), max(1, round(net_h / 4))
    points, weight = prompt_points(cv2.resize(image, (low_w, low_h), interpolation=cv2.INTER_AREA))
    fixed = {
        "image_embeddings": embedding,
        "point_labels": np.array([[1, -1]], np.float32),
        "mask_input": np.zeros((1, 1, _LOW, _LOW), np.float32),
        "has_mask_input": np.zeros(1, np.float32),
        "orig_im_size": np.array([32, 32], np.float32),  # 只要低分辨率的 logit，最后一步放大尽量小
    }

    def ask(point):
        coords = np.array([[[point[0] * 4.0, point[1] * 4.0], [0.0, 0.0]]], np.float32)
        iou, low = decoder.run(["iou_predictions", "low_res_masks"], {**fixed, "point_coords": coords})
        return iou[0], low[0, :, :low_h, :low_w]

    logits, scores = [], []
    smallest = np.full((low_h, low_w), np.inf)  # 每个像素：盖住它的最小掩码有多大
    asked, skipped, queue = 0, 0, list(range(len(points)))
    with ThreadPoolExecutor(_threads()) as pool:
        while queue and asked < prompts:
            batch = []
            while queue and len(batch) < min(_ROUND, prompts - asked):
                k = queue.pop(0)
                x, y = points[k]
                if smallest[int(y), int(x)] <= _COVERED * weight[k]:
                    skipped += 1
                    continue
                batch.append(k)
            asked += len(batch)
            for iou, low in pool.map(ask, [points[k] for k in batch]):
                for value, logit in zip(iou, low):
                    solid = logit > 0
                    area = float(solid.mean())
                    if value < _IOU_MIN or not _AREA_MIN < area < _AREA_MAX:
                        continue
                    stable = _stability(logit)
                    if stable < _STABLE_MIN:
                        continue
                    logits.append(np.clip(logit, -8.0, 8.0))
                    scores.append(float(value) * stable)
                    smallest[solid] = np.minimum(smallest[solid], area)
    decoded = time.perf_counter()
    return logits, scores, {"asked": asked, "skipped": skipped,
                            "ms": {"encode": round((encoded - started) * 1000.0), "decode": round((decoded - encoded) * 1000.0)}}


def _stability(logit: np.ndarray) -> float:
    """logit 阈值上下浮动 _STABLE_AT 时面积之比：边缘越清楚越接近 1。"""
    return float((logit > _STABLE_AT).sum()) / max(float((logit > -_STABLE_AT).sum()), 1.0)


def _ask_fastsam(rgb: np.ndarray, session) -> tuple[list, list, dict]:
    """返回 (掩码 logit（长边 256）, 得分, 统计)。网络的输出见 convert_fastsam.py。"""
    started = time.perf_counter()
    height, width = rgb.shape[:2]
    scale = _SIDE / max(height, width)
    net_w, net_h = max(1, round(width * scale)), max(1, round(height * scale))
    # 四周补灰到 32 的倍数，图放在正中（与训练时相同；挪到一角，小模型的结果会差不少）
    left, top = -net_w % 32 // 2, -net_h % 32 // 2
    full = np.full((-(-net_h // 32) * 32, -(-net_w // 32) * 32, 3), 114, np.uint8)
    full[top : top + net_h, left : left + net_w] = _lift(cv2.resize(rgb, (net_w, net_h), interpolation=cv2.INTER_LINEAR))
    found = session.run(None, {"images": (full.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]})
    named = {item.name: value[0] for item, value in zip(session.get_outputs(), found)}
    ran = time.perf_counter()
    boxes, scores, coefs = _decode(named)
    keep = _suppress(boxes, scores)
    proto = named["proto"]
    masks = (coefs[keep] @ proto.reshape(len(proto), -1)).reshape(-1, *proto.shape[1:])
    # 掩码网格上去掉补的灰边
    low_w, low_h = max(1, round(net_w / 4)), max(1, round(net_h / 4))
    x, y = left // 4, top // 4
    logits, values = [], []
    for logit, box, score in zip(masks[:, y : y + low_h, x : x + low_w], boxes[keep] / 4.0 - [x, y, x, y], scores[keep]):
        inside = np.zeros(logit.shape, bool)
        x0, y0, x1, y1 = np.round(box).astype(int)
        inside[max(y0, 0) : y1 + 1, max(x0, 0) : x1 + 1] = True
        over = _beyond(logit > 0, inside)
        cropped = np.where(inside, np.clip(logit, -8.0, 8.0), -8.0).astype(np.float32)
        if over > _FAST_DROP or not _AREA_MIN < float((cropped > 0).mean()) < _AREA_MAX:
            continue
        logits.append(cropped)
        values.append(max(float(score) * _stability(cropped), 1e-3) * (_FAST_LAST if over > _FAST_CUT else 1.0))
    return logits, values, {"ms": {"network": round((ran - started) * 1000.0), "decode": round((time.perf_counter() - ran) * 1000.0)}}


def _decode(named: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """三个尺度的网络输出 → 框（x0, y0, x1, y1，输入像素）、分数、掩码系数；分数低的先去掉。"""
    boxes, scores, coefs = [], [], []
    for k, stride in enumerate((8, 16, 32)):
        score = 1.0 / (1.0 + np.exp(-named[f"score{k}"].reshape(-1)))
        pick = np.flatnonzero(score > _FAST_CONF)
        side = named[f"box{k}"]
        spread = side.reshape(4, side.shape[0] // 4, -1)[:, :, pick]  # 到四条边的距离，各是一个分布
        spread = np.exp(spread - spread.max(axis=1, keepdims=True))
        reach = (spread * np.arange(spread.shape[1])[None, :, None]).sum(axis=1) / spread.sum(axis=1)
        x, y = pick % side.shape[2] + 0.5, pick // side.shape[2] + 0.5
        boxes.append(np.stack([x - reach[0], y - reach[1], x + reach[2], y + reach[3]], axis=1) * stride)
        scores.append(score[pick])
        coefs.append(named[f"coef{k}"].reshape(len(named[f"coef{k}"]), -1)[:, pick].T)
    return np.concatenate(boxes), np.concatenate(scores), np.concatenate(coefs)


def _suppress(boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """按分数从高到低留框，与已留的重叠（IoU）超过 _FAST_NMS 的去掉。"""
    order = np.argsort(-scores, kind="stable")
    area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    keep = []
    while len(order) and len(keep) < _FAST_MOST:
        k, rest = order[0], order[1:]
        keep.append(k)
        sides = np.minimum(boxes[k, 2:], boxes[rest, 2:]) - np.maximum(boxes[k, :2], boxes[rest, :2])
        both = np.prod(np.maximum(sides, 0.0), axis=1)
        order = rest[both <= _FAST_NMS * (area[k] + area[rest] - both)]
    return np.array(keep, np.int64)


def _beyond(solid: np.ndarray, inside: np.ndarray) -> float:
    """掩码被自己的框切掉多少：主要落在框里的那几个连通块，伸到框外的面积 / 框内的面积。"""
    parts, number = ndimage.label(solid)
    if number == 0:
        return 0.0
    whole = np.bincount(parts.ravel(), minlength=number + 1)[1:]
    held = np.bincount(parts[inside], minlength=number + 1)[1:]
    main = held > 0.2 * max(int(held.sum()), 1)
    return float((whole - held)[main].sum()) / max(float(held[main].sum()), 1.0)


def _lift(image: np.ndarray) -> np.ndarray:
    """偏暗的图按伽马提亮；亮度正常的原样返回。"""
    middle = float(np.median(cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2GRAY))) / 255.0
    if middle >= _BRIGHT:
        return image
    gamma = max(_GAMMA_MIN, float(np.log(_BRIGHT) / np.log(max(middle, 1e-3))))
    table = np.round(255.0 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)
    return table[image]


def for_params(rgb: np.ndarray, params: dict | None) -> tuple[dict | None, dict]:
    """按阶段三参数决定要不要分物体。返回 (物体标签图或 None, 说明)；说明的 status：
    off 没开（objects=0）；used 用上了（另带物体数、耗时）；unavailable 开了但用不了（reason 说明缺什么），按没开继续。
    同一张图的结果缓存几份，换参数重画、加重点区域时不重跑模型。"""
    from stage3 import parse_params

    if not int(parse_params(params)["objects"]):
        return None, {"status": "off"}
    model = parse_params(params)["objects_model"]
    key = model + hashlib.sha1(repr(rgb.shape).encode() + np.ascontiguousarray(rgb).tobytes()).hexdigest()
    with _LOCK:
        found = _MAPS.get(key)
    if found is None:
        try:
            found = segment(rgb, model=model)
        except Unavailable as error:
            return None, {"status": "unavailable", "reason": str(error)}
        with _LOCK:
            _MAPS[key] = found
            while len(_MAPS) > 4:
                _MAPS.pop(next(iter(_MAPS)))
    return found, {"status": "used", "model": model, "objects": found["stats"]["objects"], "ms": found["stats"]["ms"]["total"]}


def describe(note: dict) -> str:
    """说明的一句话版本，给命令行打印；没开时为空。"""
    if note["status"] == "used":
        return f"分物体（{note['model']}）：{note['objects']} 个物体，{note['ms'] / 1000.0:.1f} 秒"
    return f"分物体用不了，按不分物体继续：{note['reason']}" if note["status"] == "unavailable" else ""


# ---------- 提示点 ----------


def prompt_points(small: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """small：长边 256 的 RGB。返回 (点 N×2（small 的像素坐标）, 每个点所在块占画面的比例)，按块从大到小、网格点穿插在中间。"""
    from skimage.segmentation import felzenszwalb

    height, width = small.shape[:2]
    lab = cv2.cvtColor(np.ascontiguousarray(small), cv2.COLOR_RGB2LAB)
    lab = cv2.bilateralFilter(lab, 5, 18, 3)
    least = max(12, int(_AREA_MIN * 1.6 * height * width))
    parts = felzenszwalb(lab, scale=90, sigma=0.6, min_size=least, channel_axis=2)
    points, weight = [], []
    for k, box in enumerate(ndimage.find_objects(parts + 1)):
        if box is None:
            continue
        mask = np.pad(parts[box] == k, 1)
        inside = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
        y, x = np.unravel_index(int(inside.argmax()), inside.shape)
        # 细长到没有内部的块（描边、渐变的一圈）点上去答案不稳，让给邻居
        if inside[y, x] < 1.5:
            continue
        points.append((box[1].start + x - 1 + 0.5, box[0].start + y - 1 + 0.5))
        weight.append(float(mask.sum()) / (height * width))
    step = max(height, width) / _GRID
    rows, cols = max(1, round(height / step)), max(1, round(width / step))
    for r in range(rows):
        for c in range(cols):
            points.append(((c + 0.5) * width / cols, (r + 0.5) * height / rows))
            weight.append(0.25 / (rows * cols))
    order = np.argsort(-np.array(weight), kind="stable")
    return np.array(points)[order], np.array(weight)[order]


# ---------- 掩码 → 包含树 → 标签图 ----------


def select(logits: np.ndarray, scores: np.ndarray) -> list[dict]:
    """去重、取平均、按得分收进包含树。返回 [{"logit", "area", "score"}]，从大到小。"""
    solid = logits > 0
    flat = solid.reshape(len(solid), -1).astype(np.float32)
    area = flat.sum(axis=1)
    cross = flat @ flat.T
    order = np.argsort(-scores, kind="stable").tolist()
    taken = np.zeros(len(scores), bool)
    groups = []
    for k in order:
        if taken[k]:
            continue
        union = area + area[k] - cross[k]
        same = (cross[k] >= _SAME * union) & ~taken
        taken |= same
        mean = np.tensordot(scores[same] / scores[same].sum(), logits[same], axes=1)
        # 同一个东西被几个点问到过，说明答案稳
        groups.append({"logit": mean, "score": float(scores[k]) + 0.02 * min(int(same.sum()) - 1, 4)})
    groups.sort(key=lambda item: -item["score"])
    kept: list[dict] = []
    masks = np.zeros((0, logits[0].size), np.float32)
    for item in groups:
        mask = (item["logit"] > 0).ravel().astype(np.float32)
        own = float(mask.sum())
        if own < _AREA_MIN * mask.size:
            continue
        if len(kept):
            both = masks @ mask
            sizes = masks.sum(axis=1)
            part = both / np.minimum(sizes, own)
            if np.any((part > _APART) & (part < _INSIDE)):
                continue
        masks = np.vstack([masks, mask])
        kept.append({**item, "area": own / mask.size})
    kept.sort(key=lambda item: -item["area"])
    small = [item for item in kept if item["area"] < _SMALL]
    if len(small) > _SMALL_MAX:
        drop = {id(item) for item in sorted(small, key=lambda item: -item["area"] * item["score"])[_SMALL_MAX:]}
        kept = [item for item in kept if id(item) not in drop]
    return kept


def _sharpen(logit: np.ndarray, large: np.ndarray, lab: np.ndarray, lab_low: np.ndarray) -> np.ndarray:
    """用颜色修掩码的边：large 是放大到 lab 尺寸的 logit。只动它拿不准的地方。返回修过的 logit。"""
    reach = max(1, int(round(4 * _EDGE_REACH)))
    ys, xs = np.nonzero(large > -_EDGE_PULL)
    if len(ys) == 0:
        return large
    ky, kx = large.shape[0] / logit.shape[0], large.shape[1] / logit.shape[1]
    y0, y1 = max(int(ys.min() / ky) - reach, 0), min(int(ys.max() / ky) + reach + 1, logit.shape[0])
    x0, x1 = max(int(xs.min() / kx) - reach, 0), min(int(xs.max() / kx) + reach + 1, logit.shape[1])
    part, tone = logit[y0:y1, x0:x1], lab_low[y0:y1, x0:x1]

    def local(sure):
        weight = cv2.GaussianBlur(sure.astype(np.float32), (0, 0), _EDGE_REACH)
        return cv2.GaussianBlur(tone * sure[..., None].astype(np.float32), (0, 0), _EDGE_REACH) / np.maximum(weight, 1e-4)[..., None], weight

    (inner, w_in), (outer, w_out) = local(part > _EDGE_SURE), local(part < -_EDGE_SURE)
    split = np.sqrt(((inner - outer) ** 2).sum(axis=2)) / _EDGE_DE
    trust = np.clip(split, 0.0, 1.0) * np.clip(np.minimum(w_in, w_out) / 0.03, 0.0, 1.0)
    top, left = int(round(y0 * ky)), int(round(x0 * kx))
    bottom, right = min(int(round(y1 * ky)), large.shape[0]), min(int(round(x1 * kx)), large.shape[1])
    box = (right - left, bottom - top)
    out = large.copy()
    area = out[top:bottom, left:right]
    # 颜色最多推 _EDGE_PULL：logit 比这还肯定的地方翻不了，不用算
    unsure = np.abs(area) < _EDGE_PULL
    here = lab[top:bottom, left:right][unsure]
    far_in = np.sqrt(((here - cv2.resize(inner, box, interpolation=cv2.INTER_LINEAR)[unsure]) ** 2).sum(axis=1))
    far_out = np.sqrt(((here - cv2.resize(outer, box, interpolation=cv2.INTER_LINEAR)[unsure]) ** 2).sum(axis=1))
    push = (far_out - far_in) / np.maximum(far_out + far_in, 0.02) * cv2.resize(trust, box, interpolation=cv2.INTER_LINEAR)[unsure]
    area[unsure] += _EDGE_PULL * push
    return out


def paint(chosen: list[dict], size: tuple[int, int], rgb: np.ndarray | None = None) -> tuple[np.ndarray, list[int]]:
    """包含树 → 标签图：大的在下小的在上；每个连通块自成一个物体。
    parent[k] 是第 k 个物体的上一级，-1 没有。有的上一级被自己的部分盖满了（一个人 = 脸 + 头发 + 衣服），在标签图上没有露出来，
    它们排在全部物体之后：parent 比物体数长，多出来的就是这些看不见的整体，编号接着物体往下排。
    rgb：标签图尺寸的照片（可选），给了就按颜色修边（_sharpen）。"""
    width, height = size
    owner = np.full((height, width), -1, np.int32)
    above = []  # 每个掩码的上一级：比它大、装得下它的掩码里最小的
    small = [item["logit"] > 0 for item in chosen]
    flat = np.stack(small).reshape(len(small), -1).astype(np.float32) if small else np.zeros((0, 1), np.float32)
    inside = flat @ flat.T >= _INSIDE * flat.sum(axis=1)  # inside[j, k]：第 k 个掩码在第 j 个里面
    lab = low = None
    if rgb is not None and chosen:
        from color_space import srgb_to_oklab

        lab = cv2.GaussianBlur(srgb_to_oklab(np.asarray(rgb, np.float32) / 255.0), (0, 0), 0.8)
        low = cv2.resize(lab, (small[0].shape[1], small[0].shape[0]), interpolation=cv2.INTER_AREA)
    for k, item in enumerate(chosen):
        holds = np.flatnonzero(inside[:k, k])
        above.append(int(holds[-1]) if len(holds) else -1)
        logit = item["logit"].astype(np.float32)
        large = cv2.resize(logit, size, interpolation=cv2.INTER_CUBIC)
        owner[(large if lab is None else _sharpen(logit, large, lab, low)) > 0] = k
    if len(chosen) < 32000:
        owner = cv2.medianBlur(owner.astype(np.int16), 5).astype(np.int32)
    total = float(owner.size)
    # 每个掩码露出来的每个连通块（四连通）自成一个物体，按掩码、再按从上到下的次序编号
    comp = connected(owner, background=-2, connectivity=1).astype(np.int64) - 1
    sizes = np.bincount(comp.ravel())
    first = np.zeros(len(sizes), np.int64)
    first[comp.ravel()[::-1]] = np.arange(comp.size)[::-1]
    mask_at = owner.ravel()[first]
    good = sizes >= np.where(mask_at < 0, _LOOSE_MIN, _BIT_MIN) * total
    if good[mask_at < 0].any():
        depth = cv2.distanceTransform((owner < 0).astype(np.uint8), cv2.DIST_L2, 5)
        deepest = np.asarray(ndimage.maximum(depth, comp, np.arange(len(sizes))))
        good &= (mask_at >= 0) | (deepest >= _LOOSE_THICK * max(size))
    keep = np.flatnonzero(good)
    keep = keep[np.lexsort((first[keep], mask_at[keep]))]
    number = np.full(len(sizes), -1, np.int32)
    number[keep] = np.arange(len(keep))
    labels = number[comp]
    mask_of = mask_at[keep].tolist()
    if not mask_of:
        return np.zeros(owner.shape, np.int32), [-1]
    if (labels < 0).any():
        _dist, (iy, ix) = ndimage.distance_transform_edt(labels < 0, return_indices=True)
        labels = labels[iy, ix]
    biggest: dict[int, int] = {}
    sizes = np.bincount(labels.ravel(), minlength=len(mask_of))
    for index, k in enumerate(mask_of):
        if k not in biggest or sizes[index] > sizes[biggest[k]]:
            biggest[k] = index
    node = dict(biggest)
    for k in range(len(chosen)):
        if k not in node:
            node[k] = len(mask_of) + sum(1 for v in node.values() if v >= len(mask_of))
    parent = [-1] * (max(node.values()) + 1)
    for index, k in enumerate(mask_of):
        # 同一个掩码断成几块：小块的上一级就是最大的那块所在的上一级
        parent[index] = node[above[k]] if k >= 0 and above[k] >= 0 else -1
    for k in range(len(chosen)):
        if node[k] >= len(mask_of) and above[k] >= 0:
            parent[node[k]] = node[above[k]]
    return labels, parent
