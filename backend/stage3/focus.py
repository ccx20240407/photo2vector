"""重点区域（F-3）：局部放大后重新提取，再沿看不见的接缝并回全图。画的顺序在 stage3/__init__.py 的 _focus_layers。

为什么：分区、细节、规整的参数都按画面长边定，画面里的小脸、手、字标永远低于算法的分辨力——同一套算法、同一组参数，
把那块裁出来放大再跑，五官就都在。所以不改算法，只给用户框出的（或自动建议的）几处各自的尺度。

- 窗口（plan）：框外扩 _PAD 成窗口，外扩的一圈是留给接缝的过渡带；放大到长边约 _LONG，倍数在 [_ZOOM_MIN, zoom_max] 之间。
  放大不到 _ZOOM_MIN 倍的框太大，跑了也看不出差别，跳过。
- 每个窗口是一份完整的局部场景（stage3.extract 在放大图上的输出，见 backend/closeup.py），存在 scene["focus"] 里，
  随场景文件一起保存；绘制参数对它同样有效，换画法不必重新提取。
- 接缝（seams，绘制时按配好色的结果求，一个窗口约 0.2 秒）：窗口里两张平涂图（全图的、局部的）逐像素比，最小割求代价最低的闭合切口
  （Kwatra 等 2003，graph-cut textures 的做法）：窗口最外圈归全图，切口自己找地方走。
  · 归哪边看证据：两张平涂图和原图都轻度模糊之后，谁离原图近就偏向谁——五官、手指局部的近；头发这类细纹理模糊后
    两边差不多，用全图那份更整的。框外离得越远越不许动。局部处处不更好的窗口整个不用。
  · 切口的代价是并好之后那里会凭空多出多少色差：原图在附近有边的按一半折抵，在一整块平涂面里切开最贵。
  · 伸出窗口的面（天空、墙、车身）最后会改用窗外全图的颜色（见 align_colors），所以颜色相近的地方先当成一样，
    不算「局部更准」，并且略偏向还给全图：切口贴着东西走，不带走一片天。
- 绘制（carve_main、cut_local）：在标签图上切开，不用 SVG 裁剪路径，输出仍是干净、可编辑的色块：
  · 全图一侧：洞和贴着洞的薄片（粗分区的边界偏了几个像素留下的）改成最近的外侧区域，局部一组整个叠在上面，挪开也不露底；
  · 局部一侧：跨过接缝的区域切成内外两半，外侧的排到最底层（partition["below"]），只参与共享弧和描线判断，不输出。
- 颜色（align_colors）：跨接缝的区域（同一个面，一半在洞里一半在洞外）改用洞外全图的颜色，接缝就看不见；其余与全图调色盘里
  某色很近的也对齐，免得同一种肤色在脸上和脖子上是两种颜色。对齐不许把局部里分得清的相邻两块配成同色。
- 线（clip_path）：全图的线在洞里不画，局部的内部线出了洞不画；轮廓线宽按放大倍数折算，与全图同一量级（细一档）。

全部是传统图像处理，不含任何学习模型。"""

from __future__ import annotations

import hashlib
import math

import cv2
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

from stage3.edge_routing import lab_to_hex
from stage3.material import _pair_lengths

# focus_level：重点区域画不画（绘制层，切换不必重新提取）
FOCUS_DEFAULTS = {"focus_level": 1}
FOCUS_RANGES = {"focus_level": (0, 1)}
FOCUS_INTS = {"focus_level"}

MAX_WINDOWS = 6
_PAD = 0.30  # 窗口比框每边外扩框边长的这么多
_LONG = 1000  # 放大后窗口长边的目标像素
_ZOOM_MAX = 4.0
_ZOOM_MIN = 1.25
_BOX_MIN = 0.02  # 框的边长下限（占画面）
_CORE = 0.85  # 框中心的这么多（超椭圆）略偏向局部
_CORE_PULL = 0.008  # 上一条的力度（每个显示像素²，长边 1024；与切口每像素长的代价同单位，下同）
_HOLD = 2.0  # 一定归局部的地方的力度（远大于其余各项）
_BACK_PULL = 0.0015  # 两张图颜色一样的地方偏向全图的力度：隔得近的几件东西仍连成一块，隔得远的分开
_PIECE_MIN = 60.0  # 归局部的一块至少这么大（长边 1024 时的显示像素²）
_PIECE_GAIN = 0.002  # 且平均至少比全图近这么多（样张上真有用的在 0.005–0.036；与别的窗口重复的接近 0）
_SEAM_GRID = 240  # 求接缝的网格长边上限
_SEAM_EPS = 0.012  # 切口每像素长的底价：处处看不见时取短的
_SEAM_GAP = 1.0  # 切口经过两张图不一样的地方：每单位色差的代价（每侧），色差不到 _SEAM_FREE 的不算
_SEAM_FREE = 0.015
_STEP_COST = 12.0  # 切口两侧凭空多出来的台阶：每单位色差的代价，不到 _STEP_FREE 的不算
_STEP_FREE = 0.01
_STEP_EDGE = 0.5  # 原图在附近 _STEP_REACH 个显示像素之内有边时，按它的色差的这么多折抵
_STEP_REACH = 3.0
_SAME_DE = 0.07  # 伸出窗口的面：局部的颜色与全图的相差不超过它，算同一个面
_GAIN_BLUR = 2.6  # 比谁离原图近之前的模糊（长边 1024 时的显示像素）：抵消细纹理，留下五官
_GAIN_FLOOR = 0.008  # 局部至少要近这么多才算更好（一样好时用全图更整的那份）
_GAIN_PULL = 0.5  # 每近一个色差单位的力度
_GAIN_MAX = (0.05, 0.10)  # 上一条封顶：偏向全图、偏向局部
_SLIVER = 5.0  # 全图区域被切后留下的薄片：离洞最远不到这么多像素（工作长边 896）
_SLIVER_DE = 0.045  # 薄片的颜色与局部在同一处的颜色差得比这多，才算错位留下的
_NEAR = 24  # 局部场景里离洞这么远以外的区域并成一块（只为省时间，它们不输出）
_SEAM_DE = 0.10  # 跨接缝的区域与洞外全图的颜色相差不超过它，改用全图的颜色
_SNAP_DE = 0.03  # 离全图调色盘某色不超过它的局部颜色改用那种颜色
_SEAM_DEEP, _SEAM_TINT, _SNAP_TINT = 0.18, 0.35, 0.012  # 重绘时：跨接缝的面总色差最多第一个，a、b 的差最多是自己色度的第二个倍；别处靠齐 a、b 最多差第三个
_KEEP_DE = 0.03  # 局部里相邻两块原色差不小于它，对齐后不许同色
_LIMIT_FOCUS = 6.0  # 凑整幅画的颜色数时，窗口里的面积算这么多倍（五官小，但比背景要紧）
_LIMIT_TOUCH = 0.01  # 两种颜色挨着的边界到对角线的这么多，才算「相邻的两块」
_FIXED_DE = 0.02  # 与不许变的颜色差不到这么多，才并给它
_ACCENT = 0.09  # 色度到它的算鲜艳（点睛的小块：樱桃、口红、纽扣）
_LIMIT_HUE, _LIMIT_TINT = 8.0, 0.04  # 并颜色时 a、b 差的权重；相邻两种的 a、b 差到后者算色味不同
TOUCH = 0.35  # 照草稿画的窗口：见 align_colors 的 touch
_KEEP_AROUND = 0.012  # 那一圈之外再留这么宽（窗口长边的倍数），更远的并成一块
_NEAR_SHARE = 0.30  # 自动放大的脸和字：旁边这么宽的一圈也可以换（脸宽、字高的倍数）
EASE = 2.0  # 轮廓的容差跟着放大倍数放宽，最多这么多倍：不放宽的话，缩回全图只剩几分之一，头发、衣领的边比别处碎得多
LINE_SCALE = 0.8  # 局部的线宽相对全图
LINE_SMALL = 7.0  # 局部里等效边长不到这么多倍线宽的小块不描边（见 outline.py 的 line_small）


# ---------- 窗口 ----------


def plan(boxes, size: tuple[int, int], zoom_max: float = _ZOOM_MAX) -> list[dict]:
    """框（相对坐标 x0, y0, x1, y1）→ 窗口。size 是全图的显示尺寸。返回 [{"box", "window", "zoom", "order"}]，
    order 是第几个框；太大、太小、无效的框略去。"""
    width, height = size
    out = []
    for order, box in enumerate(boxes or []):
        try:
            values = [float(v) for v in box]
        except (TypeError, ValueError):
            continue
        if len(values) != 4 or not all(math.isfinite(v) for v in values):
            continue
        xa, ya, xb, yb = (min(1.0, max(0.0, v)) for v in values)
        x0, x1, y0, y1 = min(xa, xb), max(xa, xb), min(ya, yb), max(ya, yb)
        if x1 - x0 < _BOX_MIN or y1 - y0 < _BOX_MIN:
            continue
        px, py = _PAD * (x1 - x0), _PAD * (y1 - y0)
        window = (max(0.0, x0 - px), max(0.0, y0 - py), min(1.0, x1 + px), min(1.0, y1 + py))
        long_px = max((window[2] - window[0]) * width, (window[3] - window[1]) * height)
        zoom = min(float(zoom_max), _LONG / max(long_px, 1.0))
        if zoom < _ZOOM_MIN:
            continue
        out.append({"box": (x0, y0, x1, y1), "window": window, "zoom": zoom, "order": order})
        if len(out) >= MAX_WINDOWS:
            break
    return out


def _de(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    return np.sqrt((d * d).sum(axis=-1))


# ---------- 接缝 ----------


def attach(scene: dict, items: list[dict], photo: np.ndarray) -> dict:
    """把局部场景挂到全图场景上。items：[{"box", "window", "zoom", "scene"}]；photo：原图的 OKLab（任意尺寸，与全图同一构图），
    绘制时求接缝要用它比较哪一份更接近原图。返回新的场景（浅拷贝）；items 为空时返回不带 focus 的拷贝。"""
    out = {key: value for key, value in scene.items() if key not in ("focus", "focus_photo")}
    if not items:
        return out
    height, width = scene["partition"]["labels"].shape
    photo = np.asarray(photo, np.float32)
    if photo.shape[:2] != (height, width):
        photo = cv2.resize(photo, (width, height), interpolation=cv2.INTER_AREA)
    out["focus"] = [{"box": tuple(float(v) for v in item["box"]), "window": tuple(float(v) for v in item["window"]),
                     "zoom": float(item["zoom"]), "order": int(item.get("order", index)), "scene": item["scene"],
                     **{name: item[name] for name in ("face", "auto", "hold", "faces", "texts") if item.get(name)}}
                    for index, item in enumerate(items)]
    out["focus_photo"] = photo
    return out


def flat_colors(partition: dict) -> np.ndarray:
    """平涂图：每个像素是所在区域的填色（OKLab，标签网格）。"""
    return np.asarray(partition["fill"], np.float32)[partition["labels"]]


def seams(partition: dict, windows: list[dict], locals_: list[dict], photo: np.ndarray) -> list[tuple[np.ndarray, float] | None]:
    """每个窗口归局部的像素（全图标签网格上的布尔图）和那里平均比全图近原图多少（OKLab 色差）；局部处处不更好的窗口为 None。
    partition、locals_：配好色的全图、局部分区。
    后一个窗口的接缝对着已经并好前面窗口的画面求：框挨着时两份局部直接相接。"""
    canvas = flat_colors(partition)
    height, width = canvas.shape[:2]
    out = []
    for item, local in zip(windows, locals_):
        found = _seam(canvas, local, photo, item["box"], item["window"], local.get("held"), local.get("near"))
        out.append(found)
        if found is not None:
            canvas = np.where(found[0][..., None], to_main(flat_colors(local), item["window"], (width, height), canvas, nearest=True), canvas)
    return out


def active(scene: dict, params: dict) -> list[dict]:
    """要画的窗口（focus_level=0 或没有时为空；自动画脸加的窗口另由 faces 开关管；自动放大加的只在照草稿画时用，由 sk_zoom 管）。"""
    if int(params.get("focus_level", 1)) <= 0:
        return []
    zoomed = bool(scene.get("sketch")) and int(params.get("sketch", 0)) > 0 and int(params.get("sk_zoom", 0)) > 0
    return [item for item in scene.get("focus") or [] if (int(params.get("faces", 0)) > 0 or not item.get("face")) and (zoomed or not item.get("auto"))]


def held(item: dict, size: tuple[int, int]) -> dict:
    """自动放大的脸和字：{"held": 它们占的地方，接缝不许从中间切过去, "near": 旁边一小圈，窗口只许换到这里}，局部网格上的布尔图。
    头发、衣服、桌子仍用全图的：全图已经把它们概括成大块，放大了反而又切碎。别的窗口为空。"""
    if not item.get("hold"):
        return {}
    mask, near = np.zeros((size[1], size[0]), np.uint8), np.zeros((size[1], size[0]), np.uint8)
    for polygon in item["hold"]:
        points = np.asarray(polygon, np.float64) * size
        own = np.zeros_like(mask)
        cv2.fillPoly(own, [np.round(points).astype(np.int32)], 1)
        mask |= own
        thick = _NEAR_SHARE * min(cv2.minAreaRect(points.astype(np.float32))[1])  # 字按字高算，脸按脸宽算
        near |= (cv2.distanceTransform(1 - own, cv2.DIST_L2, 5) <= thick).astype(np.uint8)
    return {"held": mask > 0, "near": near > 0}


def trimmed(item: dict) -> dict:
    """自动放大的窗口要画的场景：离脸和字远的区域反正不会用，先并成一块，省下它们的配色和几何。编号不变，并掉的面积记 0
    （借细节层的写法：当成那一块的细节，画的时候按层级并进去，见 detail.at_level）。"""
    scene = item["scene"]
    partition = scene["partition"]
    extraction = partition.get("extraction")
    labels = np.asarray(partition["labels"])
    near = held(item, (labels.shape[1], labels.shape[0])).get("near")
    if near is None or extraction is None:
        return scene
    margin = max(3, int(round(_KEEP_AROUND * max(labels.shape))))
    close = cv2.dilate(near.astype(np.uint8), np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)) > 0
    count = len(partition["area"])
    far = (np.bincount(labels[close], minlength=count) == 0) & (np.asarray(partition["area"]) > 0)
    if np.count_nonzero(far) < 2:
        return scene
    big = int(np.where(far, partition["area"], 0).argmax())
    regions = [{**region, "detail_level": 0} if (k := int(region["id"])) == big else {**region, "detail_level": 99, "parent": big} if far[k] else
               {**region, "parent": -1} if int(region.get("parent", -1)) >= 0 and far[int(region["parent"])] else region for region in extraction["regions"]]
    return {**scene, "partition": {**partition, "extraction": {**extraction, "regions": regions}}}


def _affine(window, src_size, dst_size) -> np.ndarray:
    """全图网格（dst）→ 局部网格（src）的仿射矩阵，像素中心约定。给 cv2.warpAffine 配 WARP_INVERSE_MAP 用。"""
    sw, sh = src_size
    dw, dh = dst_size
    kx = sw / ((window[2] - window[0]) * dw)
    ky = sh / ((window[3] - window[1]) * dh)
    return np.array([[kx, 0.0, (0.5 - window[0] * dw) * kx - 0.5], [0.0, ky, (0.5 - window[1] * dh) * ky - 0.5]], np.float64)


def to_main(image: np.ndarray, window, size: tuple[int, int], fallback: np.ndarray | None = None, nearest: bool = False) -> np.ndarray:
    """局部网格上的图搬到全图网格；窗口以外取 fallback（没有时取边缘值）。缩小时先按倍数平滑，避免锯齿。"""
    height, width = image.shape[:2]
    matrix = _affine(window, (width, height), size)
    if not nearest and matrix[0, 0] > 1.0:
        image = cv2.blur(image, (max(1, int(round(matrix[0, 0]))), max(1, int(round(matrix[1, 1])))), borderType=cv2.BORDER_REPLICATE)
    flags = (cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP
    out = cv2.warpAffine(image, matrix, size, flags=flags, borderMode=cv2.BORDER_REPLICATE)
    if fallback is not None:
        inside = _window_mask(window, size)
        out = np.where(inside[..., None] if out.ndim == 3 else inside, out, fallback)
    return out


def _window_mask(window, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    xs = (np.arange(width) + 0.5) / width
    ys = (np.arange(height) + 0.5) / height
    return ((ys >= window[1]) & (ys <= window[3]))[:, None] & ((xs >= window[0]) & (xs <= window[2]))[None, :]


def to_local(image: np.ndarray, window, size: tuple[int, int], nearest: bool = False) -> np.ndarray:
    """全图网格上的图取出窗口，放大到局部网格 size。"""
    height, width = image.shape[:2]
    matrix = _affine(window, size, (width, height))
    flags = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.warpAffine(image, matrix, size, flags=flags, borderMode=cv2.BORDER_REPLICATE)


def _seam(canvas: np.ndarray, local: dict, photo: np.ndarray, box, window, hold=None, near=None) -> tuple[np.ndarray, float] | None:
    """窗口归局部的像素（全图网格上的布尔图）和平均收益。canvas：全图的平涂颜色；local：配好色的局部分区；photo：原图颜色（全图网格）。
    hold：可选的布尔图（局部网格），这些像素一定归局部、也不看收益：要画五官的脸整张用同一份，不从中间切开。
    near：可选的布尔图（局部网格），它以外一定归全图。"""
    height, width = canvas.shape[:2]
    ww, wh = (window[2] - window[0]) * width, (window[3] - window[1]) * height
    scale = min(1.0, _SEAM_GRID / max(ww, wh))
    gw, gh = max(8, int(round(ww * scale))), max(8, int(round(wh * scale)))
    full_size = (max(gw, int(round(ww))), max(gh, int(round(wh))))
    unit = max(height, width) / 1024.0 * scale  # 一个显示像素（长边 1024）合多少网格像素

    def grid(image):
        return cv2.resize(to_local(image, window, full_size), (gw, gh), interpolation=cv2.INTER_AREA)

    u = (np.arange(gw) + 0.5) / gw * (window[2] - window[0]) + window[0]
    v = ((np.arange(gh) + 0.5) / gh * (window[3] - window[1]) + window[1])[:, None]
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    bw, bh = box[2] - box[0], box[3] - box[1]
    core = (np.abs(u - cx) / (0.5 * _CORE * bw)) ** 4 + (np.abs(v - cy) / (0.5 * _CORE * bh)) ** 4 <= 1.0
    # 离框多远：0 = 框内，1 = 窗口边
    away = np.hypot(np.maximum(np.abs(u - cx) - 0.5 * bw, 0.0) / (_PAD * bw), np.maximum(np.abs(v - cy) - 0.5 * bh, 0.0) / (_PAD * bh))
    ring = np.zeros((gh, gw), bool)
    # 窗口贴着画布边的那一侧不用留接缝
    if window[0] > 0:
        ring[:, :2] = True
    if window[2] < 1:
        ring[:, -2:] = True
    if window[1] > 0:
        ring[:2] = True
    if window[3] < 1:
        ring[-2:] = True
    if near is not None:
        ring |= cv2.resize(near.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) < 0.5
    flat, leaving = _same_surface(canvas, local, window, ring)
    loc = cv2.resize(flat, (gw, gh), interpolation=cv2.INTER_AREA)
    glo, src = grid(canvas), grid(photo)
    # 谁离原图近（轻度模糊之后）：正 = 局部更好
    sigma = max(0.6, _GAIN_BLUR * unit)
    soft = [cv2.GaussianBlur(image, (0, 0), sigma) for image in (loc, glo, src)]
    gain = _de(soft[1], soft[2]) - _de(soft[0], soft[2])
    pull = np.clip(_GAIN_PULL * (gain - _GAIN_FLOOR), -_GAIN_MAX[0], _GAIN_MAX[1])
    # 伸出窗口的面在框外不因为「局部更准」就搬过来（天空搬一块过来反而是补丁）；别的东西离框越远越不许动
    pull = np.where(leaving & ~core, np.minimum(pull, 0.0), pull)
    pull = np.where(pull > 0, pull * np.maximum(0.0, 1.0 - away), pull)
    pull = np.where(_de(loc, glo) < 1e-3, -_BACK_PULL, pull + np.where(core, _CORE_PULL, 0.0))
    must = np.zeros((gh, gw), bool)
    if hold is not None:
        must = (cv2.resize(hold.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) > 0.3) & ~ring
        pull = np.where(must, _HOLD, pull)
    cut = _min_cut(loc, glo, src, ring, pull / unit, max(1, int(round(_STEP_REACH * unit))))
    # 每一块都要够大、碰着框、总的来说确实更接近原图；里面的洞填掉
    comp, num = ndimage.label(cut)
    if num == 0:
        return None
    index = np.arange(1, num + 1)
    size = np.bincount(comp.ravel(), minlength=num + 1)[1:]
    better = np.atleast_1d(ndimage.mean(gain, comp, index))
    good = (size >= _PIECE_MIN * unit**2) & (better >= _PIECE_GAIN) & (np.atleast_1d(ndimage.maximum(core, comp, index)) > 0)
    good |= np.atleast_1d(ndimage.maximum(must, comp, index)) > 0
    if not good.any():
        return None
    mean_gain = float((better * size)[good].sum() / size[good].sum())
    cut = ndimage.binary_fill_holes(np.concatenate([[False], good])[comp])
    soft_cut = cv2.GaussianBlur(cut.astype(np.float32), (0, 0), 1.2)
    full = to_main(soft_cut, window, (width, height), np.zeros((height, width), np.float32)) > 0.5
    return (full, mean_gain) if full.any() else None


def _same_surface(canvas: np.ndarray, local: dict, window, ring: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """伸出窗口的面（碰到窗口最外圈的局部区域）。它在最外圈对着全图的哪几种颜色，窗里全图也是这几种颜色、又与它相近的地方，
    就是同一个面：局部的颜色改成全图的。返回 (改过的局部平涂图（局部网格）, 接缝网格上属于这种面的像素)。"""
    labels = np.asarray(local["labels"], np.int64)
    height, width = labels.shape
    fill = np.asarray(local["fill"], np.float32)
    flat = fill[labels]
    if not ring.any():
        return flat, np.zeros(ring.shape, bool)

    def grid(image):
        return cv2.resize(image.astype(np.float32), (ring.shape[1], ring.shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.int64)

    around = to_local(canvas, window, (width, height), nearest=True)
    keys = np.round(around * 4000.0).astype(np.int64)
    _, first, codes = np.unique(keys[..., 0] * 100_000_007 + keys[..., 1] * 10_007 + keys[..., 2], return_index=True, return_inverse=True)
    codes = codes.reshape(labels.shape)
    colors = around.reshape(-1, 3)[first]
    cells = grid(labels)
    seen = np.bincount(cells[ring] * len(colors) + grid(codes)[ring], minlength=len(fill) * len(colors)).reshape(len(fill), len(colors))
    leaving = seen.sum(axis=1) >= 3
    same = (seen > 0) & leaving[:, None] & (_de(fill[:, None], colors[None]) <= _SAME_DE)
    hit = same[labels, codes]
    flat[hit] = around[hit]
    return flat, leaving[cells]


def _min_cut(loc: np.ndarray, glo: np.ndarray, photo: np.ndarray, ring: np.ndarray, pull: np.ndarray, reach: int) -> np.ndarray:
    """最小割：返回归局部的像素。loc、glo：两张平涂图；pull：每个像素的偏向（正 = 局部、负 = 全图）；ring 必归全图；
    reach：看原图有没有边的范围（网格像素）。切口分方向：p 归局部、q 归全图时，这里的台阶是 loc[p] 与 glo[q] 的色差。"""
    height, width = ring.shape
    count = height * width
    index = np.arange(count, dtype=np.int32).reshape(height, width)
    gap = np.maximum(cv2.blur(_de(loc, glo).astype(np.float32), (3, 3)) - _SEAM_FREE, 0.0)
    padded = np.pad(cv2.GaussianBlur(photo, (0, 0), 1.0), [(reach, reach), (reach, reach), (0, 0)], mode="edge")
    rows, cols, data = [], [], []
    for axis in (0, 1):
        a, b = (np.s_[:-1], np.s_[1:]) if axis == 0 else (np.s_[:, :-1], np.s_[:, 1:])
        # 原图在这条边两侧、相隔 2·reach − 1 个像素的色差
        low, high = [slice(reach, reach + height), slice(reach, reach + width)], [slice(reach, reach + height), slice(reach, reach + width)]
        n = ring.shape[axis]
        low[axis], high[axis] = slice(1, n), slice(2 * reach, 2 * reach + n - 1)
        edge = _STEP_EDGE * _de(padded[tuple(low)], padded[tuple(high)])
        for p, q in ((a, b), (b, a)):
            cost = _STEP_COST * np.maximum(_de(loc[p], glo[q]) - edge - _STEP_FREE, 0.0) + _SEAM_GAP * (gap[p] + gap[q]) + _SEAM_EPS
            rows.append(index[p].ravel())
            cols.append(index[q].ravel())
            data.append(np.round(1000.0 * cost).astype(np.int32).ravel())
    source, sink = count, count + 1
    pull = np.round(1000.0 * pull).astype(np.int32)
    gain = np.where(ring, 0, np.maximum(pull, 0)).astype(np.int32).ravel()
    loss = np.where(ring, 10_000_000, np.maximum(-pull, 0)).astype(np.int32).ravel()
    inner, outer = np.flatnonzero(gain).astype(np.int32), np.flatnonzero(loss).astype(np.int32)
    if not len(inner):
        return np.zeros(ring.shape, bool)
    rows += [np.full(len(inner), source, np.int32), outer]
    cols += [inner, np.full(len(outer), sink, np.int32)]
    data += [gain[inner], loss[outer]]
    graph = coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(count + 2, count + 2)).tocsr()
    rest = graph - maximum_flow(graph, source, sink).flow
    rest.data = np.maximum(rest.data, 0)
    rest.eliminate_zeros()
    side = np.zeros(count + 2, bool)
    side[breadth_first_order(rest, source, return_predecessors=False)] = True
    return side[:count].reshape(height, width)


# ---------- 在标签图上切开 ----------


def regroup(partition: dict, labels: np.ndarray, source: np.ndarray, below: np.ndarray | None = None) -> dict:
    """按新的标签图重建分区：编号 k 的区域来自原分区的 source[k]，颜色、主体度、类型沿用来源，面积和边界长度重算。
    同一个来源切成的两块之间记成阴影边（两侧同色、不描线）。"""
    source = np.asarray(source, np.int64)
    count = len(source)
    area = np.bincount(labels.ravel(), minlength=count).astype(np.float64)
    hexes = [partition["hex"][int(s)] for s in source]
    out = dict(partition)
    out.update(
        {
            "labels": labels.astype(np.int32),
            "area": area,
            "hex": hexes,
            "palette": palette_shares(hexes, area),
            "region_count": int(np.count_nonzero(area > 0)),
            **{name: np.asarray(partition[name])[source] for name in ("fill", "mean", "saliency", "chroma", "thing") if name in partition},
        }
    )
    if partition.get("pinned") is not None:
        out["pinned"] = np.asarray(partition["pinned"], bool)[source]
    if below is not None:
        out["below"] = np.asarray(below, bool)
        out["source"] = source  # 接缝两侧来自同一个区域的两块，编号相同
    extraction = partition.get("extraction")
    if extraction is None:
        return out
    info = {int(item["id"]): item for item in extraction["regions"]}
    side = np.zeros(count, bool) if below is None else np.asarray(below, bool)
    first: dict[tuple[int, bool], int] = {}
    for k in range(count):
        if area[k] > 0:
            first.setdefault((int(source[k]), bool(side[k])), k)

    def moved(old: int, k: int) -> int:
        """原编号在新分区里的编号：先找与 k 同一侧的，没有再找另一侧的，都没有就是 k 自己。"""
        return first.get((old, bool(side[k])), first.get((old, not side[k]), k))

    regions = []
    for k in range(count):
        src = info.get(int(source[k]))
        if src is None or area[k] <= 0:
            continue
        item = dict(src)
        item["id"] = k
        item["area"] = float(area[k])
        item["material"] = k if item.get("kind") == "material" else moved(int(src["material"]), k)
        if int(src.get("parent", -1)) >= 0:
            item["parent"] = moved(int(src["parent"]), k)
        regions.append(item)
    pairs = {(min(int(item["a"]), int(item["b"])), max(int(item["a"]), int(item["b"]))): item for item in extraction["boundaries"]}
    boundaries = []
    for (a, b), length in _pair_lengths(labels).items():
        p, q = int(source[a]), int(source[b])
        if p == q:
            boundaries.append({"a": a, "b": b, "type": "shadow", "length": float(length), "seam": True})
            continue
        old = pairs.get((min(p, q), max(p, q)))
        boundaries.append({**(old or {"type": "material"}), "a": a, "b": b, "length": float(length)})
    out["extraction"] = {**extraction, "regions": regions, "boundaries": boundaries}
    return out


def palette_shares(hexes: list[str], area: np.ndarray) -> list[dict]:
    """每种填色占的面积比例，从大到小（与 partition["palette"] 同样的格式）。"""
    buckets: dict[str, float] = {}
    for value, pixels in zip(hexes, area.tolist()):
        if pixels > 0:
            buckets[value] = buckets.get(value, 0.0) + float(pixels)
    total = sum(buckets.values()) + 1e-6
    return [{"hex": key, "ratio": round(value / total, 4)} for key, value in sorted(buckets.items(), key=lambda item: -item[1])]


def _compact(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """去掉没有像素的编号。返回 (新标签图, 新编号 → 旧编号)。"""
    used, inverse = np.unique(labels, return_inverse=True)
    return inverse.reshape(labels.shape).astype(np.int32), used.astype(np.int64)


def carve_main(partition: dict, windows: list[dict], flats: list[np.ndarray]) -> dict:
    """全图分区让出窗口：洞、以及贴着洞的错位薄片，改成最近的外侧区域。flats：每个窗口的局部平涂颜色（局部网格）。"""
    labels = np.asarray(partition["labels"], np.int32)
    height, width = labels.shape
    hole = np.zeros(labels.shape, bool)
    for item in windows:
        hole |= item["mask"]
    if not hole.any():
        return partition
    if hole.all():
        # 窗口盖住整张画布：底下留一层原来的分区
        return partition
    limit = _SLIVER * max(height, width) / 896.0
    reach = cv2.distanceTransform((~hole).astype(np.uint8), cv2.DIST_L2, 5)
    drop = hole.copy()
    cut = np.zeros(int(labels.max()) + 1, bool)
    cut[np.unique(labels[hole])] = True
    near = (reach <= limit + 1.0) & ~hole & cut[labels]
    if near.any():
        fill = np.asarray(partition["fill"], np.float32)
        # 薄片所在处局部怎么说：局部的颜色与它接近，说明这一块本来就该延伸到洞外，不动
        seen = np.zeros((*labels.shape, 3), np.float32)
        known = np.zeros(labels.shape, bool)
        for item, flat in zip(windows, flats):
            inside = _window_mask(item["window"], (width, height))
            seen = np.where(inside[..., None], to_main(flat, item["window"], (width, height)), seen)
            known |= inside
        gap = np.where(known, np.sqrt(((seen - fill[labels]) ** 2).sum(axis=2)), 0.0)
        outside = np.where(hole, -1, labels)
        for label in np.flatnonzero(cut).tolist():
            piece = outside == label
            if not (piece & near).any():
                continue
            comp, num = ndimage.label(piece)
            if num == 0:
                continue
            index = np.arange(1, num + 1)
            far = np.atleast_1d(ndimage.maximum(reach, comp, index))
            off = np.atleast_1d(ndimage.mean(gap, comp, index))
            for k in np.flatnonzero((far <= limit) & (off > _SLIVER_DE)).tolist():
                drop |= comp == k + 1
    if drop.all():
        drop = hole
    _dist, (iy, ix) = ndimage.distance_transform_edt(drop, return_indices=True)
    new, source = _compact(labels[iy, ix])
    return {**regroup(partition, new, source), "seam": _from_seam(hole)}


def _from_seam(inside: np.ndarray) -> np.ndarray:
    """每个像素离接缝多远（标签像素，两侧都算）：全图和局部各画各的，越靠近接缝越要贴着边界走，两边的线才对得上。"""
    grown = [cv2.distanceTransform(side.astype(np.uint8), cv2.DIST_L2, 5) for side in (inside, ~inside) if side.any()]
    return np.maximum.reduce(grown).astype(np.float32)


def digest(partition: dict) -> str:
    """切过的分区的内容标识，给几何缓存当键。"""
    blob = hashlib.sha1(np.ascontiguousarray(partition["labels"]).tobytes())
    for name in ("fill", "area", "saliency", "chroma", "below", "seam"):
        if partition.get(name) is not None:
            blob.update(np.ascontiguousarray(partition[name]).tobytes())
    return "focus:" + blob.hexdigest()[:24]


def cut_local(partition: dict, item: dict) -> dict:
    """局部分区沿接缝切成内外两半。外侧的区域记在 below 里：排在最底层、不输出，只为让接缝两侧共用弧、描线照常判断。"""
    labels = np.asarray(partition["labels"], np.int32)
    height, width = labels.shape
    inside = inside_mask(item, (width, height))
    count = int(labels.max()) + 1
    # 接缝切下来的碎屑：比 _tiny 小、又挨着接缝的内侧小块并给相邻的内侧区域
    tiny = max(12, int(round((2.2 * float(item["zoom"]) * width / max(item["scene"]["size"]["width"], 1)) ** 2)))
    inner = np.where(inside, labels, -1)
    whole = np.bincount(labels.ravel(), minlength=count)
    kept = np.bincount(labels[inside], minlength=count)
    crumbs = np.zeros(labels.shape, bool)
    for label in np.flatnonzero((kept > 0) & (kept < whole)).tolist():
        comp, num = ndimage.label(inner == label)
        sizes = np.bincount(comp.ravel(), minlength=num + 1)
        small = np.flatnonzero(sizes[1:] < tiny) + 1
        if len(small):
            crumbs |= np.isin(comp, small)
    solid = inside & ~crumbs
    if crumbs.any() and solid.any():
        _dist, (iy, ix) = ndimage.distance_transform_edt(~solid, return_indices=True)
        inner = np.where(crumbs, labels[iy, ix], inner)
    # 跨接缝的区域，洞里剩下的几块各算各的：每一块对着的全图颜色可以不同（天空上半截深、下半截浅）
    extra: list[int] = []
    for label in np.flatnonzero((kept > 0) & (kept < whole)).tolist():
        comp, num = ndimage.label(inner == label)
        for k in range(2, num + 1):
            inner = np.where(comp == k, 2 * count + len(extra), inner)
            extra.append(label)
    # 离洞远的外侧区域并成一块，省下它们的几何
    away = cv2.distanceTransform((~inside).astype(np.uint8), cv2.DIST_L2, 5) if inside.any() else np.full(labels.shape, np.inf)
    far = ~inside & (away > _NEAR)
    split = np.where(inside, inner, labels + count)
    origin = np.concatenate([np.arange(count), np.arange(count), np.asarray(extra, np.int64)]).astype(np.int64)
    if far.any():
        # 借用外侧面积最大的区域的编号
        big = int(np.bincount(labels[far], minlength=count).argmax())
        split[far] = big + count
    new, used = _compact(split)
    out = regroup(partition, new, origin[used], below=(used >= count) & (used < 2 * count))
    return {**out, "seam": _from_seam(inside)} if inside.any() and not inside.all() else out


def inside_mask(item: dict, size: tuple[int, int]) -> np.ndarray:
    """接缝以内的像素（局部网格上）。全图网格上的掩码先平滑再放大，边界是光滑的。"""
    soft = cv2.GaussianBlur(item["mask"].astype(np.float32), (0, 0), 1.0)
    # 窗口贴着画布边的一侧平滑时按边缘值延伸（cv2 默认反射），不会缩进来
    return to_local(soft, item["window"], size) > 0.5


# ---------- 颜色 ----------


def align_colors(partition: dict, around: np.ndarray, palette: dict[str, np.ndarray],
                 loose: bool = False, touch: float = 0.0) -> tuple[dict, dict[int, str]]:
    """局部的颜色向全图靠齐。around：局部网格上每个像素在全图里的填色编号（palette 键的序号）；palette：全图填色 {hex: OKLab}。
    loose（重绘时，见 redraw.py）：全图并得更狠，渐变的天空成了一块，跨接缝的同一个面深浅可以差得更多（_SEAM_DEEP）；
    但色味要更像才靠齐（_SEAM_TINT、_SNAP_TINT）——块大、颜色少，皮肤换成头发的灰一眼就看得到。
    touch：接触的长度到这个面大小（面积的平方根）的这么多倍，才算跨过接缝的同一个面：自动放大的脸整张在窗里，边上只碰到几个像素。
    返回 (新分区, {跨接缝并且改用了洞外颜色的局部区域: 那种颜色})。"""
    labels = partition["labels"]
    below = partition.get("below")
    if below is None or not palette or bool(np.all(below)):
        return partition, {}
    count = len(below)
    source = np.asarray(partition["source"], np.int64)
    names = list(palette)
    colors = np.stack([np.asarray(palette[name], np.float64) for name in names])
    fill = np.asarray(partition["fill"], np.float64)
    hexes = list(partition["hex"])
    # 同一个面跨过接缝：内侧像素所在的区域 × 外侧像素在全图里的颜色，按接缝长度计票
    votes = np.zeros((count, len(names)))
    touching = set()
    for a, b, na, nb in ((labels[:, :-1], labels[:, 1:], around[:, :-1], around[:, 1:]), (labels[:-1], labels[1:], around[:-1], around[1:])):
        edge = a != b
        for near, other, tone in ((a, b, nb), (b, a, na)):
            hit = edge & ~below[near] & below[other] & (source[near] == source[other])
            np.add.at(votes, (near[hit], tone[hit]), 1.0)
        hit = edge & ~below[a] & ~below[b]
        keys = np.unique(np.minimum(a[hit], b[hit]).astype(np.int64) * count + np.maximum(a[hit], b[hit]))
        touching.update((int(k // count), int(k % count)) for k in keys.tolist())
    gaps = np.sqrt(((fill[:, None, :] - colors[None, :, :]) ** 2).sum(axis=2))
    tints = np.sqrt(((fill[:, None, 1:] - colors[None, :, 1:]) ** 2).sum(axis=2))
    # 鲜艳的蓝天色味差 0.03 看不出来，淡的皮肤差 0.03 就换了颜色：跨接缝的按自己的色度算
    seam_tint = np.maximum(_SEAM_TINT * np.hypot(fill[:, 1], fill[:, 2]), _SNAP_TINT) if loose else np.full(count, np.inf)
    seam_de, snap_tint = (_SEAM_DEEP, _SNAP_TINT) if loose else (_SEAM_DE, np.inf)
    target = np.full(count, -1, np.int64)
    strength = np.zeros(count)  # 跨接缝的按接缝长度，只是颜色相近的记 0
    pinned = partition.get("pinned")  # 脸上的皮肤（可选，见 faces.calm）：全图和窗口本来就用同一种，不改
    free = ~below if pinned is None else ~below & ~pinned
    for k in np.flatnonzero(free & (np.asarray(partition["area"]) > 0)).tolist():
        best = int(votes[k].argmax())
        if votes[k, best] >= max(4.0, touch * math.sqrt(float(partition["area"][k]))) and gaps[k, best] <= seam_de and tints[k, best] <= seam_tint[k]:
            target[k], strength[k] = best, votes[k, best]
            continue
        best = int(np.where(tints[k] <= snap_tint, gaps[k], np.inf).argmin())
        if gaps[k, best] <= _SNAP_DE and tints[k, best] <= snap_tint:
            target[k] = best
    # 相邻两块原来分得清的，对齐后不许同色：撤掉接缝短的、离得远的那一个
    for _round in range(6):
        clash = [(p, q) for p, q in touching if target[p] >= 0 and target[p] == target[q] and _de(fill[p], fill[q]) >= _KEEP_DE]
        if not clash:
            break
        for p, q in clash:
            if target[p] >= 0 and target[p] == target[q]:
                loser = p if (strength[p], -gaps[p, target[p]]) < (strength[q], -gaps[q, target[q]]) else q
                target[loser], strength[loser] = -1, 0.0
    new_fill = np.asarray(partition["fill"], np.float32).copy()
    faced = {}
    for k in np.flatnonzero(target >= 0).tolist():
        new_fill[k] = colors[target[k]]
        hexes[k] = names[int(target[k])]
        if strength[k] > 0:
            faced[k] = hexes[k]
    out = dict(partition)
    out.update({"fill": new_fill, "hex": hexes, "palette": palette_shares(hexes, np.where(below, 0.0, partition["area"]))})
    return out, faced


def color_codes(partition: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """每个像素的填色编号，以及 {hex: OKLab}（编号就是字典里的次序）。"""
    palette: dict[str, np.ndarray] = {}
    index = np.zeros(len(partition["hex"]), np.int64)
    order: dict[str, int] = {}
    for k, value in enumerate(partition["hex"]):
        if partition["area"][k] <= 0:
            continue
        if value not in order:
            order[value] = len(order)
            palette[value] = np.asarray(partition["fill"][k], np.float64)
        index[k] = order[value]
    return index[partition["labels"]], palette


class Canvas:
    """并好的画面：每个像素的填色。窗口一个接一个叠上去——后一个窗口的接缝对面可能是前一个窗口。"""

    def __init__(self, partition: dict):
        codes, self._colors = color_codes(partition)
        self._codes = codes.astype(np.float32)
        self._areas = [(value, float(pixels)) for value, pixels in zip(partition["hex"], partition["area"])]

    def align(self, item: dict, cut: dict, loose: bool = False, touch: float = 0.0) -> tuple[dict, dict[int, str]]:
        """切开的局部分区（cut_local）的颜色向眼前的画面靠齐，见 align_colors。"""
        height, width = cut["labels"].shape
        around = np.rint(to_local(self._codes, item["window"], (width, height), nearest=True)).astype(np.int64)
        return align_colors(cut, around, self._colors, loose, touch)

    def put(self, item: dict, cut: dict) -> None:
        """把切好、配好色的局部分区并进来。"""
        own, colors = color_codes(cut)
        for value, color in colors.items():
            self._colors.setdefault(value, color)
        order = {value: k for k, value in enumerate(self._colors)}
        lut = np.array([order[value] for value in colors] or [0], np.float32)
        size = (self._codes.shape[1], self._codes.shape[0])
        self._codes = np.where(item["mask"], to_main(lut[own], item["window"], size, self._codes, nearest=True), self._codes)
        kept = ~cut["below"]
        ratio = float(item["mask"].sum()) / max(float(cut["area"][kept].sum()), 1.0)
        self._areas += [(cut["hex"][k], float(cut["area"][k]) * ratio) for k in np.flatnonzero(kept).tolist()]

    def shares(self) -> list[dict]:
        return palette_shares([value for value, _ in self._areas], np.array([pixels for _, pixels in self._areas]))

    def limit(self, most: int, windows: list[np.ndarray], fixed=(), accent: float = 0.0) -> dict[str, str]:
        """整幅画（全图加窗口）的颜色超过 most 种时，两种两种地并，返回 {原来的颜色: 改成的颜色}（没变的不列）；不超过时为空。
        并后的颜色取两种按面积的平均（色度取色度的平均，不发灰）：两边各让一小步，比一方照用另一方的（脸借了裙子的粉）看不出来得多。
        代价 = 并后两边走样的总量（Ward），换色相比只差明暗糟得多，a、b 的差按 _LIMIT_HUE 算；窗口里的面积算 _LIMIT_FOCUS 倍；
        相邻又分得清的两种：只差明暗的（同一件背心的受光和暗部）加倍，色味也不同的放到最后（并了就少一条轮廓）。
        fixed：不许变的颜色（脸上的皮肤）：几乎一样的并给它，其余的不和它并。
        accent：鲜艳的颜色至少按画面的这么大一份算（0 = 不管）：按面积算，樱桃的大红永远是最先被并掉的那个。"""
        names = list(self._colors)
        count = len(names)
        codes = np.rint(self._codes).astype(np.int64)
        value = np.ones(codes.shape)
        for mask in windows:  # 布尔图：整片都要紧；数值图：各处要紧多少（0–1）
            value = np.maximum(value, _LIMIT_FOCUS * np.asarray(mask, np.float64))
        weight = np.bincount(codes.ravel(), weights=value.ravel(), minlength=count)
        # 很小的色块在全图的网格上可能一个像素都没有：按记下的面积算
        order = {name: k for k, name in enumerate(names)}
        noted = np.zeros(count)
        for name, pixels in self._areas:
            if pixels > 0:  # 并掉的区域还占着编号，颜色没有登记
                noted[order[name]] += pixels
        weight = np.maximum(weight, noted)
        live = weight > 0
        if np.count_nonzero(live) <= most:
            return {}
        touch = np.zeros((count, count))
        for a, b in ((codes[:, :-1], codes[:, 1:]), (codes[:-1], codes[1:])):
            edge = a != b
            np.add.at(touch, (a[edge], b[edge]), 1.0)
        touch += touch.T
        lab = np.array([self._colors[name] for name in names], np.float64)
        chroma = np.hypot(lab[:, 1], lab[:, 2])
        if accent > 0:
            weight = np.where(live & (chroma >= _ACCENT), np.maximum(weight, accent * codes.size), weight)
        reach = _LIMIT_TOUCH * math.hypot(*codes.shape)
        into = np.arange(count)
        still = np.array([name in fixed for name in names], bool)
        while np.count_nonzero(live) > most:
            gap = lab[:, None] - lab[None]
            tint = (gap[..., 1:] ** 2).sum(axis=2)
            close = (touch >= reach) & (np.sqrt((gap**2).sum(axis=2)) >= _KEEP_DE)
            both = weight[:, None] * weight[None] / np.maximum(weight[:, None] + weight[None], 1e-9)
            cost = both * (gap[..., 0] ** 2 + _LIMIT_HUE * tint) / codes.size
            cost = cost * np.where(close, 2.0, 1.0) + (close & (tint >= _LIMIT_TINT**2))
            cost[~live[:, None] | ~live[None]] = np.inf
            if still.any():
                cost[(still[:, None] | still[None]) & (np.sqrt((gap**2).sum(axis=2)) > _FIXED_DE)] = np.inf
                cost[still[:, None] & still[None]] = np.inf
                if not np.isfinite(cost).any():
                    break
            np.fill_diagonal(cost, np.inf)
            x, y = divmod(int(cost.argmin()), count)
            x, y = (x, y) if weight[x] <= weight[y] else (y, x)
            x, y = (y, x) if still[x] else (x, y)
            share = 0.0 if still[y] else weight[x] / (weight[x] + weight[y])
            lab[y] = share * lab[x] + (1.0 - share) * lab[y]
            chroma[y] = share * chroma[x] + (1.0 - share) * chroma[y]
            now = math.hypot(lab[y, 1], lab[y, 2])
            if now > 1e-6:
                lab[y, 1:] *= chroma[y] / now
            weight[y] += weight[x]
            touch[y] += touch[x]
            touch[:, y] += touch[:, x]
            live[x] = False
            into[into == x] = y
        merged = set(into[into != np.arange(count)].tolist()) - set(np.flatnonzero(still).tolist())
        final = {k: lab_to_hex(lab[k]) if k in merged else names[k] for k in np.flatnonzero(live).tolist()}
        moved = {names[k]: final[int(into[k])] for k in range(count) if int(into[k]) in final and final[int(into[k])] != names[k]}
        self._areas = [(moved.get(name, name), pixels) for name, pixels in self._areas]
        return moved

    def settle(self, most: int, windows: list[np.ndarray], fixed=(), loud=()) -> dict[str, str]:
        """同 limit，用颜色收拢那套并色的算法（swatches.settle）：分量按面积的平方根算，挨着的两种不并，五官（loud）加倍，皮肤（fixed）不动。"""
        from stage3 import swatches

        names = list(self._colors)
        codes = np.rint(self._codes).astype(np.int64)
        value = np.ones(codes.shape)
        for mask in windows:
            value = np.maximum(value, _LIMIT_FOCUS * np.asarray(mask, np.float64))
        area = np.bincount(codes.ravel(), weights=value.ravel(), minlength=len(names))
        order, noted = {name: k for k, name in enumerate(names)}, np.zeros(len(names))
        for name, pixels in self._areas:
            if pixels > 0:
                noted[order[name]] += pixels
        area = np.maximum(area, noted)
        alive = np.flatnonzero(area > 0)
        if len(alive) <= most:
            return {}
        place = np.full(len(names), -1, np.int64)
        place[alive] = np.arange(len(alive))
        touch = np.zeros((len(alive), len(alive)))
        for a, b in ((codes[:, :-1], codes[:, 1:]), (codes[:-1], codes[1:])):
            edge = a != b
            np.add.at(touch, (place[a[edge]], place[b[edge]]), 1.0)
        touch += touch.T
        around = np.maximum(touch.sum(axis=1), 1.0)
        board = {"fill": np.array([self._colors[names[k]] for k in alive], np.float64), "hex": [names[k] for k in alive], "area": area[alive], "saliency": np.full(len(alive), 0.5),
                 "extraction": {"boundaries": [{"a": int(a), "b": int(b), "meet": math.sqrt(touch[a, b] / min(around[a], around[b])), "kin": 0.0} for a, b in zip(*np.nonzero(np.triu(touch)))]}}
        pick = lambda some: [int(place[order[name]]) for name in set(some) if name in order and place[order[name]] >= 0]
        final = swatches.settle(board, most, pick(fixed), pick(loud))["hex"]
        moved = {name: new for name, new in zip(board["hex"], final) if name != new}
        self._areas = [(moved.get(name, name), pixels) for name, pixels in self._areas]
        return moved


# ---------- 搬到全图坐标 ----------


def mapping(item: dict, size: tuple[int, int]) -> tuple[float, float, float, float]:
    """局部显示坐标 → 全图显示坐标：x' = ox + fx·x，y' = oy + fy·y。"""
    x0, y0, x1, y1 = item["window"]
    lw, lh = item["scene"]["size"]["width"], item["scene"]["size"]["height"]
    return x0 * size[0], y0 * size[1], (x1 - x0) * size[0] / lw, (y1 - y0) * size[1] / lh


def line_width(width: float, item: dict, size: tuple[int, int]) -> float:
    """局部场景用的线宽参数：搬回全图坐标后是全图线宽的 LINE_SCALE 倍（两边的参数都按各自的画面长边折算）。"""
    _ox, _oy, fx, fy = mapping(item, size)
    side = max(item["scene"]["size"]["width"], item["scene"]["size"]["height"])
    return width * LINE_SCALE * max(size) / (0.5 * (fx + fy)) / side


def place_shapes(shapes: list[dict], item: dict, size: tuple[int, int], group: str, start: int) -> list[dict]:
    """局部的色块搬到全图坐标，归到 group 组，编号从 start 起、叠在前面的色块之上。"""
    where = mapping(item, size)
    return [{**shape, "id": start + k, "region": -1, "group": group, "z": start + k + 1,
             "commands": move_commands(shape["commands"], where), "anchors": move_anchors(shape["anchors"], where)}
            for k, shape in enumerate(shapes)]


def place_strokes(strokes: list[dict], item: dict, size: tuple[int, int], later: list[np.ndarray]) -> list[dict]:
    """局部的线搬到全图坐标，只留接缝以内的（轮廓线就画在接缝上，放宽一点）；后面的窗口（later：它们的掩码）盖住的部分也去掉。"""
    where = mapping(item, size)
    within = mask_test(item["mask"], size, 1.5)
    covered = [mask_test(mask, size) for mask in later]
    out = []
    for stroke in strokes:
        pieces = clip_path(move_commands(stroke["commands"], where), within, True, 2.0)
        for test in covered:
            pieces = [piece for commands, _closed in pieces for piece in clip_path(commands, test, False, 2.0)]
        width = float(stroke["paint_width"]) * 0.5 * (where[2] + where[3])
        if stroke["mode"] != "outline":
            width = max(1.0, width)
        out += [{**stroke, "commands": commands, "closed": closed and stroke["closed"], "paint_width": width} for commands, closed in pieces]
    return out


def keep_outside(strokes: list[dict], masks: list[np.ndarray], size: tuple[int, int]) -> list[dict]:
    """全图的线去掉窗口里的部分。"""
    hole = mask_test(np.logical_or.reduce(masks), size)
    return [{**stroke, "commands": commands, "closed": closed and stroke["closed"]}
            for stroke in strokes for commands, closed in clip_path(stroke["commands"], hole, False, 2.0)]


def move_commands(commands: list[dict], where) -> list[dict]:
    ox, oy, fx, fy = where
    out = []
    for cmd in commands:
        item = {"op": cmd["op"]}
        for key in ("p", "h1", "h2"):
            if cmd.get(key) is not None:
                item[key] = [round(ox + fx * float(cmd[key][0]), 2), round(oy + fy * float(cmd[key][1]), 2)]
        out.append(item)
    return out


def move_anchors(anchors: list[dict], where) -> list[dict]:
    ox, oy, fx, fy = where
    out = []
    for anchor in anchors:
        item = dict(anchor)
        for key in ("p", "h_in", "h_out"):
            if anchor.get(key) is not None:
                item[key] = [round(ox + fx * float(anchor[key][0]), 2), round(oy + fy * float(anchor[key][1]), 2)]
        out.append(item)
    return out


# ---------- 按掩码裁线 ----------


def mask_test(mask: np.ndarray, size: tuple[int, int], grow: float = 0.0):
    """返回函数 pts（显示坐标，N×2）→ 是否在掩码里。grow > 0 时掩码向外扩这么多显示像素（< 0 向内缩）。"""
    height, width = mask.shape
    sx, sy = width / size[0], height / size[1]
    field = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0)
    level = 0.5
    if grow:
        out = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) if (~mask).any() else np.zeros(mask.shape, np.float32)
        into = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5) if mask.any() else np.zeros(mask.shape, np.float32)
        field, level = (into - out).astype(np.float32), -grow * 0.5 * (sx + sy)

    def inside(points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, np.float64).reshape(-1, 2)
        mx = (pts[:, 0] * sx - 0.5).astype(np.float32).reshape(-1, 1)
        my = (pts[:, 1] * sy - 0.5).astype(np.float32).reshape(-1, 1)
        out_pts = np.empty(len(pts), np.float32)
        for start in range(0, len(pts), 30000):  # cv2.remap 的边长上限是 32767
            part = slice(start, start + 30000)
            out_pts[part] = cv2.remap(field, mx[part], my[part], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
        return out_pts > level

    return inside


def clip_path(commands: list[dict], inside, keep: bool, min_len: float = 0.0) -> list[tuple[list[dict], bool]]:
    """按 inside（见 mask_test）裁一条路径，留下 inside == keep 的部分。返回 [(命令, 是否闭合)]；
    整条都留下时原样返回。曲线在切点处按 de Casteljau 分开，形状不变；短于 min_len 的残段丢掉。"""
    segs: list[tuple] = []
    cursor = start = None
    closed = False
    for cmd in commands:
        op = cmd["op"]
        if op == "M":
            cursor = start = np.asarray(cmd["p"], np.float64)
            continue
        if cursor is None:
            continue
        if op == "Z":
            closed = True
            if np.hypot(*(cursor - start)) > 1e-6:
                segs.append((cursor, None, None, start))
            cursor = start
            continue
        end = np.asarray(cmd["p"], np.float64)
        if op == "C":
            segs.append((cursor, np.asarray(cmd["h1"], np.float64), np.asarray(cmd["h2"], np.float64), end))
        else:
            segs.append((cursor, None, None, end))
        cursor = end
    if not segs:
        return []
    counts = [max(2, int(math.ceil(_span(seg)))) for seg in segs]
    pts = np.concatenate([_points(seg, np.linspace(0.0, 1.0, n + 1)) for seg, n in zip(segs, counts)])
    state = inside(pts) == keep
    if state.all():
        return [(commands, closed)]
    if not state.any():
        return []
    runs: list[list[tuple]] = []
    offset = 0
    joined = False  # 上一段的末端是否连着当前这一串
    for seg, n in zip(segs, counts):
        ts = np.linspace(0.0, 1.0, n + 1)
        flags = state[offset : offset + n + 1]
        offset += n + 1
        edges = np.flatnonzero(flags[1:] != flags[:-1])
        cuts = [_bisect(seg, ts[i], ts[i + 1], bool(flags[i]), inside, keep) for i in edges.tolist()]
        marks = [0.0, *cuts, 1.0]
        on = bool(flags[0])
        for t0, t1 in zip(marks[:-1], marks[1:]):
            if on and t1 - t0 > 1e-6:
                piece = _sub(seg, t0, t1)
                if joined and t0 == 0.0:
                    runs[-1].append(piece)
                else:
                    runs.append([piece])
                joined = t1 == 1.0
            elif t1 - t0 > 1e-6:
                joined = False
            on = not on
    # 闭合路径：头尾两串在起点相连，接成一串
    if closed and len(runs) > 1 and state[0] and state[-1]:
        runs[0] = runs.pop() + runs[0]
    out = []
    for run in runs:
        if sum(_span(seg) for seg in run) < min_len:
            continue
        cmds = [{"op": "M", "p": _xy(run[0][0])}]
        for _p0, h1, h2, p1 in run:
            cmds.append({"op": "L", "p": _xy(p1)} if h1 is None else {"op": "C", "p": _xy(p1), "h1": _xy(h1), "h2": _xy(h2)})
        out.append((cmds, False))
    return out


def _xy(point) -> list[float]:
    return [round(float(point[0]), 2), round(float(point[1]), 2)]


def _span(seg) -> float:
    p0, h1, h2, p1 = seg
    if h1 is None:
        return float(np.hypot(*(p1 - p0)))
    return float(np.hypot(*(h1 - p0)) + np.hypot(*(h2 - h1)) + np.hypot(*(p1 - h2)))


def _points(seg, ts: np.ndarray) -> np.ndarray:
    p0, h1, h2, p1 = seg
    t = ts[:, None]
    if h1 is None:
        return p0 + (p1 - p0) * t
    u = 1.0 - t
    return u * u * u * p0 + 3 * u * u * t * h1 + 3 * u * t * t * h2 + t * t * t * p1


def _bisect(seg, lo: float, hi: float, first: bool, inside, keep: bool) -> float:
    for _step in range(6):
        mid = 0.5 * (lo + hi)
        if bool((inside(_points(seg, np.array([mid]))) == keep)[0]) == first:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _sub(seg, t0: float, t1: float):
    """一段直线或三次曲线在 [t0, t1] 上的部分。"""
    if t0 <= 0.0 and t1 >= 1.0:
        return seg
    p0, h1, h2, p1 = seg
    if h1 is None:
        return p0 + (p1 - p0) * t0, None, None, p0 + (p1 - p0) * t1
    if t1 < 1.0:
        a, b, c = p0 + (h1 - p0) * t1, h1 + (h2 - h1) * t1, h2 + (p1 - h2) * t1
        d, e = a + (b - a) * t1, b + (c - b) * t1
        p1 = d + (e - d) * t1
        h1, h2 = a, d
    if t0 > 0.0:
        s = t0 / t1
        a, b, c = p0 + (h1 - p0) * s, h1 + (h2 - h1) * s, h2 + (p1 - h2) * s
        d, e = a + (b - a) * s, b + (c - b) * s
        p0 = d + (e - d) * s
        h1, h2 = e, c
    return p0, h1, h2, p1
