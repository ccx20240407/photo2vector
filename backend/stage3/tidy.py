"""按证据整理色块边界（D-3′）：有真实边缘的边界原样保留，没有的大胆概括。

绘制层的一步，在共享边界弧（planar_map）之前改标签图，不改提取结果：

1. 证据（arc_evidence）：沿每段边界弧量「平坦处的清楚阶跃」——法向两侧的颜色差沿弧做向量平均，
   除以两侧较平静一侧的局部繁忙度（周边抑制的思路，同 Grigorescu 等 2003 的非经典感受野抑制）。
   纹理区（毛发、岩石）里处处有梯度，边界又随纹理乱拐，比值小；平坦处的孤立边缘、墨线的填色一侧比值大。
   一段边界有没有支持，看的是一整段，不是一个像素。
2. 冻结：有支持的边界像素及其附近；实度够的阶段二墨线附近；细区域（字母、牙齿、墨线网）整块；
   大区域里贴着清楚阶跃的细部（吸管、窄桥）。冻结的像素一个也不动。
3. 其余像素做多相阈值动力学（Merriman–Bence–Osher）：每个标签的指示图做高斯模糊，每个像素取得分最高的标签，
   重复几次。它近似多相平均曲率流：比 σ 窄的凸起和凹口被抹掉，边界变直、变圆，交汇点自然落在 120° 附近。
4. 防护：演化掐断窄颈后断下来的小岬角（无支持）并入四周最多的标签；被孤立的冻结像素周围局部撤销；
   面积损失过多或块数变多的区域整块撤销。区域只会少掉岬角，不会整个消失。

另有两项在几何规整里起作用（regularize 读 support，arcs 读 arc_tuck_simplify）：
- tidy_boost：无支持处的概括尺度和细结构保护按证据放宽；
- tidy_hidden：被上层盖住的贴边垫入段在走廊里拉直，不照抄可见弧的起伏（可见几何不变）。

全部是传统图像处理，不含任何学习模型。"""

from __future__ import annotations

import math

import cv2
import numpy as np

TIDY_DEFAULTS = {
    # 概括尺度（长边 1024 时的显示像素）：阈值动力学的高斯 σ；0 = 关闭（与关闭前逐位相同）
    "tidy_scale": 0.0,
    # 阈值动力学的迭代次数
    "tidy_iters": 6,
    # 证据门槛（ρ，见 arc_evidence）：低于 lo 算无支持，高于 hi 算有支持，中间线性过渡；支持度 ≥ 0.5 的边界冻结
    "tidy_lo": 1.0,
    "tidy_hi": 1.8,
    # 隐藏段拉直：被上层盖住、贴边垫入的轮廓不再照抄可见弧的起伏，在走廊里拉成直线（可见几何不变）；0 = 关闭
    "tidy_hidden": 0,
    # 细部冻结的反差门槛（OKLab ΔE，法向 ±3 像素的阶跃沿弧平均）：0 = 不冻结大区域里的细部
    "tidy_step": 0.15,
    # 墨线冻结：实度不低于此值的阶段二笔画附近不动；0 = 不看墨线
    "tidy_ink": 0.3,
    # 几何规整里按证据放宽：无支持处的概括尺度 = geo_scale × (1 + tidy_boost)，有支持处不变；0 = 关闭
    "tidy_boost": 0.0,
    # 一个区域最多让出的面积比例，超过就把原来的像素还给它
    "tidy_keep": 0.35,
    # 细区域固定：局部厚度（内切圆盘半径）小于 tidy_thin × σ 的像素占一半以上的区域整块不动
    "tidy_thin": 0.8,
}

TIDY_RANGES = {
    "tidy_scale": (0.0, 40.0),
    "tidy_iters": (0, 20),
    "tidy_lo": (0.0, 20.0),
    "tidy_hi": (0.0, 20.0),
    "tidy_keep": (0.0, 1.0),
    "tidy_boost": (0.0, 10.0),
    "tidy_ink": (0.0, 1.0),
    "tidy_step": (0.0, 2.0),
    "tidy_hidden": (0, 1),
    "tidy_thin": (0.0, 10.0),
}

TIDY_INTS = {"tidy_iters", "tidy_hidden"}


def key(params: dict) -> tuple:
    """几何缓存键里属于整理的部分。"""
    return tuple(round(float(params[name]), 5) for name in TIDY_DEFAULTS)


# ---------- 证据 ----------


def edge_fields(lab: np.ndarray, busy_sigma: float = 2.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (轻度平滑的 OKLab, 局部繁忙度, 梯度大小)。繁忙度 = 颜色梯度大小（ΔE / 工作像素）的局部高斯平均：
    纹理区（毛发、岩石、织物）处处有梯度，平坦区接近 0。"""
    lab = np.asarray(lab, np.float32)
    blur = cv2.GaussianBlur(lab, (0, 0), 1.0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    if gx.ndim == 2:
        gx, gy = gx[..., None], gy[..., None]
    mag = np.sqrt((gx * gx + gy * gy).sum(axis=2))
    busy = cv2.GaussianBlur(mag, (0, 0), busy_sigma)
    return blur, busy.astype(np.float32), mag.astype(np.float32)


def region_busyness(labels: np.ndarray, mag: np.ndarray, inset: float = 2.0) -> np.ndarray:
    """每个区域内部（离边界至少 inset 像素）的平均梯度：字母、牙齿、色块内部平坦，岩石、毛发内部繁忙。
    太细、没有内部像素的区域退回用全部像素。"""
    from stage3.regularize import interior_distance

    count = int(labels.max()) + 1
    flat = labels.ravel()
    values = mag.ravel().astype(np.float64)
    inner = (interior_distance(labels) + 0.5 >= inset).ravel()
    n_in = np.bincount(flat[inner], minlength=count)
    sum_in = np.bincount(flat[inner], weights=values[inner], minlength=count)
    n_all = np.bincount(flat, minlength=count)
    sum_all = np.bincount(flat, weights=values, minlength=count)
    out = np.where(n_in >= 4, sum_in / np.maximum(n_in, 1), sum_all / np.maximum(n_all, 1))
    return np.nan_to_num(out, nan=0.0)


def _sample(field: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """角点坐标（像素 (x, y) 占 [x, x+1]）上双线性取样。"""
    mx = (pts[:, 0] - 0.5).astype(np.float32).reshape(1, -1)
    my = (pts[:, 1] - 0.5).astype(np.float32).reshape(1, -1)
    out = cv2.remap(field, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(len(pts), -1) if field.ndim == 3 else out.ravel()


def _running_mean(values: np.ndarray, window: int, closed: bool) -> np.ndarray:
    if len(values) <= 2 * window + 1:
        return np.repeat(values.mean(axis=0, keepdims=True), len(values), axis=0)
    kernel = np.ones(2 * window + 1) / (2 * window + 1)
    mode = "wrap" if closed else "reflect"
    if values.ndim == 1:
        return np.convolve(np.pad(values, window, mode=mode), kernel, mode="valid")
    return np.stack([np.convolve(np.pad(values[:, c], window, mode=mode), kernel, mode="valid") for c in range(values.shape[1])], axis=1)


def arc_evidence(pm: dict, blur: np.ndarray, busy: np.ndarray, region_busy: np.ndarray | None = None, step: float = 3.0,
                 reach: float = 7.0, window: int = 8, steps: list | None = None) -> list[np.ndarray]:
    """每段弧每个角点的边缘证据 ρ（无量纲）：

    - 反差 a：法向两侧各 step 像素的颜色差（向量），沿弧滑动平均后取模。只有位置稳定、方向一致的阶跃才留得下来；
      纹理里的边界一会儿亮一会儿暗，平均就抵消了；缓变（柔和阴影、虚焦）在 ±step 内本来就没多少差。
    - 周边：法向两侧各 reach 像素处的繁忙度取较小的一侧（只要有一侧是平坦的，这条边就是「孤立」的边缘：
      墨线的填色一侧、脸的轮廓、镜框外的皮肤），同样沿弧平均。
    - ρ = a / (8 × 周边 + 0.03)：平坦处的清楚阶跃 ρ 大；两侧都是纹理的边界 ρ 小。
    画布边上的弧（一侧是画外）记 +∞。给了 steps（列表）时，把每段弧的反差 a 也追加进去。"""
    from stage3.regularize import chain_tangents

    out = []
    for arc in pm["arcs"]:
        pts = arc["pts"].astype(np.float64)
        if arc["left"] < 0 or arc["right"] < 0:
            out.append(np.full(len(pts), np.inf))
            if steps is not None:
                steps.append(np.full(len(pts), np.inf))
            continue
        closed = bool(arc["closed"])
        tan = chain_tangents(pts, False, 3)
        normal = np.stack((-tan[:, 1], tan[:, 0]), axis=1)
        diff = _sample(blur, pts + step * normal) - _sample(blur, pts - step * normal)
        a = np.sqrt((_running_mean(diff, window, closed) ** 2).sum(axis=1))
        # 法向 +n 指向弧的右侧区域，-n 指向左侧
        right = _sample(busy, pts + reach * normal)
        left = _sample(busy, pts - reach * normal)
        if region_busy is not None:
            right = np.minimum(right, region_busy[arc["right"]])
            left = np.minimum(left, region_busy[arc["left"]])
        calm = np.minimum(left, right)
        calm = _running_mean(calm, window, closed)
        out.append(a / (8.0 * calm + 0.03))
        if steps is not None:
            steps.append(a)
    return out


def arc_support(evidence: list[np.ndarray], lo: float, hi: float) -> list[np.ndarray]:
    """证据按 lo / hi 线性映射到支持度 ∈ [0, 1]。"""
    span = max(hi - lo, 1e-9)
    return [np.clip((item - lo) / span, 0.0, 1.0) for item in evidence]


def support_map(pm: dict, support: list[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """把弧上的支持度落回像素：每个角点周围四个像素取最大值。"""
    height, width = shape
    out = np.zeros((height + 1, width + 1), np.float32)
    for arc, sup in zip(pm["arcs"], support):
        pts = arc["pts"].astype(np.int64)
        np.maximum.at(out, (pts[:, 1], pts[:, 0]), sup.astype(np.float32))
    # 角点 (x, y) 周围的像素是 (x-1..x, y-1..y)
    pix = np.maximum(np.maximum(out[:-1, :-1], out[1:, :-1]), np.maximum(out[:-1, 1:], out[1:, 1:]))
    return pix


# ---------- 阈值动力学 ----------


def _mbo(labels: np.ndarray, free: np.ndarray, sigma: float, iters: int, fixed: np.ndarray | None = None) -> np.ndarray:
    """多相 MBO：只在 free 像素上换标签，fixed 的标签不参与竞争（不缩也不长）。
    每个标签只在它的外接框（外扩 3σ）里算模糊，省时。"""
    cur = labels.copy()
    height, width = cur.shape
    pad = int(math.ceil(3.0 * sigma)) + 1
    count = int(cur.max()) + 1
    for _ in range(iters):
        # 只有 free 且靠近边界的像素会变：先找出候选区
        edge = np.zeros(cur.shape, bool)
        edge[:, 1:] |= cur[:, 1:] != cur[:, :-1]
        edge[:, :-1] |= cur[:, 1:] != cur[:, :-1]
        edge[1:, :] |= cur[1:, :] != cur[:-1, :]
        edge[:-1, :] |= cur[1:, :] != cur[:-1, :]
        band = cv2.dilate(edge.astype(np.uint8), np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)) > 0
        active = band & free
        if not active.any():
            break
        best = np.full(cur.shape, -1.0, np.float32)
        arg = cur.copy()
        from scipy import ndimage

        boxes = ndimage.find_objects(cur + 1, max_label=count)
        for label, box in enumerate(boxes):
            if box is None or (fixed is not None and fixed[label]):
                continue
            y0 = max(box[0].start - pad, 0)
            y1 = min(box[0].stop + pad, height)
            x0 = max(box[1].start - pad, 0)
            x1 = min(box[1].stop + pad, width)
            sub_active = active[y0:y1, x0:x1]
            if not sub_active.any():
                continue
            ind = (cur[y0:y1, x0:x1] == label).astype(np.float32)
            score = cv2.GaussianBlur(ind, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
            view_best = best[y0:y1, x0:x1]
            view_arg = arg[y0:y1, x0:x1]
            # 平分时保留原标签：原标签加一个极小的偏置
            score = score + 1e-4 * ind
            win = sub_active & (score > view_best)
            view_best[win] = score[win]
            view_arg[win] = label
        new = np.where(active, arg, cur)
        if np.array_equal(new, cur):
            break
        cur = new
    return cur


def _clean(labels: np.ndarray, orig: np.ndarray, min_px: int, piece_px: int = 0, frozen: np.ndarray | None = None,
           comps0: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """演化断出的碎块并入四周最多的标签：
    - 主要由改动过的像素组成的小块（< min_px）；
    - 窄颈被抹掉后断下来的岬角（< piece_px，大多不在冻结区）：只处理块数比原来多的标签，从小到大去掉多出来的块。"""
    from scipy import ndimage

    out = labels.copy()
    merged = 0
    count = int(out.max()) + 1
    changed = out != orig
    boxes = ndimage.find_objects(out + 1, max_label=count)
    for label, box in enumerate(boxes):
        if box is None:
            continue
        y0, y1 = max(box[0].start - 1, 0), min(box[0].stop + 1, out.shape[0])
        x0, x1 = max(box[1].start - 1, 0), min(box[1].stop + 1, out.shape[1])
        sub = out[y0:y1, x0:x1]
        mask = sub == label
        comp, num = ndimage.label(mask)
        if num <= 1:
            continue
        sizes = np.bincount(comp.ravel())[1:]
        keep = int(np.argmax(sizes)) + 1
        sub_changed = changed[y0:y1, x0:x1]
        sub_frozen = frozen[y0:y1, x0:x1] if frozen is not None else None
        extra = num - int(comps0[label]) if comps0 is not None else 0
        for index in sorted(range(1, num + 1), key=lambda item: sizes[item - 1]):
            if index == keep:
                continue
            piece = comp == index
            size = int(sizes[index - 1])
            if size < min_px and sub_changed[piece].mean() >= 0.5:
                pass
            elif extra > 0 and size < piece_px and (sub_frozen is None or sub_frozen[piece].mean() < 0.3):
                extra -= 1
            else:
                continue
            ring = cv2.dilate(piece.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            ring &= ~piece
            nbr = sub[ring]
            nbr = nbr[nbr != label]
            if len(nbr):
                sub[piece] = np.bincount(nbr).argmax()
                merged += 1
    return out, merged


def _detached(labels: np.ndarray, comps0: np.ndarray, count: int) -> np.ndarray:
    """块数比原来多的标签里，除最大块以外的所有块（像素掩码）。"""
    from scipy import ndimage

    out = np.zeros(labels.shape, bool)
    for label, box in enumerate(ndimage.find_objects(labels + 1, max_label=count)):
        if box is None:
            continue
        comp, num = ndimage.label(labels[box] == label)
        if num <= int(comps0[label]):
            continue
        sizes = np.bincount(comp.ravel())
        sizes[0] = 0
        keep = set(np.argsort(sizes)[::-1][: int(comps0[label])].tolist())
        view = out[box]
        for index in range(1, num + 1):
            if index not in keep:
                view |= comp == index
    return out


def _component_counts(labels: np.ndarray, count: int, min_px: int) -> np.ndarray:
    """每个标签不小于 min_px 像素的连通块数（4 连通）。"""
    from scipy import ndimage

    out = np.zeros(count, np.int64)
    for label, box in enumerate(ndimage.find_objects(labels + 1, max_label=count)):
        if box is None:
            continue
        comp, num = ndimage.label(labels[box] == label)
        if num:
            out[label] = int((np.bincount(comp.ravel())[1:] >= min_px).sum())
    return out


# ---------- 入口 ----------


def support_for(labels: np.ndarray, lab: np.ndarray, params: dict):
    """给几何规整用的支持度函数：pm（同一张标签图的平面图）→ 每段弧每个角点的支持度 ∈ [0, 1]。"""
    labels = np.asarray(labels, np.int32)
    lab = np.asarray(lab, np.float32)
    if lab.shape[:2] != labels.shape:
        lab = cv2.resize(lab, (labels.shape[1], labels.shape[0]), interpolation=cv2.INTER_AREA)
    blur, busy, mag = edge_fields(lab)
    region_busy = region_busyness(labels, mag)
    lo, hi = float(params.get("tidy_lo", TIDY_DEFAULTS["tidy_lo"])), float(params.get("tidy_hi", TIDY_DEFAULTS["tidy_hi"]))

    def support(pm: dict) -> list[np.ndarray]:
        return arc_support(arc_evidence(pm, blur, busy, region_busy), lo, hi)

    return support


def ink_mask(measured: list[dict] | None, shape: tuple[int, int], display_size: tuple[int, int], min_solidity: float) -> np.ndarray:
    """阶段二笔画（实度 ≥ min_solidity）落到工作尺寸的像素上，线宽 1。"""
    from stage3.edge_routing import _flatten

    height, width = shape
    out = np.zeros(shape, np.uint8)
    if not measured or min_solidity <= 0:
        return out > 0
    fx = width / max(display_size[0], 1)
    fy = height / max(display_size[1], 1)
    for item in measured:
        if float(item.get("solidity", 0.0)) < min_solidity:
            continue
        pts = _flatten(item.get("commands") or [], 2.0)
        if len(pts) < 2:
            continue
        poly = np.round(pts * np.array([fx, fy]) * 16).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [poly], bool(item.get("closed")), 1, 1, cv2.LINE_8, shift=4)
    return out > 0


def tidy(partition: dict, lab: np.ndarray, params: dict, display_size: tuple[int, int], measured: list[dict] | None = None) -> tuple[dict, dict | None]:
    """返回 (整理后的分区, 统计)。tidy_scale = 0 时原样返回 (partition, None)。
    整理只改标签图；区域的颜色、面积（定 z 序用）等沿用原分区，叠纸次序不因整理而变。"""
    scale = float(params.get("tidy_scale", 0.0))
    iters = int(params.get("tidy_iters", TIDY_DEFAULTS["tidy_iters"]))
    if scale <= 0 or iters <= 0:
        return partition, None
    from stage3.arcs import planar_map

    labels = np.asarray(partition["labels"], np.int32)
    height, width = labels.shape
    disp_w, disp_h = display_size
    work_per_disp = 0.5 * (width / max(disp_w, 1) + height / max(disp_h, 1))
    sigma = scale * max(display_size) / 1024.0 * work_per_disp
    lab = np.asarray(lab, np.float32)
    if lab.shape[:2] != labels.shape:
        lab = cv2.resize(lab, (width, height), interpolation=cv2.INTER_AREA)
    blur, busy, mag = edge_fields(lab)
    pm = planar_map(labels)
    lo, hi = float(params.get("tidy_lo", TIDY_DEFAULTS["tidy_lo"])), float(params.get("tidy_hi", TIDY_DEFAULTS["tidy_hi"]))
    steps: list = []
    support = arc_support(arc_evidence(pm, blur, busy, region_busyness(labels, mag), steps=steps), lo, hi)
    pix = support_map(pm, support, labels.shape)
    # 有支持的边界像素外扩 2 像素冻结：细的有支持结构（线、镜框）两侧的边一起冻住，整条留下
    frozen = cv2.dilate((pix >= 0.5).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    # 墨线：实度够的阶段二笔画两侧 2 像素冻结（线稿认定的结构不动）
    ink = ink_mask(measured, labels.shape, display_size, float(params.get("tidy_ink", 0.0)))
    if ink.any():
        frozen |= cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    # 细区域：阈值动力学会把比 σ 窄的东西整个抹掉。局部厚度（能放进去的最大圆盘半径）小于 tidy_thin × σ 的像素
    # 占一半以上的区域（字母、牙齿、墨线网、吸管、镜框）整块固定：不缩也不长。
    # 离异标签至少 r 的像素（核）膨胀 r 就是开运算：核上半径 r 的圆盘整个落在同一区域里，所以全局膨胀不会越过标签。
    count = int(labels.max()) + 1
    fixed = np.zeros(count, bool)
    thin_r = float(params.get("tidy_thin", TIDY_DEFAULTS["tidy_thin"])) * sigma
    if thin_r > 0:
        from stage3.regularize import interior_distance

        radius = max(1, int(round(thin_r)))
        core = (interior_distance(labels) + 0.5 >= radius).astype(np.uint8)
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        thin_px = cv2.dilate(core, disk) == 0
        share = np.bincount(labels.ravel(), weights=thin_px.ravel().astype(np.float64), minlength=count)
        share /= np.maximum(np.bincount(labels.ravel(), minlength=count), 1)
        fixed = share >= 0.5
        frozen |= fixed[labels]
        # 大区域里的细条（吸管、镜腿、字母间的窄桥）：贴着清楚阶跃（反差 ≥ tidy_step）的细部像素也冻结
        step_min = float(params.get("tidy_step", TIDY_DEFAULTS["tidy_step"]))
        if step_min > 0:
            strong = support_map(pm, [(item >= step_min).astype(np.float32) for item in steps], labels.shape) > 0
            strong = cv2.dilate(strong.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            frozen |= thin_px & strong
    free = ~frozen
    new = _mbo(labels, free, sigma, iters, fixed)
    count = int(labels.max()) + 1
    before = np.bincount(labels.ravel(), minlength=count)
    min_px = max(4, int(round(sigma * sigma)))
    comps0 = _component_counts(labels, count, 1)
    # 断下来的岬角最多这么大（约 2σ 半径的圆）才并掉，再大就整块撤销
    new, merged = _clean(new, labels, min_px, int(round(math.pi * 4.0 * sigma * sigma)), frozen, comps0)
    # 冻结像素周围的自由像素换了标签，会把冻结的那几个像素孤立成小岛：在小岛周围（σ 内）局部撤销，再清一遍
    for _round in range(4):
        islands = _detached(new, comps0, count)
        if not islands.any():
            break
        radius = int(math.ceil(sigma))
        near = cv2.dilate(islands.astype(np.uint8), np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)) > 0
        new[near] = labels[near]
    keep = float(params.get("tidy_keep", TIDY_DEFAULTS["tidy_keep"]))
    restored: set[int] = set()
    for _round in range(4):
        after = np.bincount(new.ravel(), minlength=count)
        comps = _component_counts(new, count, 1)
        # 损失过多，或被掐断成更多块的区域：整块撤销（它得到的、失去的像素都还原）
        bad = [label for label in np.flatnonzero(before > 0).tolist()
               if after[label] < (1.0 - keep) * before[label] or comps[label] > comps0[label]]
        if not bad:
            break
        for label in bad:
            mask = (labels == label) | (new == label)
            new[mask] = labels[mask]
            restored.add(label)
    restored = len(restored)
    after = np.bincount(new.ravel(), minlength=count)
    vanished = int(np.count_nonzero((before > 0) & (after == 0)))
    # 有支持的比例只算内部边界（画布边上的弧恒为有支持）
    inner = [item for item, arc in zip(support, pm["arcs"]) if arc["left"] >= 0 and arc["right"] >= 0]
    total_len = sum(len(item) for item in inner)
    sup_len = sum(float((item >= 0.5).sum()) for item in inner)
    stats = {
        "sigma_work_px": round(sigma, 3),
        "changed_px": int(np.count_nonzero(new != labels)),
        "changed_share": round(float(np.count_nonzero(new != labels)) / labels.size, 5),
        "supported_share": round(sup_len / max(total_len, 1), 4),
        "pieces_merged": merged,
        "restored": restored,
        "vanished": vanished,
    }
    out = dict(partition)
    out["labels"] = new.astype(np.int32)
    out["previews"] = dict(partition["previews"])
    out["previews"]["tidy_support"] = _support_preview(labels, pix)
    if vanished:
        area = np.asarray(partition["area"], np.float64).copy()
        area[(before > 0) & (after == 0)] = 0.0
        out["area"] = area
    return out, stats


def _support_preview(labels: np.ndarray, pix: np.ndarray) -> np.ndarray:
    """调试预览：白底，有支持的边界绿色、无支持的红色。"""
    edge = np.zeros(labels.shape, bool)
    edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    edge[1:, :] |= labels[1:, :] != labels[:-1, :]
    out = np.full((*labels.shape, 3), 255, np.uint8)
    good = edge & (pix >= 0.5)
    out[good] = (20, 160, 60)
    out[edge & ~good] = (220, 30, 30)
    return out
