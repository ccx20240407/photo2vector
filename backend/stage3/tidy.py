"""光滑轮廓（F-2，前身是 D-3′ 的按证据整理）：锯齿状的色块边界抹成光滑的曲线，真拐角、直边和细结构不动。

绘制层的一步，在共享边界弧（planar_map）之前改标签图，不改提取结果：

1. 冻结（不动的像素）：
   - 细而长的部分（局部厚度 < tidy_thin × σ、长度 ≥ tidy_long × σ：茎、镜腿、墨线），以及以它们为主的区域整块；
     锯齿的齿短而粗，不在其内；
   - 长直边及两段直边之间的真拐角（straight_runs：前后各 tidy_run × σ 步都在一条直线附近），并且图上也有
     清楚的边（tidy_crisp，证据见 arc_evidence）——锯齿是一串来回的小转折，拐角是两段长边之间的一次转折；
   - 可选（tidy_evidence）：D-3′ 的证据冻结，有边缘支持的边界和墨线不动。
2. 尺度随连通块大小：每个像素的 σ 不超过附近最小连通块面积开方的 tidy_size 倍，分 σ、σ/2 两档，再小就不动
   （眼、嘴、手指旁边的边界不会被磨掉）。
3. 其余像素做多相阈值动力学（Merriman–Bence–Osher）：每个标签的指示图做高斯模糊，每个像素取得分最高的标签，
   重复几次。它近似多相平均曲率流：比 σ 窄的凸起和凹口被抹掉，边界变光滑，交汇点落在 120° 附近。
   保面积：标签得分加偏置，按面积亏损 / 周长调，圆的、凸的东西不缩。
4. 防护：断下来的小岬角并入四周最多的标签；被孤立的冻结像素周围局部撤销；面积损失过多或块数变了的区域整块撤销。
   区域一个不少、每个区域的块数不变。

另有几项在几何规整里起作用：tidy_fit_thin（规整的细结构保护，传给 regularize 的 geo_thin）；
tidy_boost（无支持处放宽规整，regularize 读 support）；tidy_hidden（被上层盖住的贴边垫入段拉直，可见几何不变）。
护栏量具：drawn_labels / region_overlap（画出的每个区域与提取区域的 IoU）。

全部是传统图像处理，不含任何学习模型。"""

from __future__ import annotations

import math

import cv2
import numpy as np

TIDY_DEFAULTS = {
    # 概括尺度（长边 1024 时的显示像素）：阈值动力学的高斯 σ；0 = 关闭（与关闭前逐位相同）
    "tidy_scale": 0.0,
    # 阈值动力学的迭代次数：锯齿在头一两轮就抹平了，再多只会让大块的边一起漂移（与提取区域的重合度下降）
    "tidy_iters": 2,
    # 证据门槛（ρ，见 arc_evidence）：低于 lo 算无支持，高于 hi 算有支持，中间线性过渡；支持度 ≥ 0.5 的边界冻结
    "tidy_lo": 1.0,
    "tidy_hi": 1.8,
    # 隐藏段拉直：被上层盖住、贴边垫入的轮廓不再照抄可见弧的起伏，在走廊里拉成直线（可见几何不变）；0 = 关闭
    "tidy_hidden": 0,
    # 细部冻结的反差门槛（OKLab ΔE，法向 ±3 像素的阶跃沿弧平均）：0 = 不冻结大区域里的细部
    "tidy_step": 0.15,
    # 墨线冻结：实度不低于此值的阶段二笔画附近不动；0 = 不看墨线
    "tidy_ink": 0.3,
    # 几何规整的细结构保护（regularize 的 geo_thin）：容差不超过两侧局部半宽的这个比例。
    # 标签图已经按细长部分保护过，规整时可以放宽一些
    "tidy_fit_thin": 0.8,
    # 几何规整里按证据放宽：无支持处的概括尺度 = geo_scale × (1 + tidy_boost)，有支持处不变；0 = 关闭
    "tidy_boost": 0.0,
    # 一个区域最多让出的面积比例，超过就把原来的像素还给它
    "tidy_keep": 0.35,
    # 细区域固定：局部厚度（内切圆盘半径）小于 tidy_thin × σ 的像素占一半以上的区域整块不动
    "tidy_thin": 0.8,
    # 细长部分冻结：细部连通块的长度（面积 / 宽）不小于 tidy_long × σ 时不动；0 = 不保护
    "tidy_long": 3.0,
    # 尺度随区域大小：每个像素的 σ 不超过附近最小区域面积开方的这个比例；0 = 处处同一个 σ
    "tidy_size": 0.2,
    # 保面积：按面积亏损调标签得分偏置的增益（每次内迭代补上按直边估的亏损的这个比例）；0 = 普通阈值动力学（会缩）
    "tidy_area": 0.5,
    # 直边保护：前后各 tidy_run × σ 步都在一条直线 tidy_dev 像素以内的边界（及其附近 0.75σ）不动；0 = 不保护
    "tidy_run": 2.0,
    "tidy_dev": 1.0,
    # 直边还要有图上的边缘支持（见 arc_evidence）才保护：1 = 要；0 = 只看几何
    "tidy_crisp": 1,
    # 证据冻结（D-3′）：1 = 有支持的边界、墨线不动；0 = 不看证据
    "tidy_evidence": 0,
    # 画布边上 tidy_rim × σ 宽的一圈不动：模糊在画布边做镜像延拓，斜着出画的边界会被掰成垂直，直线的末端就翘了；0 = 不管
    "tidy_rim": 0.0,
}

TIDY_RANGES = {
    "tidy_scale": (0.0, 40.0),
    "tidy_iters": (0, 20),
    "tidy_lo": (0.0, 20.0),
    "tidy_hi": (0.0, 20.0),
    "tidy_keep": (0.0, 1.0),
    "tidy_boost": (0.0, 10.0),
    "tidy_fit_thin": (0.1, 5.0),
    "tidy_ink": (0.0, 1.0),
    "tidy_step": (0.0, 2.0),
    "tidy_hidden": (0, 1),
    "tidy_thin": (0.0, 10.0),
    "tidy_long": (0.0, 20.0),
    "tidy_size": (0.0, 2.0),
    "tidy_area": (0.0, 5.0),
    "tidy_evidence": (0, 1),
    "tidy_run": (0.0, 20.0),
    "tidy_dev": (0.0, 10.0),
    "tidy_crisp": (0, 1),
    "tidy_rim": (0.0, 10.0),
}

TIDY_INTS = {"tidy_iters", "tidy_hidden", "tidy_evidence", "tidy_crisp"}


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


def _mbo(labels: np.ndarray, free: np.ndarray, sigma: float, iters: int, fixed: np.ndarray | None = None,
         sigma_map: np.ndarray | None = None, area_gain: float = 0.0, reach: float = 3.0, firm: bool = False) -> np.ndarray:
    """多相 MBO：只在 free 像素上换标签，fixed 的标签不参与竞争（不缩也不长）。
    sigma_map 给出每个像素的高斯 σ（按 σ、σ/2 两档取）。area_gain > 0 时保面积：每个标签的得分加一个偏置 λ，
    每轮内迭代几次，按面积亏损 / 周长（需要外推的像素数）换算成得分调 λ——直边上偏置 b 把边界推出
    b·√(2π)σ/2 像素。这样毛边被抹平，圆的、凸的东西不缩。每个标签只在它的外接框（外扩 3σ）里算模糊，省时。
    reach：离现在的边界多少个 σ 以内的像素才可能换标签（3 是模糊核够得着的范围）。
    firm：用高阶核 2·G(σ) − G(√2·σ)，曲率的一阶项正好抵消。普通的高斯核会让所有弯的地方都往里收（长椭圆变圆、手指缩短）；
    高阶核只磨掉比 σ 小的毛刺，本来就顺的大弧线留在原地。"""
    from scipy import ndimage

    cur = labels.copy()
    height, width = cur.shape
    pad = int(math.ceil(3.0 * sigma)) + 1
    near = int(math.ceil(reach * sigma)) + 1
    count = int(cur.max()) + 1
    levels = [sigma, 0.5 * sigma]
    level = np.zeros(cur.shape, np.int8)
    if sigma_map is not None:
        level[sigma_map < levels[0]] = 1
    area0 = np.bincount(labels.ravel(), minlength=count).astype(np.float64)
    bias = np.zeros(count, np.float64)
    gain = 2.0 / (math.sqrt(2.0 * math.pi) * sigma)
    for _ in range(iters):
        # 只有 free 且靠近边界的像素会变：先找出候选区
        edge = _edges4(cur)
        band = cv2.dilate(edge.astype(np.uint8), np.ones((2 * near + 1, 2 * near + 1), np.uint8)) > 0
        active = band & free
        if not active.any():
            break
        flat_idx, flat_lab, flat_sc = [], [], []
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
            sub_level = level[y0:y1, x0:x1]
            score = np.zeros(ind.shape, np.float32)
            for k, sig in enumerate(levels):
                sel = sub_active & (sub_level == k)
                if sel.any():
                    soft = cv2.GaussianBlur(ind, (0, 0), sig, borderType=cv2.BORDER_REFLECT)
                    if firm:
                        soft = 2.0 * soft - cv2.GaussianBlur(ind, (0, 0), math.sqrt(2.0) * sig, borderType=cv2.BORDER_REFLECT)
                    score[sel] = soft[sel]
            # 平分时保留原标签：原标签加一个极小的偏置
            score += 1e-4 * ind
            keep = sub_active & (score > 1e-3)
            ys, xs = np.nonzero(keep)
            flat_idx.append((ys + y0) * width + (xs + x0))
            flat_lab.append(np.full(len(ys), label, np.int64))
            flat_sc.append(score[keep].astype(np.float64))
        if not flat_idx:
            break
        idx = np.concatenate(flat_idx)
        lab = np.concatenate(flat_lab)
        sc = np.concatenate(flat_sc)
        rounds = 4 if area_gain > 0 else 1
        new = cur
        for _inner in range(rounds):
            val = sc + bias[lab]
            order = np.lexsort((-val, idx))
            first = np.ones(len(order), bool)
            first[1:] = idx[order][1:] != idx[order][:-1]
            win = order[first]
            new = cur.copy().ravel()
            new[idx[win]] = lab[win]
            new = new.reshape(cur.shape)
            if area_gain <= 0:
                break
            area = np.bincount(new.ravel(), minlength=count).astype(np.float64)
            perim = np.bincount(new[_edges4(new)].ravel(), minlength=count).astype(np.float64)
            step = (area0 - area) / np.maximum(perim, 1.0)
            bias = np.clip(bias + area_gain * gain * step, -0.3, 0.3)
        if np.array_equal(new, cur):
            break
        cur = new
    return cur


def _edges4(labels: np.ndarray) -> np.ndarray:
    edge = np.zeros(labels.shape, bool)
    edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    edge[:, :-1] |= labels[:, 1:] != labels[:, :-1]
    edge[1:, :] |= labels[1:, :] != labels[:-1, :]
    edge[:-1, :] |= labels[1:, :] != labels[:-1, :]
    return edge


def straight_runs(pm: dict, shape: tuple[int, int], half: int, dev: float) -> np.ndarray:
    """直边像素：弧上一点前后各 half 步的点都在两端连线 dev 像素以内，这一点就在一段直边上。
    返回直边经过的像素（每个角点周围四个像素）。两段直边相交处的真拐角也落在直边上（拐角两侧都是直的）；
    锯齿一会儿往左一会儿往右，窗口里放不下一条直线。"""
    height, width = shape
    marks = np.zeros((height + 1, width + 1), bool)
    for arc in pm["arcs"]:
        if arc["left"] < 0 or arc["right"] < 0:
            continue
        pts = arc["pts"].astype(np.float64)
        closed = bool(arc["closed"])
        count = len(pts)
        if count < 3:
            continue
        if count <= 2 * half + 1 and not closed:
            chord = pts[-1] - pts[0]
            length = math.hypot(chord[0], chord[1])
            if length > 1e-9:
                rel = pts - pts[0]
                if float((np.abs(rel[:, 0] * chord[1] - rel[:, 1] * chord[0]) / length).max()) <= dev and length >= half:
                    marks[pts[:, 1].astype(int), pts[:, 0].astype(int)] = True
            continue
        idx = np.arange(count)
        if closed:
            ring = pts[:-1]
            n = len(ring)
            a = ring[(idx[:n] - half) % n]
            b = ring[(idx[:n] + half) % n]
            body = ring
            get = lambda j: ring[(idx[:n] + j) % n]
        else:
            n = count
            lo = np.clip(idx - half, 0, n - 1)
            hi = np.clip(idx + half, 0, n - 1)
            a, b, body = pts[lo], pts[hi], pts
            get = lambda j: pts[np.clip(idx + j, 0, n - 1)]
        chord = b - a
        length = np.maximum(np.hypot(chord[:, 0], chord[:, 1]), 1e-9)
        worst = np.zeros(n)
        for j in range(-half, half + 1):
            q = get(j) - a
            worst = np.maximum(worst, np.abs(q[:, 0] * chord[:, 1] - q[:, 1] * chord[:, 0]) / length)
        ok = (worst <= dev) & (length >= 1.5 * half)
        if not closed:
            ok &= (idx >= half) & (idx <= n - 1 - half)
        # 一段直边上窗口中心落在直边上的点，连同它的整个窗口都算直边
        good = np.zeros(n, bool)
        for j in range(-half, half + 1):
            sel = np.flatnonzero(ok)
            tgt = (sel + j) % n if closed else np.clip(sel + j, 0, n - 1)
            good[tgt] = True
        sel = body[good].astype(int)
        marks[sel[:, 1], sel[:, 0]] = True
    pix = marks[:-1, :-1] | marks[1:, :-1] | marks[:-1, 1:] | marks[1:, 1:]
    return pix


def _long_thin(labels: np.ndarray, thin: np.ndarray, dist: np.ndarray, min_len: float) -> np.ndarray:
    """细部里又细又长的连通块（长 ≈ 面积 / 宽，宽 = 2 × 块内最大的离边距离）：长度不小于 min_len 的保留为冻结。"""
    from scipy import ndimage

    out = np.zeros(labels.shape, bool)
    if not thin.any():
        return out
    # 不同标签的细部不连在一起：按标签错开编号再求连通块
    count = int(labels.max()) + 1
    comp, num = ndimage.label(thin, structure=np.ones((3, 3), int))
    if num == 0:
        return out
    # 同一个连通块里只有一个标签（细部本身是一个标签的像素，相邻不同标签的细部会被分开：用标签差检查）
    key = comp.astype(np.int64) * count + labels
    key[~thin] = -1
    uniq, inv = np.unique(key[thin], return_inverse=True)
    sizes = np.bincount(inv)
    width = np.zeros(len(uniq))
    np.maximum.at(width, inv, dist[thin].astype(np.float64))
    length = sizes / np.maximum(2.0 * width, 1.0)
    keep = length >= min_len
    out[thin] = keep[inv]
    return out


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
    pm = planar_map(labels)
    count = int(labels.max()) + 1
    frozen = np.zeros(labels.shape, bool)
    pix = None
    support = None
    if int(params.get("tidy_evidence", 0)):
        # D-3′ 的证据冻结：有支持的边界、墨线、贴着清楚阶跃的细部不动
        blur, busy, mag = edge_fields(lab)
        lo, hi = float(params.get("tidy_lo", TIDY_DEFAULTS["tidy_lo"])), float(params.get("tidy_hi", TIDY_DEFAULTS["tidy_hi"]))
        steps: list = []
        support = arc_support(arc_evidence(pm, blur, busy, region_busyness(labels, mag), steps=steps), lo, hi)
        pix = support_map(pm, support, labels.shape)
        frozen |= cv2.dilate((pix >= 0.5).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        ink = ink_mask(measured, labels.shape, display_size, float(params.get("tidy_ink", 0.0)))
        if ink.any():
            frozen |= cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    # 细长部分：阈值动力学会把比 σ 窄的东西整个抹掉。局部厚度（能放进去的最大圆盘半径）小于 tidy_thin × σ、
    # 又够长的部分（茎、镜腿、窄桥、墨线）冻结；这种像素占一半以上的区域（字母、墨线网、吸管、镜框）整块固定：不缩也不长。
    # 锯齿的齿短而粗，不算细长，照样被抹平。
    # 离异标签至少 r 的像素（核）膨胀 r 就是开运算：核上半径 r 的圆盘整个落在同一区域里，所以全局膨胀不会越过标签。
    from stage3.regularize import interior_distance

    dist = interior_distance(labels) + 0.5
    fixed = np.zeros(count, bool)
    thin_r = float(params.get("tidy_thin", TIDY_DEFAULTS["tidy_thin"])) * sigma
    thin_px = np.zeros(labels.shape, bool)
    if thin_r > 0:
        radius = max(1, int(round(thin_r)))
        core = (dist >= radius).astype(np.uint8)
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        thin_px = cv2.dilate(core, disk) == 0
        long_ratio = float(params.get("tidy_long", TIDY_DEFAULTS["tidy_long"]))
        long_px = _long_thin(labels, thin_px, dist, long_ratio * sigma) if long_ratio > 0 else thin_px
        share = np.bincount(labels.ravel(), weights=long_px.ravel().astype(np.float64), minlength=count)
        share /= np.maximum(np.bincount(labels.ravel(), minlength=count), 1)
        fixed = share >= 0.5
        frozen |= fixed[labels] | long_px
        step_min = float(params.get("tidy_step", TIDY_DEFAULTS["tidy_step"]))
        if support is not None and step_min > 0:
            strong = support_map(pm, [(item >= step_min).astype(np.float32) for item in steps], labels.shape) > 0
            strong = cv2.dilate(strong.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            frozen |= thin_px & strong
    # 直边与真拐角：两段长直边和它们的交点不动（棋盘格、车身、字母的直笔画、爆炸形的尖角）
    run_k = float(params.get("tidy_run", TIDY_DEFAULTS["tidy_run"]))
    if run_k > 0:
        half = max(3, int(round(run_k * sigma)))
        straight = straight_runs(pm, labels.shape, half, float(params.get("tidy_dev", TIDY_DEFAULTS["tidy_dev"])))
        if int(params.get("tidy_crisp", TIDY_DEFAULTS["tidy_crisp"])):
            # 只有图上也是一条清楚的边时，直边才算画出来的直边（棋盘格、车身、字）；岩石上碰巧直的一小段不算
            if pix is None:
                blur, busy, mag = edge_fields(lab)
                lo, hi = float(params.get("tidy_lo", TIDY_DEFAULTS["tidy_lo"])), float(params.get("tidy_hi", TIDY_DEFAULTS["tidy_hi"]))
                pix = support_map(pm, arc_support(arc_evidence(pm, blur, busy, region_busyness(labels, mag)), lo, hi), labels.shape)
            straight &= pix >= 0.5
        grow = max(1, int(round(0.75 * sigma)))
        frozen |= cv2.dilate(straight.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))) > 0
    # 尺度随相邻较小区域的大小走：小区域（眼、嘴、手指）旁边的边界只做小尺度的光顺，不会被磨化
    size_k = float(params.get("tidy_size", TIDY_DEFAULTS["tidy_size"]))
    sigma_map = np.full(labels.shape, sigma, np.float32)
    if size_k > 0:
        # 按连通块算大小：同一个标签的几块（棋盘格的格子）各算各的
        from skimage.measure import label as label_components

        parts = label_components(labels, connectivity=1, background=-1)
        area = np.bincount(parts.ravel()).astype(np.float64)
        own = np.minimum(sigma, size_k * np.sqrt(area)).astype(np.float32)[parts]
        win = 2 * int(math.ceil(2.0 * sigma)) + 1
        sigma_map = cv2.erode(own, np.ones((win, win), np.uint8))
    sigma_min = max(1.0, 0.5 * sigma)
    frozen |= sigma_map < sigma_min
    rim = int(math.ceil(float(params.get("tidy_rim", TIDY_DEFAULTS["tidy_rim"])) * sigma))
    if rim > 0:
        frozen[:rim] = frozen[-rim:] = True
        frozen[:, :rim] = frozen[:, -rim:] = True
    free = ~frozen
    new = _mbo(labels, free, sigma, iters, fixed, sigma_map, float(params.get("tidy_area", TIDY_DEFAULTS["tidy_area"])))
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
        # 损失过多，或块数变了的区域（掐断成多块，或几块连成一片）：整块撤销（它得到的、失去的像素都还原）
        bad = [label for label in np.flatnonzero(before > 0).tolist()
               if after[label] < (1.0 - keep) * before[label] or comps[label] != comps0[label]]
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
    inner = [item for item, arc in zip(support or [], pm["arcs"]) if arc["left"] >= 0 and arc["right"] >= 0]
    total_len = sum(len(item) for item in inner)
    sup_len = sum(float((item >= 0.5).sum()) for item in inner)
    stats = {
        "sigma_work_px": round(sigma, 3),
        "changed_px": int(np.count_nonzero(new != labels)),
        "changed_share": round(float(np.count_nonzero(new != labels)) / labels.size, 5),
        "supported_share": round(sup_len / max(total_len, 1), 4) if support is not None else None,
        "frozen_share": round(float(frozen.mean()), 4),
        "pieces_merged": merged,
        "restored": restored,
        "vanished": vanished,
    }
    out = dict(partition)
    out["labels"] = new.astype(np.int32)
    out["previews"] = dict(partition["previews"])
    if pix is not None:
        out["previews"]["tidy_support"] = _support_preview(labels, pix)
    # 调试预览：灰 = 冻结的像素，红 = 被改动的像素，黑 = 原边界
    view = np.full((*labels.shape, 3), 255, np.uint8)
    view[frozen] = (190, 190, 190)
    view[new != labels] = (220, 40, 40)
    view[_edges(labels)] = (0, 0, 0)
    out["previews"]["tidy_frozen"] = view
    if vanished:
        area = np.asarray(partition["area"], np.float64).copy()
        area[(before > 0) & (after == 0)] = 0.0
        out["area"] = area
    return out, stats


def _edges(labels: np.ndarray) -> np.ndarray:
    edge = np.zeros(labels.shape, bool)
    edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    edge[1:, :] |= labels[1:, :] != labels[:-1, :]
    return edge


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


# ---------- 护栏：画出的区域与提取的区域的重合度 ----------


def drawn_labels(shapes: list[dict], shape: tuple[int, int], display_size: tuple[int, int]) -> np.ndarray:
    """把色块按 z 序画到标签网格（工作尺寸）上：每个像素是最上面那个色块所属的区域，-1 = 没有色块。"""
    from stage3.paperstack import _polygons

    height, width = shape
    fx = width / max(display_size[0], 1)
    fy = height / max(display_size[1], 1)
    out = np.full(shape, -1, np.int32)
    for item in sorted(shapes, key=lambda s: s["z"]):
        polys = _polygons(item["commands"], 0.5)
        if not polys:
            continue
        # 像素 (x, y) 的中心在 (x + 0.5, y + 0.5)：坐标减半个像素后按 1/8 像素精度填充（奇偶规则，洞是独立子路径）
        cnts = [np.round((poly * np.array([fx, fy]) - 0.5) * 8).astype(np.int32).reshape(-1, 1, 2) for poly in polys]
        mask = np.zeros(shape, np.uint8)
        cv2.fillPoly(mask, cnts, 1, lineType=cv2.LINE_8, shift=3)
        out[mask > 0] = int(item["region"])
    return out


def region_overlap(drawn: np.ndarray, labels: np.ndarray, fills: list[str] | None = None, tiny: float = 2e-4) -> dict:
    """每个区域画出来的可见部分与提取的区域的 IoU（标签网格上）。返回面积加权均值、非极小区域
    （面积 ≥ tiny × 画布）的最小值、低于 0.8 的非极小区域数、一个像素都看不见的区域数。
    给了 fills（每个区域的填色）时，本区域的像素被同色的别的色块盖住不算丢（画面上看不出区别）。"""
    count = int(max(labels.max(), drawn.max())) + 1
    flat_l = labels.ravel().astype(np.int64)
    flat_d = drawn.ravel().astype(np.int64)
    area_l = np.bincount(flat_l, minlength=count).astype(np.float64)
    ok = flat_d >= 0
    same = ok & (flat_d == flat_l)
    if fills is not None:
        codes = {}
        color = np.array([codes.setdefault(str(fills[i]) if i < len(fills) else f"_{i}", len(codes)) for i in range(count)], np.int64)
        same = ok & (color[np.maximum(flat_d, 0)] == color[flat_l])
    # 画出的面积 = 画成本区域的像素，加上本区域里被同色色块盖住的像素
    area_d = np.bincount(flat_d[ok & ~same], minlength=count).astype(np.float64) + np.bincount(flat_l[same], minlength=count)
    inter = np.bincount(flat_l[same], minlength=count).astype(np.float64)
    union = area_l + area_d - inter
    alive = area_l > 0
    iou = np.where(union > 0, inter / np.maximum(union, 1.0), 1.0)
    big = alive & (area_l >= tiny * labels.size)
    return {
        "iou_mean": round(float((iou[alive] * area_l[alive]).sum() / max(area_l[alive].sum(), 1.0)), 4),
        "iou_min": round(float(iou[big].min()) if big.any() else 1.0, 4),
        "below_080": int(np.count_nonzero(big & (iou < 0.8))),
        "invisible": int(np.count_nonzero(alive & (area_d == 0))),
    }
