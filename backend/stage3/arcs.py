"""共享边界弧：标签图 → 平面图（交汇点 + 弧），每段弧只拟合一次，色块轮廓由弧拼成。

坐标约定：像素 (x, y) 占 [x, x+1] × [y, y+1]，弧走在像素角点（裂缝）网格上；
输出坐标 = 角点坐标 × (显示宽 / 工作宽, 显示高 / 工作高)。
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from stage3.paperstack import _ground_color, layer_plan
from stage3.regularize import REG_DEFAULTS
from vectorize.fit import _fit_closed, _fit_open, _fit_segment

# 方向：0 上(-y) 1 右(+x) 2 下(+y) 3 左(-x)
_OPP = (2, 3, 0, 1)
_LOWBIT = [-1] * 16
for _m in range(1, 16):
    _LOWBIT[_m] = (_m & -_m).bit_length() - 1

ARC_DEFAULTS = {
    # 拟合容差 = shape_fit_tol × 此系数（显示像素）
    "arc_tol_scale": 1.0,
    # 去阶梯：高斯 σ（角点步长）与每个角点允许的最大位移（工作像素，按坐标分量）
    "arc_sigma": 1.5,
    "arc_clamp": 0.5,
    # 真拐角：窗口两侧各 k 步、转角超过此值
    "arc_corner_deg": 70.0,
    "arc_corner_k": 8,
    # 隐藏段（被更高层盖住的轮廓）："simplify" 走廊里化简；"exact" 原样沿弧（只作对照）
    "arc_hidden": "simplify",
    # 隐藏段垫到更高层底下的宽度（显示像素）与化简时离必须/不许盖住处的余量（工作像素）
    "arc_tuck": 2.0,
    "arc_margin": 1,
    # 贴边垫入的隐藏段也在走廊里拉直（D-3′）；关掉则原样照抄可见弧的起伏（旧行为）
    "arc_tuck_simplify": False,
    # 最底层色块铺满整张画布（叠纸的底纸）
    "arc_base_sheet": True,
    # 每个上层区域由一个更低层邻居整块托住（化简不许让出它的像素）；关掉则只保证可见边下面有垫边
    "arc_keep_whole": False,
    # 隐藏段一律只垫一条边，不绕到上层远端（重点区域的局部场景：底下已经有全图托着；绕到远端会与上层的外缘重合，
    # 抗锯齿时下层的颜色从那条缝里渗出来，而接缝两侧同色，渗一点就看得见）
    "arc_tuck_only": False,
}


# ---------- 平面图 ----------


def planar_map(labels: np.ndarray) -> dict:
    """交汇点 = 三个及以上标签（含画外 -1）相交的角点、四向角点和画布四角；弧 = 交汇点之间的极大边界链。"""
    labels = np.asarray(labels, np.int32)
    height, width = labels.shape
    pad = np.full((height + 2, width + 2), -1, np.int32)
    pad[1:-1, 1:-1] = labels
    tl = pad[: height + 1, : width + 1]
    tr = pad[: height + 1, 1:]
    bl = pad[1:, : width + 1]
    br = pad[1:, 1:]
    mask = (
        (tl != tr).astype(np.uint8)
        | ((tr != br).astype(np.uint8) << 1)
        | ((bl != br).astype(np.uint8) << 2)
        | ((tl != bl).astype(np.uint8) << 3)
    )
    deg = (mask & 1) + ((mask >> 1) & 1) + ((mask >> 2) & 1) + ((mask >> 3) & 1)
    junction = deg >= 3
    junction[0, 0] = junction[0, -1] = junction[-1, 0] = junction[-1, -1] = True
    stride = width + 1
    flat_mask = mask.ravel().tolist()
    flat_junction = junction.ravel()
    junction_ids = np.full(flat_junction.shape, -1, np.int64)
    jflat = np.flatnonzero(flat_junction)
    junction_ids[jflat] = np.arange(len(jflat))
    is_j = flat_junction.tolist()
    seen = bytearray(len(flat_mask))
    offs = (-stride, 1, stride, -1)
    padflat = pad.ravel()
    pstride = width + 2
    chains: list[tuple[list[int], int, int, int]] = []

    def walk(v0: int, d0: int) -> tuple[list[int], int]:
        chain = [v0]
        v, d = v0, d0
        while True:
            seen[v] |= 1 << d
            u = v + offs[d]
            back = _OPP[d]
            seen[u] |= 1 << back
            chain.append(u)
            if is_j[u] or u == v0:
                return chain, d0
            d = _LOWBIT[flat_mask[u] & ~(1 << back)]
            v = u

    for v0 in jflat.tolist():
        m = flat_mask[v0]
        for d in range(4):
            if m & (1 << d) and not seen[v0] & (1 << d):
                chain, _ = walk(v0, d)
                chains.append((chain, d, int(junction_ids[v0]), int(junction_ids[chain[-1]])))
    # 不碰任何交汇点的闭合环（区域整个落在另一个区域里）
    rest = np.flatnonzero((mask.ravel() & ~np.frombuffer(bytes(seen), np.uint8)) != 0)
    for v0 in rest.tolist():
        m = flat_mask[v0] & ~seen[v0]
        if not m:
            continue
        d = _LOWBIT[m]
        chain, _ = walk(v0, d)
        chains.append((chain, d, -1, -1))
    arcs = []
    for chain, d0, j0, j1 in chains:
        v0 = chain[0]
        y0, x0 = divmod(v0, stride)
        left, right = _sides(padflat, pstride, x0, y0, d0)
        idx = np.asarray(chain, np.int64)
        pts = np.stack((idx % stride, idx // stride), axis=1).astype(np.float32)
        arcs.append(
            {
                "id": len(arcs),
                "left": int(left),
                "right": int(right),
                "start": j0,
                "end": j1,
                "closed": j0 < 0,
                "pts": pts,
                "d0": int(d0),
                "d1": int(_dir_of(pts[-2], pts[-1])),
            }
        )
    jy, jx = np.divmod(jflat, stride)
    return {
        "junctions": np.stack((jx, jy), axis=1).astype(np.float32),
        "arcs": arcs,
        "size": (width, height),
    }


def _sides(padflat, pstride: int, x: int, y: int, d: int) -> tuple[int, int]:
    # 角点 (x, y) 周围四像素在 pad 中：TL=(y, x) TR=(y, x+1) BL=(y+1, x) BR=(y+1, x+1)
    tl = padflat[y * pstride + x]
    tr = padflat[y * pstride + x + 1]
    bl = padflat[(y + 1) * pstride + x]
    br = padflat[(y + 1) * pstride + x + 1]
    if d == 0:
        return tl, tr
    if d == 1:
        return tr, br
    if d == 2:
        return br, bl
    return bl, tl


def _dir_of(a, b) -> int:
    dx, dy = float(b[0] - a[0]), float(b[1] - a[1])
    if dx > 0:
        return 1
    if dx < 0:
        return 3
    return 2 if dy > 0 else 0


# ---------- 去阶梯与拟合 ----------


def fit_arc(arc: dict, tol: float, scale: tuple[float, float], opts: dict) -> dict:
    """返回 {start, segs, corners}；segs 为 L/C 命令（不含 M），端点即交汇点、原样钉住。"""
    raw = arc["pts"]
    closed = bool(arc["closed"])
    if closed:
        raw = raw[:-1]
    sx, sy = scale
    flags = _corners(raw, closed, int(opts["arc_corner_k"]), float(opts["arc_corner_deg"]))
    smooth = _destair(raw, flags, closed, float(opts["arc_sigma"]), float(opts["arc_clamp"]))
    pts = smooth * np.array([sx, sy], np.float32)
    if closed:
        segs, start = _fit_loop(pts, flags, tol)
    else:
        segs = _fit_chain(pts, flags, tol)
        start = pts[0]
    return {"start": [float(start[0]), float(start[1])], "segs": segs, "corners": int(flags.sum())}


def _corners(pts: np.ndarray, closed: bool, k: int, angle: float) -> np.ndarray:
    count = len(pts)
    flags = np.zeros(count, bool)
    if count < 2 * k + 1:
        return flags
    idx = np.arange(count)
    if closed:
        before = pts[(idx - k) % count]
        after = pts[(idx + k) % count]
        valid = np.ones(count, bool)
    else:
        before = pts[np.clip(idx - k, 0, count - 1)]
        after = pts[np.clip(idx + k, 0, count - 1)]
        valid = (idx >= k) & (idx < count - k)
    va = pts - before
    vb = after - pts
    na = np.maximum(np.hypot(va[:, 0], va[:, 1]), 1e-6)
    nb = np.maximum(np.hypot(vb[:, 0], vb[:, 1]), 1e-6)
    cos = np.clip((va * vb).sum(axis=1) / (na * nb), -1.0, 1.0)
    turn = np.degrees(np.arccos(cos))
    turn[~valid] = 0.0
    cand = np.flatnonzero(turn > angle)
    for index in sorted(cand.tolist(), key=lambda item: -turn[item]):
        lo, hi = index - k, index + k + 1
        if closed:
            window = [(item % count) for item in range(lo, hi)]
        else:
            window = list(range(max(lo, 0), min(hi, count)))
        if not flags[window].any():
            flags[index] = True
    return flags


def _destair(pts: np.ndarray, flags: np.ndarray, closed: bool, sigma: float, clamp: float) -> np.ndarray:
    """在每个角点 ±clamp 的方框里做高斯光顺：去掉像素阶梯，但离原裂缝链不超过半个像素。"""
    count = len(pts)
    if count < 3 or sigma <= 0:
        return pts.astype(np.float32).copy()
    pins = np.flatnonzero(flags).tolist()
    if not closed:
        pins = sorted(set([0, count - 1, *pins]))
    out = pts.astype(np.float32).copy()
    if closed and not pins:
        cur = out.copy()
        for _ in range(3):
            cur = gaussian_filter1d(cur, sigma, axis=0, mode="wrap")
            cur = np.clip(cur, pts - clamp, pts + clamp)
        return cur.astype(np.float32)
    if closed:
        # 从第一个钉点起展开成开链
        shift = pins[0]
        order = np.roll(np.arange(count), -shift)
        ring = np.vstack((pts[order], pts[order[:1]]))
        local = [p - shift for p in pins] + [count]
        sm = _destair_open(ring, local, sigma, clamp)[:-1]
        out[order] = sm
        return out
    return _destair_open(out, pins, sigma, clamp)


def _destair_open(pts: np.ndarray, pins: list[int], sigma: float, clamp: float) -> np.ndarray:
    out = pts.astype(np.float32).copy()
    pad = int(math.ceil(3 * sigma)) + 1
    for a, b in zip(pins[:-1], pins[1:]):
        if b - a < 2:
            continue
        piece = pts[a : b + 1].astype(np.float32)
        cur = piece.copy()
        for _ in range(3):
            # 关于两端点作奇反射延拓：直线保持直线，端点不动
            head = 2 * cur[0] - cur[1 : pad + 1][::-1]
            tail = 2 * cur[-1] - cur[-pad - 1 : -1][::-1]
            ext = np.vstack((head, cur, tail))
            sm = gaussian_filter1d(ext, sigma, axis=0, mode="nearest")[len(head) : len(head) + len(cur)]
            cur = np.clip(sm, piece - clamp, piece + clamp)
            cur[0], cur[-1] = piece[0], piece[-1]
        out[a : b + 1] = cur
    return out


def _fit_params(tol: float) -> dict:
    return {"fit_tol": tol, "line_snap_scale": 1.0, "ortho_min": 1.0e9, "cusp_angle_deg": 50.0, "r_med": 1.2}


def _fit_chain(pts: np.ndarray, flags: np.ndarray, tol: float) -> list[dict]:
    p1 = pts[-1]
    length = float(np.hypot(*(np.diff(pts, axis=0).T)).sum()) if len(pts) > 1 else 0.0
    if len(pts) <= 3 or length < 3.0 or _chord_dev(pts) <= 0.6:
        return [{"op": "L", "p": _xy(p1)}]
    params = _fit_params(tol)
    cuts = sorted({0, len(pts) - 1, *np.flatnonzero(flags).tolist()})
    segs: list[dict] = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        piece = pts[a : b + 1].astype(np.float32)
        if len(piece) <= 3 or _chord_dev(piece) <= 0.6:
            segs.append({"op": "L", "p": _xy(piece[-1])})
            continue
        # 拐角之间先试一整段（直线或一条三次曲线），放不下再交给逐段拟合
        single = _fit_segment(piece, params)
        if single["dev"] <= tol:
            if single["kind"] == "C":
                segs.append({"op": "C", "p": _xy(piece[-1]), "h1": _xy(single["h1"]), "h2": _xy(single["h2"])})
            else:
                segs.append({"op": "L", "p": _xy(piece[-1])})
            continue
        # 去阶梯后的点已很平，隔点取样交给逐段拟合（端点保留），省约两成时间，段数不变
        thin = piece if len(piece) <= 12 else np.vstack((piece[:-1:2], piece[-1:]))
        commands, _anchors = _fit_open(thin, np.zeros(len(thin), bool), params)
        part = [dict(item) for item in commands[1:] if item["op"] in ("L", "C")]
        if not part:
            part = [{"op": "L", "p": _xy(piece[-1])}]
        part[-1]["p"] = _xy(piece[-1])
        segs.extend(part)
    if not segs:
        return [{"op": "L", "p": _xy(p1)}]
    segs[-1]["p"] = _xy(p1)
    return segs


def _fit_loop(pts: np.ndarray, flags: np.ndarray, tol: float):
    if len(pts) < 4:
        return [{"op": "L", "p": _xy(p)} for p in pts[1:]] + [{"op": "L", "p": _xy(pts[0])}], pts[0]
    corners = np.flatnonzero(flags)
    if len(corners):
        # 有拐角的环从拐角处剪开，当作首尾相接的开链拟合
        order = np.roll(np.arange(len(pts)), -int(corners[0]))
        ring = np.vstack((pts[order], pts[order[:1]]))
        ring_flags = np.concatenate((flags[order], flags[order[:1]]))
        return _fit_chain(ring, ring_flags, tol), ring[0]
    commands, _anchors = _fit_closed(pts.astype(np.float32), flags.copy(), _fit_params(tol))
    if not commands:
        return [{"op": "L", "p": _xy(p)} for p in pts[1:]] + [{"op": "L", "p": _xy(pts[0])}], pts[0]
    start = np.asarray(commands[0]["p"], np.float32)
    segs = [dict(item) for item in commands[1:] if item["op"] in ("L", "C")]
    segs[-1]["p"] = _xy(start)
    return segs, start


def _chord_dev(pts: np.ndarray) -> float:
    chord = pts[-1] - pts[0]
    length = float(np.hypot(chord[0], chord[1]))
    rel = pts - pts[0]
    if length < 1e-6:
        return float(np.hypot(rel[:, 0], rel[:, 1]).max())
    return float(np.abs(rel[:, 0] * chord[1] - rel[:, 1] * chord[0]).max() / length)


def _unit(vec) -> np.ndarray:
    vec = np.asarray(vec, np.float64)
    norm = float(np.hypot(vec[0], vec[1]))
    return vec / norm if norm > 1e-9 else np.array([1.0, 0.0])


def _xy(point) -> list[float]:
    return [float(point[0]), float(point[1])]


# ---------- 由弧拼轮廓 ----------


def _reverse(start: list[float], segs: list[dict]) -> tuple[list[float], list[dict]]:
    points = [start] + [seg["p"] for seg in segs]
    out = []
    for index in range(len(segs) - 1, -1, -1):
        seg = segs[index]
        end = points[index]
        if seg["op"] == "C":
            out.append({"op": "C", "p": end, "h1": seg["h2"], "h2": seg["h1"]})
        else:
            out.append({"op": "L", "p": end})
    return points[-1], out


def outline_cycles(pm: dict, inside: np.ndarray) -> list[list[tuple[int, bool]]]:
    """区域集合（inside[label] 为真）的边界：一组有向弧环，集合总在左侧。返回 [(arc_id, reversed)] 列表。"""
    out_edges: dict[int, list[tuple[int, bool]]] = {}
    loops = []

    def member(label: int) -> bool:
        return 0 <= label < len(inside) and bool(inside[label])

    for arc in pm["arcs"]:
        left, right = member(arc["left"]), member(arc["right"])
        if left == right:
            continue
        rev = right
        if arc["closed"]:
            loops.append([(arc["id"], rev)])
            continue
        head = arc["end"] if rev else arc["start"]
        out_edges.setdefault(head, []).append((arc["id"], rev))
    cycles = []
    arcs = pm["arcs"]
    used: set[int] = set()
    for head in list(out_edges):
        for item in list(out_edges[head]):
            if item[0] in used:
                continue
            cycle = []
            cur = item
            guard = 0
            while cur is not None and cur[0] not in used and guard < 100000:
                guard += 1
                used.add(cur[0])
                cycle.append(cur)
                arc = arcs[cur[0]]
                tail = arc["start"] if cur[1] else arc["end"]
                in_dir = _OPP[arc["d0"]] if cur[1] else arc["d1"]
                options = [opt for opt in out_edges.get(tail, []) if opt[0] not in used]
                cur = _pick_turn(options, in_dir, arcs) if options else None
            cycles.append(cycle)
    return cycles + loops


def _pick_turn(options, in_dir: int, arcs) -> tuple[int, bool]:
    if len(options) == 1:
        return options[0]
    # 夹点（对角相接）：优先右转，集合在左侧时把对角两块分开成两个环
    rank = {}
    for opt in options:
        arc = arcs[opt[0]]
        out_dir = _OPP[arc["d1"]] if opt[1] else arc["d0"]
        rank[opt] = (out_dir - in_dir) % 4  # 1 右转 0 直行 3 左转
    order = {1: 0, 0: 1, 3: 2, 2: 3}
    return min(options, key=lambda opt: order[rank[opt]])


def cycle_area(pm: dict, cycle) -> float:
    """裂缝坐标下的有向面积（y 向下）；外轮廓为负、洞为正。"""
    total = 0.0
    for arc_id, rev in cycle:
        pts = pm["arcs"][arc_id]["pts"]
        if rev:
            pts = pts[::-1]
        x, y = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
        total += float((x[:-1] * y[1:] - x[1:] * y[:-1]).sum())
    return 0.5 * total


def cycle_commands(cycle, fitted: list[dict]) -> list[dict]:
    commands: list[dict] = []
    for index, (arc_id, rev) in enumerate(cycle):
        fit = fitted[arc_id]
        start, segs = (fit["start"], fit["segs"]) if not rev else _reverse(fit["start"], fit["segs"])
        if index == 0:
            commands.append({"op": "M", "p": list(start)})
        commands.extend(segs)
    commands.append({"op": "Z"})
    return commands


# ---------- 色块 ----------

# 叠完核对（见 _mend）：离分界这么远（长边 1024 时的像素）还露着别人的颜色，或者除开边上 _MEND_RIM 像素之后有 _MEND_SHARE 都是别人的，就是盖错了；
# 不到 _MEND_LEAST 像素的不管
_MEND_DEEP, _MEND_RIM, _MEND_SHARE, _MEND_LEAST = 14.0, 2.0, 0.6, 12


def build_shapes(partition: dict, shape_fit_tol: float, display_size: tuple[int, int], options: dict | None = None):
    opts = {**ARC_DEFAULTS, **REG_DEFAULTS, **(options or {})}
    labels = partition["labels"]
    height, width = labels.shape
    disp_w, disp_h = display_size
    scale = (disp_w / width, disp_h / height)
    comps, ordered, descendants, _boxes = layer_plan(partition)
    pm = planar_map(labels)
    tol = float(shape_fit_tol) * float(opts["arc_tol_scale"])
    jxy = None
    reg_info = None
    if float(opts["geo_scale"]) > 0:
        from stage3.regularize import regularize

        if opts.get("arc_support") is not None:
            # 按证据放宽：每段弧每个角点的支持度（有真实边缘为 1）
            opts["support"] = opts["arc_support"](pm)

        fit_all = regularize
        if int(opts.get("geo_fit", 0)) > 0:
            from stage3.contour import outline as fit_all  # 新的轮廓规整（S-1）

            opts["seam"] = partition.get("seam")  # 重点区域：离接缝越近，偏离越要小（见 stage3/focus.py）
            opts["lumpy"] = partition.get("lumpy")  # 衣服、身体：不画成正圆（见 stage3/sketch.py）
        fitted, jxy, reg_info = fit_all(pm, labels, scale, display_size, opts, lambda arc: fit_arc(arc, tol, scale, opts))
    else:
        fitted = [fit_arc(arc, tol, scale, opts) for arc in pm["arcs"]]
    count = int(labels.max()) + 1
    z = np.zeros(count, np.int32)
    for comp in comps:
        z[comp["id"]] = comp["z"]
    nbrs: dict[int, set[int]] = {}
    for arc in pm["arcs"]:
        a, b = arc["left"], arc["right"]
        if a >= 0 and b >= 0:
            nbrs.setdefault(a, set()).add(b)
            nbrs.setdefault(b, set()).add(a)
    keepers = {} if opts["arc_tuck_only"] else _supporters(pm, comps, z)
    dense_cache: dict = {}
    shapes = []
    anchor_total = 0
    # 重点区域的局部分区：接缝外侧的区域只参与共享弧，不输出（见 stage3/focus.py）
    below = partition.get("below")
    for comp in ordered:
        rid = comp["id"]
        if below is not None and below[rid]:
            continue
        if comp is ordered[0] and opts["arc_base_sheet"]:
            # 最底下一张纸铺满画布：没有更低层邻居可托的区域（局部最低层），挪开后露出的也是它而不是底色
            commands = [
                {"op": "M", "p": [0.0, 0.0]},
                {"op": "L", "p": [float(disp_w), 0.0]},
                {"op": "L", "p": [float(disp_w), float(disp_h)]},
                {"op": "L", "p": [0.0, float(disp_h)]},
                {"op": "L", "p": [0.0, 0.0]},
                {"op": "Z"},
            ]
            anchors = _anchors(commands)
            shapes.append({"id": 0, "region": rid, "group": comp["group"], "fill": comp["fill"], "z": comp["z"], "commands": commands, "anchors": anchors})
            anchor_total += len(anchors)
            continue
        # 填充集合 = 本区域 + 子孙 + 更高层的直接邻居：每条可见边下面都垫着下层色块，不露底色
        core = {rid, *descendants[rid]}
        members = core | {other for other in nbrs.get(rid, ()) if z[other] > comp["z"]}
        inside = np.zeros(count, bool)
        inside[list(members)] = True
        cycles = outline_cycles(pm, inside)
        outers, holes = [], []
        for cycle in cycles:
            area = cycle_area(pm, cycle)
            if abs(area) < 1e-9:
                continue
            (outers if area < 0 else holes).append((cycle, area))
        keep_holes = [cycle for cycle, _area in holes if _hole_needed(pm, cycle, inside, z, comp["z"], nbrs)]
        if not outers:
            continue
        own = np.zeros(count, bool)
        own[list(core)] = True
        chosen = [cycle for cycle, _area in sorted(outers, key=lambda item: item[1])]
        hidden = None
        if opts["arc_hidden"] == "simplify":
            hidden = _Hidden(labels, z, comp["z"], own, inside, chosen + keep_holes, pm, scale, opts, set(keepers.get(rid, ())))
            hidden.dense_cache = dense_cache
        commands: list[dict] = []
        for cycle in chosen:
            commands.extend(cycle_commands(cycle, fitted) if hidden is None else hidden.commands(cycle, fitted))
        # 整个开在上层里面的洞：轮廓改成只垫一条边之后，那片上层已经不在轮廓里了，洞落到轮廓外面，
        # 按奇偶规则反而会填上本区域的颜色（潮玩格子衫上多出来的圆），这样的洞不要
        outline = commands if hidden is None else _loops(commands)
        for cycle in keep_holes:
            if hidden is None:
                commands.extend(cycle_commands(cycle, fitted))
            elif _borders_own(pm, cycle, own) or _encloses(outline, _dense_of(dense_cache, cycle[0][0], cycle[0][1], fitted[cycle[0][0]])[0][0]):
                commands.extend(hidden.commands(cycle, fitted))
        anchors = _anchors(commands)
        shapes.append(
            {
                "id": len(shapes),
                "region": rid,
                "group": comp["group"],
                "fill": comp["fill"],
                "z": comp["z"],
                "commands": _round(commands),
                "anchors": anchors,
            }
        )
        anchor_total += len(anchors)
    if opts["arc_hidden"] == "simplify" and below is None and partition.get("thing") is not None:
        # 照草稿画时叠放的次序是草稿说的，远处的东西常常整个露在近处的东西中间，下面这种绕错才会碰上
        anchor_total += _mend(shapes, pm, labels, fitted, scale)
    ground = _ground_color(comps)
    stats = {
        "shape_count": {
            "bg": sum(1 for shape in shapes if shape["group"] == "bg"),
            "fg": sum(1 for shape in shapes if shape["group"] != "bg"),
        },
        "shape_anchors": anchor_total,
    }
    arc_data = _export_arcs(pm, fitted, scale, z, dense_cache, jxy)
    if reg_info is not None:
        arc_data["primitives"] = reg_info
    return shapes, ground, stats, arc_data


def _mend(shapes: list[dict], pm: dict, labels: np.ndarray, fitted: list[dict], scale: tuple[float, float]) -> int:
    """叠完核对一遍：每个区域的里面露出来的应当是它自己。隐藏段绕来绕去，偶尔会绕错：唯一露出来的边在洞里的
    （脖子对着领口里的黑衣服，四周都压着外套），按奇偶规则会把洞里的东西盖住，自己反而空着。
    盖错的那一块改按自己的轮廓画，不再垫到上层底下。没有盖错就什么也不动。返回锚点数的变化。"""
    from stage3.paperstack import _polygons

    edge = np.zeros(labels.shape, np.uint8)
    edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    edge[1:] |= labels[1:] != labels[:-1]
    far = cv2.distanceTransform(1 - edge, cv2.DIST_L2, 5)
    # 轮廓抹圆本来就会差几个像素：要么错在很里面，要么一大半都错了，才算
    deep, solid = far > _MEND_DEEP * max(labels.shape) / 1024.0, far > _MEND_RIM
    whole = np.bincount(labels[solid], minlength=int(labels.max()) + 1)
    order = sorted(shapes, key=lambda shape: shape["z"])
    rank = {shape["region"]: k for k, shape in enumerate(order)}
    drawn: dict[int, list[np.ndarray]] = {}
    changed, done = 0, set()
    for _again in range(3):
        top = np.full(labels.shape, -1, np.int32)
        for shape in order:
            if shape["region"] not in drawn:
                drawn[shape["region"]] = [np.round((np.asarray(poly, np.float64) / scale - 0.5) * 16).astype(np.int32).reshape(-1, 1, 2)
                                          for poly in _polygons(shape["commands"], 1.0) if len(poly) >= 3]
            if drawn[shape["region"]]:
                cv2.fillPoly(top, drawn[shape["region"]], int(shape["region"]), cv2.LINE_8, 4)
        wrong = solid & (top != labels)
        if np.count_nonzero(wrong) < _MEND_LEAST:
            break
        pairs, at, count = np.unique(np.stack([top[wrong], labels[wrong]]), axis=1, return_inverse=True, return_counts=True)
        inner = np.bincount(at.ravel(), deep[wrong], len(count))
        blame = set()
        for (seen, own), n, core in zip(pairs.T.tolist(), count.tolist(), inner.tolist()):
            if own in rank and (core >= _MEND_LEAST or n >= max(_MEND_LEAST, _MEND_SHARE * whole[own])):
                # 在上面的盖住了别人；在下面的露了出来，是该在这里的那一块空着
                blame.add(seen if seen in rank and rank[seen] > rank[own] else own)
        blame -= done
        if not blame:
            break
        for region in blame:
            shape = order[rank[region]]
            inside = np.zeros(int(labels.max()) + 1, bool)
            inside[region] = True
            commands = [command for cycle in sorted(outline_cycles(pm, inside), key=lambda cycle: cycle_area(pm, cycle))
                        for command in cycle_commands(cycle, fitted)]
            anchors = _anchors(commands)
            changed += len(anchors) - len(shape["anchors"])
            shape.update(commands=_round(commands), anchors=anchors)
            drawn.pop(region, None)
        done |= blame
    return changed


def _borders_own(pm: dict, cycle, own: np.ndarray) -> bool:
    """这圈轮廓里有没有一段是本区域（含子孙）自己的边。"""
    return any(own[pm["arcs"][arc_id]["right" if rev else "left"]] for arc_id, rev in cycle)


def _loops(commands: list[dict]) -> list[np.ndarray]:
    from stage3.paperstack import _polygons

    return [np.asarray(poly, np.float32).reshape(-1, 1, 2) for poly in _polygons(commands, 1.0) if len(poly) >= 3]


def _encloses(loops: list[np.ndarray], point) -> bool:
    """点是否在这几圈轮廓里面（奇偶规则）。"""
    at = (float(point[0]), float(point[1]))
    return sum(cv2.pointPolygonTest(loop, at, False) >= 0 for loop in loops) % 2 == 1


def _supporters(pm: dict, comps: list[dict], z: np.ndarray) -> dict[int, list[int]]:
    """没有祖先托底的区域指定一个托底者：共享边界最长的更低层邻居。托底者的隐藏段总是绕到它的远端；
    arc_keep_whole 打开时还不许化简让出它的像素（挪开它，下面整块仍是纸）。"""
    has_parent = {comp["id"] for comp in comps if comp["parent"] >= 0 and comp["parent"] != comp["id"]}
    shared: dict[tuple[int, int], int] = {}
    for arc in pm["arcs"]:
        a, b = arc["left"], arc["right"]
        if a < 0 or b < 0:
            continue
        key = (min(a, b), max(a, b))
        shared[key] = shared.get(key, 0) + len(arc["pts"]) - 1
    best: dict[int, tuple[int, int]] = {}
    for (a, b), length in shared.items():
        for upper, lower in ((a, b), (b, a)):
            if z[lower] >= z[upper] or upper in has_parent:
                continue
            if upper not in best or length > best[upper][0]:
                best[upper] = (length, lower)
    out: dict[int, list[int]] = {}
    for upper, (_length, lower) in best.items():
        out.setdefault(lower, []).append(upper)
    return out


class _Hidden:
    """色块轮廓分两种段：对着更低层的是本色块的可见边，原样用共享弧；其余被更高层盖住（隐藏段），
    不必沿弧走。隐藏段取两种走法里锚点少的：绕到上层远端、在走廊里拉成尽量少的直线（尽量托住上层），
    或贴着本区域的可见弧向外平移 tuck 像素（只垫一条边）。"""

    def __init__(self, labels, z, z_self: int, own, inside, cycles, pm, scale, opts, keep_whole: set[int]):
        margin = int(opts["arc_margin"])
        self.pm = pm
        self.z = z
        self.z_self = z_self
        self.own = own
        self.sx, self.sy = scale
        self.margin = margin
        height, width = labels.shape
        xs, ys = [], []
        for cycle in cycles:
            for arc_id, _rev in cycle:
                pts = pm["arcs"][arc_id]["pts"]
                xs.extend((float(pts[:, 0].min()), float(pts[:, 0].max())))
                ys.extend((float(pts[:, 1].min()), float(pts[:, 1].max())))
        pad = margin + 2
        self.x0 = max(int(min(xs)) - pad, 0)
        self.y0 = max(int(min(ys)) - pad, 0)
        x1 = min(int(max(xs)) + pad, width)
        y1 = min(int(max(ys)) + pad, height)
        crop = labels[self.y0 : y1, self.x0 : x1]
        # 化简只改动走廊里的像素：被删掉的（原在集合内）不许靠近本区域，被加上的（原在集合外）不许靠近更低层
        kernel = np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)
        near_own = cv2.dilate(own[crop].astype(np.uint8), kernel) > 0
        near_low = cv2.dilate((z[crop] < z_self).astype(np.uint8), kernel) > 0
        member = inside[crop]
        self.bad = (member & near_own) | (~member & near_low)
        if keep_whole and opts["arc_keep_whole"]:
            # 指定由本色块整块托住的上层区域：化简时一个像素也不许让出来
            keep = np.zeros(len(own), bool)
            keep[list(keep_whole)] = True
            self.bad |= keep[crop]
        self.core_px = own[crop]
        # 到最近更低层像素的距离（工作像素）：限制贴边垫入的宽度
        self._upper_or_self = z[crop] >= z_self
        # 集合内到集合外的距离：托住的上层区域对着更低层的那几段向内缩时用
        self._member = member
        self._dist: dict[str, np.ndarray] = {}
        self.tuck = float(opts["arc_tuck"])
        self.tuck_simplify = bool(opts.get("arc_tuck_simplify", False))
        self.tuck_only = bool(opts.get("arc_tuck_only", False))
        self._grown = False
        self.keep_whole = keep_whole
        self.dense_cache: dict = {}
        self._dense: list = []
        self._segs: list = []
        self.own_runs: dict | None = None

    def _own_runs(self, fitted) -> dict:
        """本区域（含子孙）自己的轮廓里，对着更高层的那几串弧：键为（起点交汇点, 终点交汇点）。"""
        runs: dict[tuple[int, int], list[tuple[int, bool]]] = {}
        for cycle in outline_cycles(self.pm, self.own):
            flags = [self._free(arc_id, rev) for arc_id, rev in cycle]
            if all(flags) or not any(flags):
                continue
            rot = flags.index(False) + 1
            cycle = cycle[rot:] + cycle[:rot]
            flags = flags[rot:] + flags[:rot]
            index = 0
            while index < len(cycle):
                if not flags[index]:
                    index += 1
                    continue
                end = index
                while end < len(cycle) and flags[end]:
                    end += 1
                run = cycle[index:end]
                runs[(self._head(*run[0]), self._tail(*run[-1]))] = run
                index = end
        return runs

    def _head(self, arc_id: int, rev: bool) -> int:
        arc = self.pm["arcs"][arc_id]
        return arc["end"] if rev else arc["start"]

    def _tail(self, arc_id: int, rev: bool) -> int:
        arc = self.pm["arcs"][arc_id]
        return arc["start"] if rev else arc["end"]

    def _own_grown(self, fitted) -> list[dict]:
        """四周全是更高层的区域（没有一段可见边）：画自己的轮廓、向外垫一圈，不铺到上层的远端。只画一次。"""
        if self._grown:
            return []
        self._grown = True
        out: list[dict] = []
        for cycle in outline_cycles(self.pm, self.own):
            if cycle_area(self.pm, cycle) >= 0:
                continue  # 洞里都是更高层，填实
            moved = self._tucked(cycle, fitted)
            if moved is None:
                out.extend(cycle_commands(cycle, fitted))
                continue
            arc_id, rev = cycle[0]
            fit = fitted[arc_id]
            start = fit["segs"][-1]["p"] if rev else fit["start"]
            out += [{"op": "M", "p": list(start)}, *moved, {"op": "Z"}]
        return out

    def _tucked(self, run, fitted) -> list[dict] | None:
        """贴着本区域的可见弧向外平移 tuck 像素，两端钉在交汇点上：被上层盖住，又不用绕到上层的远端。"""
        nodes, segs = [], []
        for arc_id, rev in run:
            fit = fitted[arc_id]
            start, part = (fit["start"], fit["segs"]) if not rev else _reverse(fit["start"], fit["segs"])
            if not nodes:
                nodes.append(np.asarray(start, np.float64))
            for seg in part:
                segs.append(seg)
                nodes.append(np.asarray(seg["p"], np.float64))
        return self._offset(nodes, segs, 1.0, self._distance("out"))

    def _offset(self, nodes, segs, sign: float, dist) -> list[dict] | None:
        """把一串拟合段沿法向平移（sign=+1 向外、-1 向内），两端不动；可用宽度由距离图限制。"""
        count = len(segs)
        if count == 0:
            return None
        # 每段的起止切向，节点法向取两侧平均（集合在左，外法向 = (-dy, dx)）
        t_in, t_out = [], []
        for index, seg in enumerate(segs):
            p0, p1 = nodes[index], nodes[index + 1]
            a = np.asarray(seg["h1"], np.float64) - p0 if seg["op"] == "C" else p1 - p0
            b = p1 - np.asarray(seg["h2"], np.float64) if seg["op"] == "C" else p1 - p0
            t_out.append(_unit(a))
            t_in.append(_unit(b))
        normals = []
        for index in range(count + 1):
            parts = []
            if index > 0:
                parts.append(t_in[index - 1])
            if index < count:
                parts.append(t_out[index])
            tangent = _unit(sum(parts))
            normals.append(sign * np.array([-tangent[1], tangent[0]]))
        amount = [0.0] * (count + 1)
        for index in range(1, count):
            depth = self._depth(nodes[index], normals[index], sign, dist)
            if depth is None:
                return None
            amount[index] = depth
        moved = [nodes[index] + normals[index] * amount[index] for index in range(count + 1)]
        out = []
        for index, seg in enumerate(segs):
            p1 = moved[index + 1]
            if seg["op"] == "C":
                push = max(amount[index], amount[index + 1])
                if count == 1:
                    push = self._depth(0.5 * (nodes[0] + nodes[1]), 0.5 * (normals[0] + normals[1]), sign, dist) or 0.0
                h1 = np.asarray(seg["h1"], np.float64) + normals[index] * push
                h2 = np.asarray(seg["h2"], np.float64) + normals[index + 1] * push
                out.append({"op": "C", "p": _xy(p1), "h1": _xy(h1), "h2": _xy(h2)})
            else:
                out.append({"op": "L", "p": _xy(p1)})
        if count == 1 and segs[0]["op"] == "L":
            mid = 0.5 * (nodes[0] + nodes[1])
            normal = sign * np.array([-t_out[0][1], t_out[0][0]])
            depth = self._depth(mid, normal, sign, dist)
            if depth is None:
                return None
            return [{"op": "L", "p": _xy(mid + normal * depth)}, {"op": "L", "p": _xy(nodes[1])}]
        return out

    def _depth(self, point, normal, sign: float, dist) -> float | None:
        """沿法向能垫进多深：向外时落点离更低层至少 1.5 像素；向内时落点到集合外最近处仍是这条边本身。"""
        base = self._local(np.asarray([point], np.float64))[0]
        unit = np.array([1.0 / self.sx, 1.0 / self.sy])
        for depth in (self.tuck, self.tuck * 0.6, self.tuck * 0.35):
            probe = base + normal * unit * depth
            px = int(np.clip(round(probe[0]), 0, dist.shape[1] - 1))
            py = int(np.clip(round(probe[1]), 0, dist.shape[0] - 1))
            room = float(dist[py, px])
            need = 1.5 if sign > 0 else depth / max(self.sx, self.sy) - 0.6
            if room >= need:
                return depth
        return None

    def _distance(self, which: str) -> np.ndarray:
        """距离图按需计算：out = 到最近更低层像素，in = 到集合外。"""
        found = self._dist.get(which)
        if found is None:
            mask = self._upper_or_self if which == "out" else self._member
            found = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
            self._dist[which] = found
        return found

    def _constrained(self, arc_id: int, rev: bool) -> bool:
        arc = self.pm["arcs"][arc_id]
        inside, outside = (arc["right"], arc["left"]) if rev else (arc["left"], arc["right"])
        return outside >= 0 and self.z[outside] < self.z_self and not self.own[inside]

    def _free(self, arc_id: int, rev: bool) -> bool:
        arc = self.pm["arcs"][arc_id]
        inside, outside = (arc["right"], arc["left"]) if rev else (arc["left"], arc["right"])
        if outside < 0:
            return True
        if inside >= 0 and self.own[inside] and self.z[outside] < self.z_self:
            return False
        return bool(self.z[outside] > self.z_self) or not (inside >= 0 and self.own[inside])

    def commands(self, cycle, fitted) -> list[dict]:
        self._flat: dict = {}
        self._keep: list = []
        nodes: list[list[float]] = []
        segs: list[dict] = []
        free: list[bool] = []
        owner: list[tuple[int, bool]] = []
        dense: list[np.ndarray | None] = []
        if self.own_runs is None:
            self.own_runs = self._own_runs(fitted)
        for arc_id, rev in cycle:
            fit = fitted[arc_id]
            start, part = (fit["start"], fit["segs"]) if not rev else _reverse(fit["start"], fit["segs"])
            flag = self._free(arc_id, rev)
            flats = _dense_of(self.dense_cache, arc_id, rev, fit)
            if flag and self._constrained(arc_id, rev):
                # 托住的上层区域对着更低层：轮廓向上层里缩进去，免得本色块的抗锯齿边渗到那条可见边上
                pts = [np.asarray(start, np.float64)] + [np.asarray(seg["p"], np.float64) for seg in part]
                moved = self._offset(pts, part, -1.0, self._distance("in"))
                if moved is not None:
                    part = moved
                    flats = [None] * len(part)
            if not nodes:
                nodes.append(list(start))
            for seg, flat in zip(part, flats):
                segs.append(seg)
                nodes.append(list(seg["p"]))
                free.append(flag)
                owner.append((arc_id, rev))
                dense.append(flat)
        count = len(segs)
        if count == 0:
            return []
        if all(free) and self.tuck_only:
            return self._own_grown(fitted)
        if all(free):
            # 整圈都是隐藏段：以离起点最远的节点为第二个钉点，分两段化简
            pts = np.asarray(nodes[:-1], np.float64)
            far = int(np.argmax(np.hypot(pts[:, 0] - pts[0, 0], pts[:, 1] - pts[0, 1])))
            cuts = [0, max(far, 1), count] if count >= 2 else [0, count]
        else:
            # 从一段可见段之后起算，隐藏段连成串
            first_fixed = free.index(False)
            rot = (first_fixed + 1) % count
            nodes = nodes[rot:-1] + nodes[: rot + 1] if rot else nodes
            segs = segs[rot:] + segs[:rot]
            free = free[rot:] + free[:rot]
            owner = owner[rot:] + owner[:rot]
            dense = dense[rot:] + dense[:rot]
            cuts = None
        self._dense, self._segs = dense, segs
        out: list[dict] = []
        if cuts is not None:
            for a, b in zip(cuts[:-1], cuts[1:]):
                out.extend(self._simplify(nodes, segs, a, b, ()))
        else:
            index = 0
            while index < count:
                if not free[index]:
                    out.append(segs[index])
                    index += 1
                    continue
                end = index
                while end < count and free[end]:
                    end += 1
                out.extend(self._choose(nodes, segs, index, end, owner[index:end], fitted))
                index = end
        if out:
            out[-1] = dict(out[-1], p=list(nodes[0]))
        return [{"op": "M", "p": list(nodes[0])}, *out, {"op": "Z"}]

    def _choose(self, nodes, segs, a: int, b: int, arcs_in_run, fitted) -> list[dict]:
        """隐藏段两种走法取锚点少的：绕到上层远端（整块托住上层）或贴着本区域垫进去；一样多时绕远端。
        某个上层区域指定由本色块托底时，只能绕远端。"""
        ends = (nodes[a], nodes[b])
        tucked = None
        insides = {self.pm["arcs"][arc_id]["right" if rev else "left"] for arc_id, rev in arcs_in_run}
        if not insides & self.keep_whole:
            key = (self._head(*arcs_in_run[0]), self._tail(*arcs_in_run[-1]))
            run = self.own_runs.get(key) if self.own_runs else None
            if run:
                tucked = self._tucked(run, fitted)
        if tucked is None:
            return self._simplify(nodes, segs, a, b, ends)
        if self.tuck_simplify:
            # 贴边垫入的那一串本身也被上层盖住：在走廊里拉直（不切掉本区域、不碰更低层），不必照抄可见弧的每个起伏
            t_nodes = [nodes[a]] + [seg["p"] for seg in tucked]
            # 留住引用：_piece 按 id(segs) 缓存，列表被回收后 id 可能被复用
            self._keep.append(tucked)
            pulled = self._simplify(t_nodes, tucked, 0, len(tucked), ends)
            if pulled is not None and len(pulled) <= len(tucked):
                tucked = pulled
        if self.tuck_only:
            return tucked
        # 绕远端一旦用到同样多的段就不必再算下去
        around = self._simplify(nodes, segs, a, b, ends, budget=len(tucked))
        return tucked if around is None else around

    def _simplify(self, nodes, segs, a: int, b: int, ends, budget: int | None = None) -> list[dict] | None:
        """贪心：从当前节点出发，找走廊里放得下的最远一根直线（先倍增试探再二分）；放不下就保留原段。"""
        out = []
        cur = a
        while cur < b:
            if budget is not None and len(out) >= budget:
                return None
            nxt = None
            if self._chord_ok(nodes, segs, cur, b, ends):
                nxt = b
            else:
                good, bad, step = None, b, 2
                while cur + step < b:
                    if not self._chord_ok(nodes, segs, cur, cur + step, ends):
                        bad = cur + step
                        break
                    good = cur + step
                    step *= 2
                if good is not None:
                    lo_j, hi_j = good, bad
                    while hi_j - lo_j > 1:
                        mid_j = (lo_j + hi_j) // 2
                        if self._chord_ok(nodes, segs, cur, mid_j, ends):
                            lo_j = mid_j
                        else:
                            hi_j = mid_j
                    nxt = lo_j
            if nxt is None:
                out.append(segs[cur])
                cur += 1
            else:
                out.append({"op": "L", "p": list(nodes[nxt])})
                cur = nxt
        return out

    def _piece(self, nodes, segs, index: int) -> np.ndarray:
        """第 index 段展平后的点（不含起点，局部工作坐标），按段缓存。"""
        from stage3.edge_routing import _flatten

        key = (id(segs), index)
        found = self._flat.get(key)
        if found is None:
            flat = self._dense[index] if segs is self._segs else None
            if flat is None:
                flat = _flatten([{"op": "M", "p": nodes[index]}, segs[index]], 1.0)[1:]
            found = self._local(flat)
            self._flat[key] = found
        return found

    def _chord_ok(self, nodes, segs, a: int, b: int, ends) -> bool:
        poly = np.vstack([self._local(np.asarray([nodes[a]], np.float64))] + [self._piece(nodes, segs, i) for i in range(a, b)])
        lo = np.maximum(np.floor(poly.min(axis=0)).astype(int) - 1, 0)
        hi = np.minimum(np.ceil(poly.max(axis=0)).astype(int) + 2, (self.bad.shape[1], self.bad.shape[0]))
        if hi[0] <= lo[0] or hi[1] <= lo[1]:
            return True
        sub = self.bad[lo[1] : hi[1], lo[0] : hi[0]]
        cnt = np.round((poly - lo) * 16).astype(np.int32).reshape(-1, 1, 2)
        area = np.zeros(sub.shape, np.uint8)
        cv2.fillPoly(area, [cnt], 1, lineType=cv2.LINE_8, shift=4)
        cv2.polylines(area, [cnt[[0, -1]]], False, 1, 1, cv2.LINE_8, shift=4)
        inside = area > 0
        # 本区域自己的像素一个也不许切掉，哪怕原路径正好压着它（画布边上的那几串）
        core = self.core_px[lo[1] : hi[1], lo[0] : hi[0]]
        if not (inside & (sub | core)).any():
            return True
        # 原路径压过的像素本来就被这条轮廓贴着，不算新增越界
        path = np.zeros(sub.shape, np.uint8)
        cv2.polylines(path, [cnt], False, 1, 1, cv2.LINE_8, shift=4)
        hit = inside & (((path == 0) & sub) | core)
        if not hit.any():
            return True
        if not ends:
            return False
        # 串的两端紧挨着可见段，走廊在那里必然收窄到零：端点附近不计
        ys, xs = np.nonzero(hit)
        keep = np.ones(len(xs), bool)
        radius = self.margin + 1.6
        for end in ends:
            ex, ey = self._local(np.asarray([end], np.float64))[0] - lo
            keep &= np.hypot(xs - ex, ys - ey) > radius
        return not keep.any()

    def _local(self, pts) -> np.ndarray:
        pts = np.asarray(pts, np.float64).copy()
        pts[:, 0] = pts[:, 0] / self.sx - self.x0 - 0.5
        pts[:, 1] = pts[:, 1] / self.sy - self.y0 - 0.5
        return pts


def _dense_of(cache: dict, arc_id: int, rev: bool, fit: dict) -> list[np.ndarray]:
    """弧的每段展平后的点（不含段起点，显示坐标），正反两个方向各算一次，供各色块共用。"""
    from stage3.edge_routing import _flatten

    key = (arc_id, rev)
    found = cache.get(key)
    if found is not None:
        return found
    forward = cache.get((arc_id, False))
    if forward is None:
        forward = []
        cursor = fit["start"]
        for seg in fit["segs"]:
            forward.append(_flatten([{"op": "M", "p": cursor}, seg], 1.0)[1:])
            cursor = seg["p"]
        cache[(arc_id, False)] = forward
    if not rev:
        return forward
    starts = [np.asarray([fit["start"]], np.float32)] + [np.asarray([seg["p"]], np.float32) for seg in fit["segs"][:-1]]
    backward = [np.vstack((starts[i], forward[i][:-1]))[::-1] for i in range(len(forward) - 1, -1, -1)]
    cache[key] = backward
    return backward


def _hole_needed(pm, cycle, inside, z, z_self: int, nbrs) -> bool:
    """洞里（补集的这一连通块）只要有更低层的区域就得留洞；全是更高层的就填实，让它垫在下面。"""
    seeds = set()
    for arc_id, _rev in cycle:
        arc = pm["arcs"][arc_id]
        for label in (arc["left"], arc["right"]):
            if label >= 0 and not inside[label]:
                seeds.add(label)
            if label < 0:
                return True
    seen = set(seeds)
    stack = list(seeds)
    while stack:
        cur = stack.pop()
        if z[cur] <= z_self:
            return True
        for other in nbrs.get(cur, ()):
            if other not in seen and not inside[other]:
                seen.add(other)
                stack.append(other)
    return False


def _anchors(commands: list[dict]) -> list[dict]:
    anchors = []
    sub_start = 0
    for index, cmd in enumerate(commands):
        if cmd["op"] == "M":
            sub_start = index
            continue
        if cmd["op"] == "Z":
            continue
        nxt = commands[index + 1] if index + 1 < len(commands) else None
        if nxt is not None and nxt["op"] == "Z":
            nxt = commands[sub_start + 1]
        h_in = cmd.get("h2") if cmd["op"] == "C" else None
        h_out = nxt.get("h1") if nxt is not None and nxt["op"] == "C" else None
        anchors.append(_anchor_item(cmd["p"], h_in, h_out, _prev_point(commands, index), nxt))
    return anchors


def _prev_point(commands, index):
    return commands[index - 1]["p"] if index > 0 else None


def _anchor_item(point, h_in, h_out, prev_p, nxt) -> dict:
    p = np.asarray(point, np.float64)
    tin = p - np.asarray(h_in if h_in is not None else (prev_p if prev_p is not None else point), np.float64)
    if h_out is not None:
        tout = np.asarray(h_out, np.float64) - p
    elif nxt is not None and "p" in nxt:
        tout = np.asarray(nxt["p"], np.float64) - p
    else:
        tout = tin
    ni, no = float(np.hypot(*tin)), float(np.hypot(*tout))
    kind = "smooth"
    if ni > 1e-6 and no > 1e-6:
        cos = float(np.dot(tin, tout) / (ni * no))
        if cos < math.cos(math.radians(12.0)):
            kind = "cusp"
    item = {"p": [round(float(point[0]), 2), round(float(point[1]), 2)], "kind": kind}
    if h_in is not None:
        item["h_in"] = [round(float(h_in[0]), 2), round(float(h_in[1]), 2)]
    if h_out is not None:
        item["h_out"] = [round(float(h_out[0]), 2), round(float(h_out[1]), 2)]
    return item


def _round(commands: list[dict]) -> list[dict]:
    out = []
    for cmd in commands:
        item = {"op": cmd["op"]}
        for key in ("p", "h1", "h2"):
            if cmd.get(key) is not None:
                item[key] = [round(float(cmd[key][0]), 2), round(float(cmd[key][1]), 2)]
        out.append(item)
    return out


def _export_arcs(pm: dict, fitted: list[dict], scale, z: np.ndarray, dense_cache: dict, jxy=None) -> dict:
    """对外的弧数据：每段弧一条记录，两侧区域、上层区域（画出这条可见边的色块）、交汇点、长度和拟合命令。"""
    factor = np.array(scale, np.float32)
    corner_xy = pm["junctions"] * factor if jxy is None else np.asarray(jxy, np.float64)
    junctions = [{"id": index, "p": [float(x), float(y)]} for index, (x, y) in enumerate(corner_xy.tolist())]
    arcs = []
    for arc, fit in zip(pm["arcs"], fitted):
        commands = [{"op": "M", "p": fit["start"]}, *fit["segs"]]
        if not arc["closed"]:
            # 交汇点一致：两端必须与交汇点坐标逐位相同，所有共用该交汇点的弧才会严丝合缝
            end = fit["segs"][-1]["p"]
            if fit["start"] != junctions[arc["start"]]["p"] or end != junctions[arc["end"]]["p"]:
                raise AssertionError(f"弧 {arc['id']} 的端点没有落在交汇点上")
        else:
            commands.append({"op": "Z"})
        flat = np.vstack([np.asarray([fit["start"]], np.float32), *_dense_of(dense_cache, arc["id"], False, fit)])
        length = float(np.hypot(*np.diff(flat, axis=0).T).sum()) if len(flat) > 1 else 0.0
        left, right = arc["left"], arc["right"]
        if left < 0 or right < 0:
            upper = max(left, right)
        else:
            upper = left if z[left] > z[right] else right
        arcs.append(
            {
                "id": arc["id"],
                "left": left,
                "right": right,
                "upper": int(upper),
                "start": arc["start"],
                "end": arc["end"],
                "closed": bool(arc["closed"]),
                "length": round(length, 2),
                "corners": int(fit["corners"]),
                "commands": _round(commands),
                # 每段命令的图元类型：line / arc / curve（未规整时为空）
                "kinds": list(fit.get("kinds", [])),
                # 整形图元（circle / ellipse / quad）：这条弧落在某个色块拟合出的整圆、椭圆或四边形上
                "primitive": fit.get("primitive"),
            }
        )
    incident: dict[int, list[int]] = {}
    for arc in arcs:
        for key in ("start", "end"):
            if arc[key] >= 0:
                incident.setdefault(arc[key], []).append(arc["id"])
    for item in junctions:
        item["p"] = [round(item["p"][0], 2), round(item["p"][1], 2)]
        item["arcs"] = sorted(set(incident.get(item["id"], [])))
    return {"arcs": arcs, "junctions": junctions}
