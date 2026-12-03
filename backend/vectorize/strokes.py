"""跨交点长笔画、断口焊接、高光双脊塌缩与主次分级。"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from vectorize.geom import (
    angle_between,
    arc_length,
    cross2,
    dot,
    point_segment_distance,
    principal_axis,
    resample_polyline,
    sample_nearest,
    sample_bilinear,
    sample_cubic_polyline,
    turn_through,
    unit,
)
from vectorize.skeleton import Edge, SkeletonGraph, _dissolve_degree_two, _orient_from

_PRIMARY = 0.50
_COS36 = float(np.cos(np.deg2rad(36.0)))
_CORNER_TURN = 110.0
_LOOP_ROUNDNESS = 0.30
_TEE_REACH = 0.8
_TEE_INK = 0.20
_WELD_INK = 0.25


@dataclass
class Stroke:
    pts: np.ndarray
    radii: np.ndarray
    cusp: np.ndarray
    closed: bool = False
    bridges: list = field(default_factory=list)
    score: float = 0.0
    tier: str = "secondary"


def trace_strokes(graph: SkeletonGraph, max_turn_deg: float) -> list[Stroke]:
    strokes: list[Stroke] = _extract_loops(graph, max_turn_deg)
    pairs = _pair_junctions(graph, max_turn_deg)
    consumed: set[int] = set()

    def walk(edge_id: int, start_node: int) -> list[Stroke]:
        chunks_p: list[np.ndarray] = []
        chunks_r: list[np.ndarray] = []
        chunks_c: list[np.ndarray] = []
        first_edge = edge_id
        first_node = start_node
        closed = False
        # 经过的交点 → 当时已有的点数；笔画最后回到走过的交点时，把那一圈拆成闭合笔画。
        marks: dict[int, int] = {}
        end_node = None
        if start_node in graph.junctions:
            _push_point(chunks_p, chunks_r, chunks_c, graph.junctions[start_node].xy, graph.junctions[start_node].radius, start_node in graph.cusp_nodes)
            marks[start_node] = 0
        guard = 0
        while guard < 8000:
            guard += 1
            if edge_id in consumed or edge_id not in graph.edges:
                break
            edge = graph.edges[edge_id]
            consumed.add(edge_id)
            if edge.u == edge.v:
                seq = edge.pts
                rad = edge.radii
                if edge.u in graph.junctions and len(seq):
                    center = graph.junctions[edge.u].xy
                    seq = np.vstack((center, seq, center)).astype(np.float32)
                    mid_r = np.float32(graph.junctions[edge.u].radius)
                    rad = np.concatenate(([mid_r], rad, [mid_r])).astype(np.float32)
                chunks_p.append(np.asarray(seq, np.float32))
                chunks_r.append(np.asarray(rad, np.float32))
                flag = np.zeros(len(seq), dtype=bool)
                chunks_c.append(flag)
                closed = True
                break
            if start_node == edge.u:
                seq, rad, nxt = edge.pts, edge.radii, edge.v
            elif start_node == edge.v:
                seq, rad, nxt = edge.pts[::-1], edge.radii[::-1], edge.u
            else:
                break
            if chunks_p:
                _bridge_junction(chunks_p, chunks_r, chunks_c, start_node, graph, seq[0])
                if start_node in graph.junctions and start_node not in marks:
                    marks[start_node] = sum(len(chunk) for chunk in chunks_p) - 1
            chunks_p.append(np.ascontiguousarray(seq, dtype=np.float32))
            chunks_r.append(np.ascontiguousarray(rad, dtype=np.float32))
            chunks_c.append(np.zeros(len(seq), dtype=bool))
            partner = pairs.get((edge_id, nxt))
            if partner is None or partner in consumed or partner not in graph.edges:
                if nxt in graph.junctions:
                    _push_point(
                        chunks_p,
                        chunks_r,
                        chunks_c,
                        graph.junctions[nxt].xy,
                        graph.junctions[nxt].radius,
                        nxt in graph.cusp_nodes,
                    )
                if partner == first_edge and nxt == first_node:
                    closed = True
                end_node = nxt
                break
            edge_id = int(partner)
            start_node = nxt
        if not chunks_p:
            return []
        pts = np.vstack(chunks_p).astype(np.float32)
        radii = np.concatenate(chunks_r).astype(np.float32)
        cusp = np.concatenate(chunks_c).astype(bool)
        if not closed and end_node in marks:
            cut = marks[end_node]
            if cut == 0:
                closed = True
            elif arc_length(pts[cut:]) >= 10.0:
                tail = Stroke(pts[: cut + 1].copy(), radii[: cut + 1].copy(), cusp[: cut + 1].copy())
                loop = Stroke(pts[cut:].copy(), radii[cut:].copy(), cusp[cut:].copy(), closed=True)
                _trim_loop(loop)
                return [item for item in (tail, loop) if len(item.pts) >= 2]
        stroke = Stroke(pts, radii, cusp, closed=closed)
        if closed:
            _trim_loop(stroke)
        return [stroke]

    def chain_start(edge_id: int, node: int) -> tuple[int, int]:
        """沿配对往回走到链的起点（未配对的一端）；整条是环就原地返回。"""
        cur_edge, cur_node = edge_id, node
        guard = 0
        while guard < 8000:
            guard += 1
            partner = pairs.get((cur_edge, cur_node))
            if partner is None or partner in consumed or partner not in graph.edges or partner == edge_id:
                return cur_edge, cur_node
            other = graph.edges[partner]
            far = other.v if other.u == cur_node else other.u
            cur_edge, cur_node = int(partner), int(far)
        return edge_id, node

    for node in list(graph.adj):
        if graph.degree(node) > 1:
            continue
        for edge_id in list(graph.adj.get(node, ())):
            if edge_id not in consumed:
                strokes.extend(item for item in walk(edge_id, node) if len(item.pts) >= 2)
    for edge_id, edge in list(graph.edges.items()):
        if edge_id in consumed:
            continue
        if edge.u == edge.v:
            strokes.extend(item for item in walk(edge_id, edge.u) if len(item.pts) >= 2)
            continue
        start_edge, start = chain_start(edge_id, edge.u)
        strokes.extend(item for item in walk(start_edge, start) if len(item.pts) >= 2)
    return strokes


def _extract_loops(graph: SkeletonGraph, max_turn: float) -> list[Stroke]:
    """骨架图的面（平面嵌入里的最小环）先整条取成闭合笔画。

    环要够“胖”（排除平行双线之间的细缝和交点内的小圈），而且不能在十字交叉处
    拐弯——两条环边在交点外都有能直线接走的分支，说明它是网格的一格，不是轮廓。
    候选环按周长从大到小贪心取边不重叠的；取走的边从图里删掉，剩下的照常追踪。
    """
    rotation = _rotation_system(graph)
    if not rotation:
        return []
    seen: set[tuple[int, int]] = set()
    candidates = []
    for start in list(rotation.keys()):
        for edge_id in rotation[start]:
            if (edge_id, start) in seen:
                continue
            walk = _face_walk(graph, rotation, edge_id, start, seen)
            cycle = _face_cycle(walk)
            if cycle is None:
                continue
            stroke = _loop_stroke(graph, cycle)
            perimeter = arc_length(np.vstack((stroke.pts, stroke.pts[:1])))
            radius = float(np.median(stroke.radii))
            if perimeter < max(24.0, 12.0 * radius):
                continue
            area = abs(_polygon_area(stroke.pts))
            if 4.0 * np.pi * area / max(perimeter * perimeter, 1e-6) < _LOOP_ROUNDNESS:
                continue
            if _crosses_grid(graph, cycle, max_turn):
                continue
            candidates.append((perimeter, cycle, stroke))
    candidates.sort(key=lambda item: item[0])
    taken: set[int] = set()
    loops: list[Stroke] = []
    for _perimeter, cycle, stroke in candidates:
        edges = {edge_id for edge_id, _node in cycle}
        if edges & taken:
            continue
        taken |= edges
        loops.append(stroke)
    if taken:
        for edge_id in taken:
            graph.remove_edge(edge_id)
        _dissolve_degree_two(graph)
    return loops


def _rotation_system(graph: SkeletonGraph) -> dict[int, list[int]]:
    """每个结点按离开方向的极角排好的关联边（自环不参与）。"""
    rotation: dict[int, list[int]] = {}
    for node, edge_ids in graph.adj.items():
        items = []
        for edge_id in edge_ids:
            edge = graph.edges[edge_id]
            if edge.u == edge.v:
                continue
            direction = _leaving(graph, edge, node)
            items.append((float(np.arctan2(direction[1], direction[0])), edge_id))
        if items:
            items.sort()
            rotation[node] = [edge_id for _angle, edge_id in items]
    return rotation


def _leaving(graph: SkeletonGraph, edge: Edge, node: int) -> np.ndarray:
    """离开结点的方向，只看紧挨结点的一小段，保证极角序与平面嵌入一致。"""
    pts, _rad = _orient_from(edge, node)
    if len(pts) == 0:
        return np.array([1.0, 0.0], np.float32)
    origin = graph.junctions[node].xy if node in graph.junctions else pts[0]
    reach = (graph.junctions[node].radius + 1.5) if node in graph.junctions else 3.0
    dist = np.hypot(pts[:, 0] - origin[0], pts[:, 1] - origin[1])
    beyond = np.flatnonzero(dist >= reach)
    target = pts[beyond[0]] if len(beyond) else pts[-1]
    direction = unit(target - origin)
    if float(np.linalg.norm(direction)) < 0.5 and len(pts) >= 2:
        direction = unit(pts[-1] - pts[0])
    return direction


def _face_walk(graph: SkeletonGraph, rotation, edge_id: int, start: int, seen: set) -> list[tuple[int, int]]:
    """沿半边走一圈：到达结点后取反向半边在极角序里的下一条。"""
    walk: list[tuple[int, int]] = []
    edge_id, node = int(edge_id), int(start)
    guard = 0
    while (edge_id, node) not in seen and guard < 20000:
        guard += 1
        seen.add((edge_id, node))
        walk.append((edge_id, node))
        edge = graph.edges[edge_id]
        nxt = edge.v if edge.u == node else edge.u
        ring = rotation.get(nxt)
        if not ring or edge_id not in ring:
            return []
        index = ring.index(edge_id)
        edge_id, node = ring[(index + 1) % len(ring)], nxt
    if not walk or (edge_id, node) != walk[0]:
        return []
    return walk


def _face_cycle(walk: list[tuple[int, int]]) -> list[tuple[int, int]] | None:
    """去掉面边界上来回各走一次的树枝，剩下的必须是只过每个交点一次的简单环。"""
    count: dict[int, int] = {}
    for edge_id, _node in walk:
        count[edge_id] = count.get(edge_id, 0) + 1
    cycle = [(edge_id, node) for edge_id, node in walk if count[edge_id] == 1]
    if len(cycle) < 2:
        return None
    nodes = [node for _edge, node in cycle]
    if len(set(nodes)) != len(nodes):
        return None
    return cycle


def _crosses_grid(graph: SkeletonGraph, cycle, max_turn: float) -> bool:
    for index, (edge_id, node) in enumerate(cycle):
        prev_edge = cycle[index - 1][0]
        if node not in graph.junctions:
            return True
        t_in = _inward_tangent(graph, graph.edges[prev_edge], node)
        t_out = _inward_tangent(graph, graph.edges[edge_id], node)
        if turn_through(t_in, t_out) < max_turn:
            continue
        straight_in = straight_out = False
        for other in graph.adj.get(node, ()):
            if other in (edge_id, prev_edge) or graph.edges[other].u == graph.edges[other].v:
                continue
            t_other = _inward_tangent(graph, graph.edges[other], node)
            straight_in = straight_in or turn_through(t_in, t_other) < max_turn
            straight_out = straight_out or turn_through(t_out, t_other) < max_turn
        if straight_in and straight_out:
            return True
    return False


def _loop_stroke(graph: SkeletonGraph, cycle) -> Stroke:
    chunks_p: list[np.ndarray] = []
    chunks_r: list[np.ndarray] = []
    chunks_c: list[np.ndarray] = []
    oriented = [_orient_from(graph.edges[edge_id], node) for edge_id, node in cycle]
    for index, (edge_id, node) in enumerate(cycle):
        pts, rad = oriented[index]
        prev_end = oriented[index - 1][0][-1]
        if node in graph.junctions and len(pts):
            # 顺滑穿过交点时直接连两端，交点中心只在拐角处保留，免得在圆弧上压出折角。
            junction = graph.junctions[node]
            gap = angle_between(prev_end - junction.xy, pts[0] - junction.xy)
            if gap < 135.0:
                _push_point(chunks_p, chunks_r, chunks_c, junction.xy, junction.radius, False)
        chunks_p.append(np.ascontiguousarray(pts, dtype=np.float32))
        chunks_r.append(np.ascontiguousarray(rad, dtype=np.float32))
        chunks_c.append(np.zeros(len(pts), dtype=bool))
    return Stroke(
        np.vstack(chunks_p).astype(np.float32),
        np.concatenate(chunks_r).astype(np.float32),
        np.concatenate(chunks_c).astype(bool),
        closed=True,
    )


def _polygon_area(pts: np.ndarray) -> float:
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _trim_loop(stroke: Stroke) -> None:
    pts = stroke.pts
    if len(pts) >= 4 and float(np.hypot(*(pts[0] - pts[-1]))) < 1.6:
        stroke.pts = pts[:-1]
        stroke.radii = stroke.radii[:-1]
        stroke.cusp = stroke.cusp[:-1]


def weld_gaps(
    strokes: list[Stroke], oklab: np.ndarray, gap_max: float, ink: np.ndarray | None = None
) -> tuple[list[Stroke], int]:
    if gap_max < 2.0 or len(strokes) < 1:
        return strokes, 0
    ends = _open_ends(strokes, min_len=10.0)
    matches = _match_ends(ends, strokes, oklab, gap_max, ink)
    merged, used = _merge_matches(strokes, matches)
    leftovers = [strokes[index] for index in range(len(strokes)) if index not in used]
    merged.extend(leftovers)
    extra = _snap_tees(merged, gap_max, oklab, ink)
    return merged, len(matches) + extra


def collapse_highlights(strokes: list[Stroke], oklab: np.ndarray, enabled: bool) -> tuple[list[Stroke], int]:
    if not enabled or len(strokes) < 2:
        return strokes, 0
    feats = [_feat(stroke) for stroke in strokes]
    drop: set[int] = set()
    collapsed = 0
    cell = 28.0
    buckets: dict[tuple[int, int], list[int]] = {}
    for index, feat in enumerate(feats):
        if feat is None:
            continue
        x0, y0, x1, y1 = feat["bbox"]
        for gy in range(int(y0 // cell), int(y1 // cell) + 1):
            for gx in range(int(x0 // cell), int(x1 // cell) + 1):
                buckets.setdefault((gx, gy), []).append(index)
    seen: set[tuple[int, int]] = set()
    for group in buckets.values():
        for ia in range(len(group)):
            i = group[ia]
            if i in drop or feats[i] is None:
                continue
            for ib in range(ia + 1, len(group)):
                j = group[ib]
                if j <= i or j in drop or feats[j] is None:
                    continue
                key = (i, j)
                if key in seen:
                    continue
                seen.add(key)
                if not _parallel_pair(feats[i], feats[j]):
                    continue
                if not _bright_core(feats[i], feats[j], strokes[i], strokes[j], oklab):
                    continue
                weaker = j if _strength(strokes[i], feats[i]) >= _strength(strokes[j], feats[j]) else i
                drop.add(weaker)
                collapsed += 1
                if weaker == i:
                    break
    kept = [stroke for index, stroke in enumerate(strokes) if index not in drop]
    return kept, collapsed


def score_strokes(strokes: list[Stroke], oklab: np.ndarray) -> list[Stroke]:
    for stroke in strokes:
        _assign_score(stroke, oklab)
    return strokes


def filter_detail(strokes: list[Stroke], detail_keep: float, show_secondary: bool) -> list[Stroke]:
    floor = (1.0 - float(np.clip(detail_keep, 0.0, 1.0))) * _PRIMARY
    kept = []
    for stroke in strokes:
        if stroke.tier != "primary" and stroke.score < floor:
            continue
        if stroke.tier != "primary" and not show_secondary:
            continue
        kept.append(stroke)
    return kept


def _pair_junctions(graph: SkeletonGraph, max_turn: float) -> dict[tuple[int, int], int]:
    pairs: dict[tuple[int, int], int] = {}
    for node in graph.junctions:
        incident = []
        for edge_id in graph.adj.get(node, ()):
            edge = graph.edges[edge_id]
            if edge.u == edge.v:
                continue
            incident.append((edge_id, _inward_tangent(graph, edge, node)))
        if len(incident) < 3:
            continue
        candidates = []
        for i in range(len(incident)):
            for k in range(i + 1, len(incident)):
                angle = turn_through(incident[i][1], incident[k][1])
                if angle < max_turn:
                    candidates.append((angle, i, k))
        candidates.sort()
        used: set[int] = set()
        for _angle, i, k in candidates:
            if i in used or k in used:
                continue
            used.add(i)
            used.add(k)
            left = incident[i][0]
            right = incident[k][0]
            pairs[(left, node)] = right
            pairs[(right, node)] = left
        # 直线贯通配完后，剩下的分支两两按拐角接上（拟合时成为尖角锚点），不在交点各自断开。
        corners = []
        for i in range(len(incident)):
            for k in range(i + 1, len(incident)):
                if i in used or k in used:
                    continue
                angle = turn_through(incident[i][1], incident[k][1])
                if angle < _CORNER_TURN:
                    corners.append((angle, i, k))
        corners.sort()
        for _angle, i, k in corners:
            if i in used or k in used:
                continue
            used.add(i)
            used.add(k)
            left = incident[i][0]
            right = incident[k][0]
            pairs[(left, node)] = right
            pairs[(right, node)] = left
    return pairs


def _inward_tangent(graph: SkeletonGraph, edge: Edge, node: int) -> np.ndarray:
    junction = graph.junctions[node]
    pts, _rad = _orient_from(edge, node)
    if len(pts) == 0:
        return np.array([1.0, 0.0], np.float32)
    dist = np.linalg.norm(pts - junction.xy, axis=1)
    outside = np.flatnonzero(dist > 1.5 * max(junction.radius, 0.6))
    if len(outside) >= 2:
        sample = pts[outside[:12]]
    else:
        sample = pts[: min(8, len(pts))]
    if len(sample) < 2:
        return unit(junction.xy - pts[0])
    return unit(sample[0] - sample[-1])


def _push_point(chunks_p, chunks_r, chunks_c, xy, radius, cusp: bool) -> None:
    chunks_p.append(np.asarray(xy, np.float32).reshape(1, 2))
    chunks_r.append(np.array([radius], np.float32))
    chunks_c.append(np.array([cusp], dtype=bool))


def _bridge_junction(chunks_p, chunks_r, chunks_c, node: int, graph: SkeletonGraph, nxt_xy: np.ndarray) -> None:
    if node not in graph.junctions:
        return
    junction = graph.junctions[node]
    prev = chunks_p[-1][-1]
    if float(np.hypot(*(prev - junction.xy))) > 0.75:
        _push_point(chunks_p, chunks_r, chunks_c, junction.xy, junction.radius, node in graph.cusp_nodes)
    elif node in graph.cusp_nodes:
        chunks_c[-1][-1] = True


def _open_ends(strokes: list[Stroke], min_len: float) -> list[dict]:
    ends = []
    for index, stroke in enumerate(strokes):
        if stroke.closed or len(stroke.pts) < 2:
            continue
        length = arc_length(stroke.pts)
        if length < min_len:
            continue
        radius = float(np.median(stroke.radii))
        ends.append(
            {
                "stroke": index,
                "end": 0,
                "p": stroke.pts[0].copy(),
                "t": _outward(stroke.pts, True),
                "r": radius,
                "len": length,
            }
        )
        ends.append(
            {
                "stroke": index,
                "end": 1,
                "p": stroke.pts[-1].copy(),
                "t": _outward(stroke.pts, False),
                "r": radius,
                "len": length,
            }
        )
    return ends


def _outward(pts: np.ndarray, at_start: bool) -> np.ndarray:
    if at_start:
        window = pts[: min(8, len(pts))]
        hint = pts[0] - pts[min(6, len(pts) - 1)]
    else:
        window = pts[-min(8, len(pts)) :]
        hint = pts[-1] - pts[max(0, len(pts) - 7)]
    if len(window) < 2 or float(np.linalg.norm(hint)) < 1e-6:
        return unit(hint)
    return unit(window[0] - window[-1] if at_start else window[-1] - window[0])


def _match_ends(
    ends: list[dict], strokes: list[Stroke], oklab: np.ndarray, gap_max: float, ink: np.ndarray | None = None
) -> list[dict]:
    count = len(ends)
    if count < 2:
        return []
    candidates: list[tuple[int, int, float]] = []
    cell = max(gap_max, 4.0)
    buckets: dict[tuple[int, int], list[int]] = {}
    for index, item in enumerate(ends):
        key = (int(item["p"][0] // cell), int(item["p"][1] // cell))
        buckets.setdefault(key, []).append(index)
    seen: set[tuple[int, int]] = set()
    for index, item in enumerate(ends):
        cx = int(item["p"][0] // cell)
        cy = int(item["p"][1] // cell)
        for oy in (cy - 1, cy, cy + 1):
            for ox in (cx - 1, cx, cx + 1):
                for other in buckets.get((ox, oy), ()):
                    if other <= index or (index, other) in seen:
                        continue
                    seen.add((index, other))
                    cost = _pair_cost(ends[index], ends[other], strokes, oklab, gap_max, ink)
                    if cost is None:
                        continue
                    candidates.append((index, other, cost))
    if not candidates:
        return []
    parent = np.arange(count, dtype=np.int32)

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = int(parent[index])
        return index

    for i, j, _cost in candidates:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
    groups: dict[int, list[int]] = {}
    involved = {node for pair in candidates for node in pair[:2]}
    for node in involved:
        groups.setdefault(find(node), []).append(node)
    chosen: list[tuple[int, int]] = []
    for group in groups.values():
        if len(group) < 2:
            continue
        local = {node: pos for pos, node in enumerate(group)}
        matrix = np.full((len(group), len(group)), 1e5, dtype=np.float64)
        allowed: set[tuple[int, int]] = set()
        for i, j, cost in candidates:
            if i not in local or j not in local:
                continue
            matrix[local[i], local[j]] = cost
            matrix[local[j], local[i]] = cost
            allowed.add((i, j))
            allowed.add((j, i))
        rows, cols = linear_sum_assignment(matrix)
        for row, col in zip(rows, cols):
            if row >= col or matrix[row, col] >= 1e4:
                continue
            left = group[int(row)]
            right = group[int(col)]
            if (left, right) in allowed or (right, left) in allowed:
                chosen.append((left, right))
    matches = []
    for left, right in chosen:
        record = _bridge_record(ends[left], ends[right])
        matches.append(record)
    return matches


def _pair_cost(
    a: dict, b: dict, strokes: list[Stroke], oklab: np.ndarray, gap_max: float, ink: np.ndarray | None = None
) -> float | None:
    if a["stroke"] == b["stroke"] and a["end"] == b["end"]:
        return None
    delta = b["p"] - a["p"]
    dist = float(np.hypot(delta[0], delta[1]))
    if dist < 2.0 or dist > gap_max:
        return None
    direction = delta / dist
    strict = _axial(delta, a["t"]) and _axial(-delta, b["t"])
    strict = strict and dot(a["t"], direction) > _COS36 and dot(b["t"], -direction) > _COS36
    if not strict:
        # 缺口处有弱墨线时放宽到 ±60°：阶段一把一条弯线断开，两端切向常对不齐。
        if ink is None or min(dot(a["t"], direction), dot(b["t"], -direction)) <= 0.5:
            return None
        if _ink_support(ink, a["p"], b["p"]) < _WELD_INK:
            return None
    radius_gap = abs(a["r"] - b["r"]) / max(a["r"], b["r"], 0.6)
    if radius_gap >= 0.60:
        return None
    if a["stroke"] == b["stroke"]:
        stroke = strokes[a["stroke"]]
        if a["len"] < max(40.0, dist * 3.0):
            return None
        mid = stroke.pts[len(stroke.pts) // 2]
        if float(point_segment_distance(mid.reshape(1, 2), a["p"], b["p"])[0]) > 0.55 * dist:
            return None
    penalty = _barrier(oklab, a["p"], b["p"], 2.0 * max(a["r"], b["r"]) + 2.0)
    if penalty is None:
        return None
    average = max(0.6, 0.5 * (a["r"] + b["r"]))
    cost = dist / average + 4.0 * ((1.0 - dot(a["t"], direction)) + (1.0 + dot(b["t"], direction)))
    cost += penalty
    if cost > 28.0:
        return None
    return float(cost)


def _axial(delta, tangent) -> bool:
    parallel = dot(delta, tangent)
    lateral = abs(cross2(delta, tangent))
    return parallel > 0.0 and parallel > 1.75 * lateral


def _barrier(oklab: np.ndarray, start: np.ndarray, end: np.ndarray, inset_px: float = 0.0) -> float | None:
    # 骨架端点落在墨线里（线稿类图片里是深色），往缺口内侧让出一个线宽再比，免得把墨线自身当成硬边。
    dist = float(np.hypot(*(end - start)))
    inset = min(0.4, inset_px / dist) if dist > 1e-3 else 0.0
    ts = (inset, 0.5, 1.0 - inset)
    samples = np.stack([start * (1.0 - t) + end * t for t in ts], axis=0).astype(np.float32)
    colors = sample_bilinear(oklab, samples)
    de_left = float(np.linalg.norm(colors[1] - colors[0]))
    de_right = float(np.linalg.norm(colors[1] - colors[2]))
    de_ends = float(np.linalg.norm(colors[0] - colors[2]))
    if de_left > 0.12 and de_right > 0.12 and de_ends < 0.08:
        return None
    if max(de_left, de_right) > 0.18:
        return 4.0
    if max(de_left, de_right) > 0.14:
        return 2.0
    return 0.0


def _bridge_record(a: dict, b: dict) -> dict:
    delta = b["p"] - a["p"]
    dist = max(float(np.hypot(delta[0], delta[1])), 1e-3)
    h1 = a["p"] + a["t"] * (dist / 3.0)
    h2 = b["p"] + b["t"] * (dist / 3.0)
    samples = sample_cubic_polyline(a["p"], h1, h2, b["p"], 1.15)[1:-1]
    if len(samples) == 0:
        samples = np.vstack((a["p"], b["p"])).astype(np.float32)
    radii = np.linspace(a["r"], b["r"], len(samples), dtype=np.float32)
    return {
        "i": a["stroke"],
        "ei": a["end"],
        "j": b["stroke"],
        "ej": b["end"],
        "samples": samples.astype(np.float32),
        "radii": radii,
        "record": {
            "p0": [float(a["p"][0]), float(a["p"][1])],
            "h1": [float(h1[0]), float(h1[1])],
            "h2": [float(h2[0]), float(h2[1])],
            "p1": [float(b["p"][0]), float(b["p"][1])],
            "kind": "gap",
        },
    }


def _merge_matches(strokes: list[Stroke], matches: list[dict]) -> tuple[list[Stroke], set[int]]:
    link: dict[tuple[int, int], dict] = {}
    for match in matches:
        link[(match["i"], match["ei"])] = {**match, "forward": True}
        link[(match["j"], match["ej"])] = {
            **match,
            "i": match["j"],
            "ei": match["ej"],
            "j": match["i"],
            "ej": match["ei"],
            "forward": False,
        }
    used: set[int] = set()
    output: list[Stroke] = []
    for start in range(len(strokes)):
        if start in used or start not in {item["i"] for item in matches}:
            continue
        if (start, 0) not in link:
            flip = False
        elif (start, 1) not in link:
            flip = True
        else:
            flip = False
        sequence = [(start, flip)]
        bridges = []
        used.add(start)
        tail_sid, tail_flip = start, flip
        closed = False
        guard = 0
        while guard < len(strokes) + 2:
            guard += 1
            tail_end = 0 if tail_flip else 1
            match = link.get((tail_sid, tail_end))
            if match is None:
                break
            other = int(match["j"])
            other_flip = int(match["ej"]) == 1
            if other == start:
                bridges.append(match)
                closed = True
                break
            if other in used:
                break
            bridges.append(match)
            used.add(other)
            sequence.append((other, other_flip))
            tail_sid, tail_flip = other, other_flip
        output.append(_assemble(strokes, sequence, bridges, closed))
    return output, used


def _assemble(strokes: list[Stroke], sequence: list[tuple[int, bool]], bridges: list[dict], closed: bool) -> Stroke:
    parts_p = []
    parts_r = []
    parts_c = []
    records = []
    for index, (sid, flip) in enumerate(sequence):
        if index > 0:
            _append_bridge(parts_p, parts_r, parts_c, records, bridges[index - 1])
        stroke = strokes[sid]
        pts = stroke.pts[::-1] if flip else stroke.pts
        rad = stroke.radii[::-1] if flip else stroke.radii
        cusp = stroke.cusp[::-1] if flip else stroke.cusp
        parts_p.append(np.asarray(pts, np.float32))
        parts_r.append(np.asarray(rad, np.float32))
        parts_c.append(np.asarray(cusp, bool))
        for record in stroke.bridges:
            records.append(record)
    if closed and bridges:
        _append_bridge(parts_p, parts_r, parts_c, records, bridges[-1])
        parts_p.append(parts_p[0][:1])
        parts_r.append(parts_r[0][:1])
        parts_c.append(np.zeros(1, dtype=bool))
    return Stroke(
        np.vstack(parts_p).astype(np.float32),
        np.concatenate(parts_r).astype(np.float32),
        np.concatenate(parts_c).astype(bool),
        closed=closed,
        bridges=records,
    )


def _append_bridge(parts_p, parts_r, parts_c, records, match: dict) -> None:
    samples = match["samples"]
    radii = match["radii"]
    if not match.get("forward", True):
        samples = samples[::-1]
        radii = radii[::-1]
    if len(samples):
        parts_p.append(np.asarray(samples, np.float32))
        parts_r.append(np.asarray(radii, np.float32))
        parts_c.append(np.zeros(len(samples), dtype=bool))
    record = dict(match["record"])
    if not match.get("forward", True):
        record = {
            "p0": match["record"]["p1"],
            "h1": match["record"]["h2"],
            "h2": match["record"]["h1"],
            "p1": match["record"]["p0"],
            "kind": match["record"].get("kind", "gap"),
        }
    records.append(record)


def _snap_tees(
    strokes: list[Stroke], gap_max: float, oklab: np.ndarray | None = None, ink: np.ndarray | None = None
) -> int:
    reach = _TEE_REACH * gap_max
    if reach < 2.0:
        return 0
    probes = []
    for stroke in strokes:
        length = arc_length(stroke.pts) if len(stroke.pts) >= 2 else 0.0
        if len(stroke.pts) < 2 or length < 10.0:
            probes.append(None)
            continue
        samples = stroke.pts[::3]
        if len(samples) == 0 or float(np.hypot(*(samples[-1] - stroke.pts[-1]))) > 0.1:
            samples = np.vstack((samples, stroke.pts[-1])).astype(np.float32)
        probes.append({"pts": samples, "len": length})
    cell = max(reach, 4.0)
    buckets: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for index, probe in enumerate(probes):
        if probe is None:
            continue
        pts = probe["pts"]
        for k in range(len(pts)):
            key = (int(pts[k, 0] // cell), int(pts[k, 1] // cell))
            buckets.setdefault(key, []).append((index, k))
    count = 0
    for index, stroke in enumerate(strokes):
        if stroke.closed or probes[index] is None:
            continue
        for at_start in (True, False):
            origin = stroke.pts[0] if at_start else stroke.pts[-1]
            tangent = _outward(stroke.pts, at_start)
            hit = _first_hit(probes, buckets, cell, index, origin, tangent, reach, float(np.median(stroke.radii)))
            if hit is None:
                continue
            target, point, dist = hit
            if oklab is not None and _barrier(oklab, origin, point, 2.0 * float(np.median(stroke.radii)) + 2.0) is None:
                continue
            if ink is not None and dist > 4.0 and _ink_support(ink, origin, point) < _TEE_INK:
                continue
            _extend_to(stroke, at_start, origin, tangent, point, dist)
            _insert_on(strokes[target], point)
            count += 1
    return count


def _first_hit(probes, buckets, cell, owner, origin, tangent, reach, radius):
    best = None
    best_dist = reach
    lateral_max = max(1.7, 0.5 * radius)
    steps = max(1, int(reach / cell) + 1)
    seen: set[tuple[int, int]] = set()
    for step in range(steps + 1):
        pos = origin + tangent * (reach * step / steps)
        cx = int(pos[0] // cell)
        cy = int(pos[1] // cell)
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                for index, choice in buckets.get((cx + ox, cy + oy), ()):
                    if index == owner or (index, choice) in seen:
                        continue
                    seen.add((index, choice))
                    pts = probes[index]["pts"]
                    rough = pts[choice] - origin
                    rough_ahead = float(rough[0] * tangent[0] + rough[1] * tangent[1])
                    if rough_ahead < -3.5 or rough_ahead > best_dist + 3.5:
                        continue
                    if abs(float(rough[0] * tangent[1] - rough[1] * tangent[0])) > lateral_max + 0.14 * reach + 3.5:
                        continue
                    point = _ray_hit(origin, tangent, pts, choice)
                    if point is None:
                        point = pts[choice]
                    rel = point - origin
                    ahead = float(rel[0] * tangent[0] + rel[1] * tangent[1])
                    if ahead < 2.0 or ahead > reach or ahead >= best_dist:
                        continue
                    lateral = abs(float(rel[0] * tangent[1] - rel[1] * tangent[0]))
                    # 越远允许的横向偏差越大（约 ±8° 的锥），但始终是朝前方向。
                    if lateral > lateral_max + 0.14 * ahead:
                        continue
                    prev_i = max(0, choice - 1)
                    next_i = min(len(pts) - 1, choice + 1)
                    seg = pts[next_i] - pts[prev_i]
                    acute = angle_between(tangent, seg)
                    acute = min(acute, 180.0 - acute)
                    if acute <= 35.0:
                        continue
                    best_dist = ahead
                    best = (index, point.copy(), ahead)
    return best


def _ink_support(ink: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    """补线沿途软墨线强度的中位数：阶段一在缺口处常有低于二值化门槛的弱响应。"""
    dist = float(np.hypot(*(end - start)))
    count = max(3, int(dist))
    ts = np.linspace(0.0, 1.0, count + 2, dtype=np.float32)[1:-1, None]
    samples = (start[None, :] * (1.0 - ts) + end[None, :] * ts).astype(np.float32)
    return float(np.median(sample_bilinear(ink[..., None], samples)[:, 0]))


def _ray_hit(origin, tangent, pts, choice: int):
    """射线与探针折线在 choice 前后两段上的交点；没有就返回 None。"""
    best = None
    for k in (choice - 1, choice):
        if k < 0 or k + 1 >= len(pts):
            continue
        a = pts[k]
        b = pts[k + 1]
        seg = b - a
        denom = float(tangent[0] * seg[1] - tangent[1] * seg[0])
        if abs(denom) < 1e-6:
            continue
        rel = a - origin
        s = float(rel[0] * seg[1] - rel[1] * seg[0]) / denom
        u = float(rel[0] * tangent[1] - rel[1] * tangent[0]) / denom
        if s >= 0.0 and -0.05 <= u <= 1.05:
            if best is None or s < best[0]:
                best = (s, (a + seg * np.float32(np.clip(u, 0.0, 1.0))).astype(np.float32))
    return None if best is None else best[1]


def _extend_to(stroke: Stroke, at_start: bool, origin, tangent, point, dist: float) -> None:
    h1 = origin + tangent * (dist / 3.0)
    h2 = point - tangent * (dist / 3.0)
    samples = sample_cubic_polyline(origin, h1, h2, point, 1.15)
    radius = float(np.median(stroke.radii))
    extra_p = samples[1:-1]
    record = {
        "p0": [float(origin[0]), float(origin[1])],
        "h1": [float(h1[0]), float(h1[1])],
        "h2": [float(h2[0]), float(h2[1])],
        "p1": [float(point[0]), float(point[1])],
        "kind": "t",
    }
    if len(extra_p) == 0:
        extra_p = point.reshape(1, 2)
    else:
        extra_p = np.vstack((extra_p, point.reshape(1, 2)))
    extra_r = np.full(len(extra_p), radius, np.float32)
    extra_c = np.zeros(len(extra_p), dtype=bool)
    if at_start:
        stroke.pts = np.vstack((extra_p[::-1], stroke.pts)).astype(np.float32)
        stroke.radii = np.concatenate((extra_r[::-1], stroke.radii))
        stroke.cusp = np.concatenate((extra_c[::-1], stroke.cusp))
    else:
        stroke.pts = np.vstack((stroke.pts, extra_p)).astype(np.float32)
        stroke.radii = np.concatenate((stroke.radii, extra_r))
        stroke.cusp = np.concatenate((stroke.cusp, extra_c))
    stroke.bridges.append(record)


def _insert_on(stroke: Stroke, point: np.ndarray) -> None:
    pts = stroke.pts
    if len(pts) < 2:
        return
    nearest = float(np.min(np.hypot(pts[:, 0] - point[0], pts[:, 1] - point[1])))
    if nearest < 0.75:
        return
    ab = pts[1:] - pts[:-1]
    ap = point - pts[:-1]
    denom = np.maximum(np.sum(ab * ab, axis=1), 1e-8)
    t = np.clip(np.sum(ap * ab, axis=1) / denom, 0.0, 1.0)
    proj = pts[:-1] + t[:, None] * ab
    dist = np.linalg.norm(proj - point, axis=1)
    k = int(np.argmin(dist))
    if float(dist[k]) > 1.4:
        return
    snapped = proj[k].astype(np.float32)
    radius = np.float32((1.0 - t[k]) * stroke.radii[k] + t[k] * stroke.radii[k + 1])
    stroke.pts = np.insert(pts, k + 1, snapped, axis=0)
    stroke.radii = np.insert(stroke.radii, k + 1, radius)
    stroke.cusp = np.insert(stroke.cusp, k + 1, False)


def _feat(stroke: Stroke):
    length = arc_length(stroke.pts) if len(stroke.pts) >= 2 else 0.0
    if len(stroke.pts) < 4 or length < 12.0:
        return None
    step_index = max(1, len(stroke.pts) // 18)
    pts = stroke.pts[::step_index]
    rad = stroke.radii[::step_index]
    step = max(length / max(len(pts) - 1, 1), 1.0)
    if len(pts) < 4:
        return None
    tang = np.gradient(pts, axis=0)
    tang = tang / np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-6)
    return {
        "pts": pts,
        "rad": rad,
        "tang": tang.astype(np.float32),
        "bbox": (
            float(pts[:, 0].min()),
            float(pts[:, 1].min()),
            float(pts[:, 0].max()),
            float(pts[:, 1].max()),
        ),
        "length": length,
        "step": step,
    }


def _parallel_pair(fa, fb) -> bool:
    if fa is None or fb is None:
        return False
    if fa["bbox"][2] < fb["bbox"][0] - 8 or fb["bbox"][2] < fa["bbox"][0] - 8:
        return False
    if fa["bbox"][3] < fb["bbox"][1] - 8 or fb["bbox"][3] < fa["bbox"][1] - 8:
        return False
    dist = np.hypot(fa["pts"][:, None, 0] - fb["pts"][None, :, 0], fa["pts"][:, None, 1] - fb["pts"][None, :, 1])
    nearest = np.argmin(dist, axis=1)
    rows = np.arange(len(fa["pts"]))
    dists = dist[rows, nearest]
    close = dists <= 7.5
    if int(close.sum()) < 3:
        return False
    overlap = float(close.mean())
    shorter = min(fa["length"], fb["length"])
    overlap_ratio = float(close.sum() * fa["step"] / max(shorter, 1.0))
    if max(overlap, overlap_ratio) <= 0.55:
        return False
    median = float(np.median(dists[close]))
    if median < 1.5 or median > 7.5 or float(np.std(dists[close])) > 2.8:
        return False
    paired = fb["tang"][nearest]
    cos = np.clip(np.abs(np.sum(fa["tang"] * paired, axis=1)), 0.0, 1.0)
    ang = np.degrees(np.arccos(cos))
    return float(np.median(ang[close])) < 14.0


def _bright_core(fa, fb, stroke_a: Stroke, stroke_b: Stroke, oklab: np.ndarray) -> bool:
    count = min(16, len(fa["pts"]))
    pick = np.linspace(0, len(fa["pts"]) - 1, count).astype(np.int32)
    pa = fa["pts"][pick]
    dist = np.hypot(pa[:, None, 0] - fb["pts"][None, :, 0], pa[:, None, 1] - fb["pts"][None, :, 1])
    nearest = np.argmin(dist, axis=1)
    rows = np.arange(len(pa))
    gaps = dist[rows, nearest]
    keep = (gaps >= 1.5) & (gaps <= 7.5)
    if int(keep.sum()) < 3:
        return False
    pa = pa[keep]
    pb = fb["pts"][nearest[keep]]
    ra = fa["rad"][pick][keep]
    rb = fb["rad"][nearest[keep]]
    sep = pa - pb
    norm = np.maximum(np.hypot(sep[:, 0], sep[:, 1]), 1e-3)[:, None]
    sep = sep / norm
    mids = (pa + pb) * 0.5
    outs = np.vstack((pa + sep * (1.5 * ra + 2.6)[:, None], pb - sep * (1.5 * rb + 2.6)[:, None]))
    mid_l = sample_nearest(oklab, mids)[..., 0]
    out_l = sample_nearest(oklab, outs)[..., 0]
    return float(np.median(mid_l)) > float(np.median(out_l)) + 0.055


def _strength(stroke: Stroke, feat) -> float:
    return float(feat["length"]) * (0.45 + float(np.median(stroke.radii)))


def _assign_score(stroke: Stroke, oklab: np.ndarray) -> None:
    length = arc_length(stroke.pts)
    if len(stroke.pts) < 2 or length < 1.0:
        stroke.score = 0.0
        stroke.tier = "secondary"
        return
    step_index = max(1, len(stroke.pts) // 8)
    samples = stroke.pts[::step_index]
    rads = stroke.radii[::step_index]
    if len(samples) < 2:
        stroke.score = 0.15
        stroke.tier = "secondary"
        return
    tang = np.gradient(samples, axis=0)
    tang = tang / np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-6)
    normal = np.stack((-tang[:, 1], tang[:, 0]), axis=1)
    offset = (1.5 * rads + 3.0).astype(np.float32)
    left = sample_nearest(oklab, samples + normal * offset[:, None])
    right = sample_nearest(oklab, samples - normal * offset[:, None])
    delta = float(np.median(np.linalg.norm(left - right, axis=1)))
    span = float(np.hypot(np.ptp(samples[:, 0]), np.ptp(samples[:, 1])))
    score = (
        0.50 * float(np.clip(delta / 0.16, 0.0, 1.0))
        + 0.30 * float(np.clip(length / 90.0, 0.0, 1.0))
        + 0.20 * float(np.clip(span / 70.0, 0.0, 1.0))
    )
    stroke.score = float(np.clip(score, 0.0, 1.0))
    stroke.tier = "primary" if stroke.score >= _PRIMARY else "secondary"
