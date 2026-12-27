"""共享边界弧：平面图拓扑、交汇点一致、弧拼轮廓、叠纸性质，以及 paperstack 两个旧缺陷在弧几何下的对应情形。"""

import re

import cv2
import numpy as np

from stage3 import arcs as A
from stage3 import paperstack as ps

GROUND = (255, 0, 255)


def _partition(labels: np.ndarray, colors: list[str], saliency=None, chroma=None) -> dict:
    count = len(colors)
    area = np.bincount(labels.ravel(), minlength=count).astype(np.float64)
    return {
        "labels": labels.astype(np.int32),
        "area": area,
        "saliency": np.asarray(saliency if saliency is not None else [0.0] * count, np.float32),
        "chroma": np.asarray(chroma if chroma is not None else [0.0] * count, np.float32),
        "hex": colors,
    }


def _render(shapes, size, skip=None):
    """按 z 序把色块画到品红底上（奇偶填充，洞留空）。"""
    width, height = size
    canvas = np.zeros((height, width, 3), np.uint8)
    canvas[:] = GROUND
    for shape in sorted(shapes, key=lambda item: item["z"]):
        if skip is not None and shape["id"] == skip:
            continue
        color = ps._hex_rgb(shape["fill"]).tolist()
        cnts = [np.round(poly * 8).astype(np.int32).reshape(-1, 1, 2) for poly in ps._polygons(shape["commands"], 0.25)]
        cv2.fillPoly(canvas, cnts, color, lineType=cv2.LINE_8, shift=3)
    return canvas


def _pair_arcs(pm, a, b):
    return [arc for arc in pm["arcs"] if {arc["left"], arc["right"]} == {a, b}]


def test_two_regions_side_by_side_share_one_arc():
    labels = np.zeros((20, 30), np.int32)
    labels[:, 12:] = 1
    pm = A.planar_map(labels)
    shared = _pair_arcs(pm, 0, 1)
    assert len(shared) == 1
    arc = shared[0]
    assert not arc["closed"]
    xs = set(arc["pts"][:, 0].tolist())
    assert xs == {12.0}
    # 两侧色块都用这同一条弧：左右两个区域的轮廓环里各出现一次，方向相反
    uses = []
    for region in (0, 1):
        inside = np.zeros(2, bool)
        inside[region] = True
        for cycle in A.outline_cycles(pm, inside):
            uses.extend(item for item in cycle if item[0] == arc["id"])
    assert sorted(rev for _id, rev in uses) == [False, True]


def test_region_inside_another_gives_one_closed_arc():
    labels = np.zeros((30, 30), np.int32)
    labels[10:20, 8:22] = 1
    pm = A.planar_map(labels)
    inner = _pair_arcs(pm, 0, 1)
    assert len(inner) == 1
    assert inner[0]["closed"] and inner[0]["start"] < 0
    assert np.array_equal(inner[0]["pts"][0], inner[0]["pts"][-1])
    # 内部没有交汇点，只有画布四角
    assert len(pm["junctions"]) == 4


def test_three_regions_meet_at_one_junction():
    labels = np.zeros((30, 30), np.int32)
    labels[:15, 15:] = 1
    labels[15:, :] = 2
    shapes, _ground, _stats, arcs = A.build_shapes(_partition(labels, ["#101010", "#808080", "#f0f0f0"]), 2.8, (30, 30))
    inner = [j for j in arcs["junctions"] if 0 < j["p"][0] < 30 and 0 < j["p"][1] < 30]
    assert len(inner) == 1
    junction = inner[0]
    assert junction["p"] == [15.0, 15.0]
    incident = [arcs["arcs"][i] for i in junction["arcs"]]
    assert len(incident) == 3
    for arc in incident:
        pts = [arc["commands"][0]["p"], arc["commands"][-1]["p"]]
        assert junction["p"] in pts  # 三条弧逐位落在同一点


def test_junctions_consistent_on_irregular_map():
    rng = np.random.default_rng(3)
    small = rng.integers(0, 6, (6, 8))
    labels = cv2.resize(small.astype(np.uint8), (80, 60), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    labels = cv2.medianBlur(labels.astype(np.uint8), 5).astype(np.int32)
    _, labels = np.unique(labels, return_inverse=True)
    labels = labels.reshape(60, 80)
    count = int(labels.max()) + 1
    colors = [f"#{(37 * i) % 256:02x}{(91 * i) % 256:02x}{(53 * i) % 256:02x}" for i in range(count)]
    _shapes, _g, _s, arcs = A.build_shapes(_partition(labels, colors), 2.8, (96, 72))
    for junction in arcs["junctions"]:
        for arc_id in junction["arcs"]:
            arc = arcs["arcs"][arc_id]
            ends = []
            if arc["start"] == junction["id"]:
                ends.append(arc["commands"][0]["p"])
            if arc["end"] == junction["id"]:
                ends.append(arc["commands"][-1]["p"])
            assert ends and all(p == junction["p"] for p in ends)


def test_outlines_from_arcs_reproduce_region_areas():
    labels = np.zeros((40, 50), np.int32)
    cv2.circle(labels, (18, 20), 11, 1, -1)
    labels[5:15, 32:46] = 2
    cv2.ellipse(labels, (36, 30), (9, 6), 20, 0, 360, 3, -1)
    pm = A.planar_map(labels)
    for region in range(4):
        inside = np.zeros(4, bool)
        inside[region] = True
        cycles = A.outline_cycles(pm, inside)
        area = -sum(A.cycle_area(pm, cycle) for cycle in cycles)
        assert area == float((labels == region).sum())  # 裂缝坐标下精确相等
    # 拟合后的几何（独立渲染器 resvg）：每个区域的可见面积与像素面积之差不超过半个像素宽的周长带
    from metrics import render

    colors = [(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)]
    shapes, ground, _s, _a = A.build_shapes(_partition(labels, ["#000000", "#ff0000", "#00ff00", "#0000ff"]), 2.8, (50, 40))
    rgb = render.render(ps.assemble(shapes, [], {"line_color_mode": "none"}, (50, 40), ground), (50, 40)).astype(np.float32)
    dist = np.stack([np.abs(rgb - np.array(c, np.float32)).sum(axis=2) for c in colors], axis=-1)
    nearest = np.argmin(dist, axis=-1)
    for region in range(4):
        want = int((labels == region).sum())
        perimeter = int((cv2.morphologyEx((labels == region).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0).sum())
        assert abs(int((nearest == region).sum()) - want) <= 0.5 * perimeter


def _layered():
    """底色 0 上一个大前景块 1，1 的旁边压着一个更高层的 2（不是 1 的子区域）。"""
    labels = np.zeros((60, 80), np.int32)
    labels[10:50, 10:45] = 1
    labels[20:40, 45:70] = 2
    colors = ["#202020", "#d0a070", "#3060c0"]
    return labels, _partition(labels, colors, saliency=[0.0, 0.9, 0.9], chroma=[0.0, 0.05, 0.2])


def test_no_canvas_between_abutting_shapes():
    labels, part = _layered()
    shapes, ground, _s, _a = A.build_shapes(part, 2.8, (80, 60))
    svg = ps.assemble(shapes, [], {"line_color_mode": "none"}, (80, 60), "#ff00ff")
    canvas = _render(shapes, (80, 60))
    assert not np.all(canvas == GROUND, axis=2).any()
    assert 'id="canvas-ground"' in svg


def test_removing_top_shape_reveals_lower_shape_not_ground():
    labels, part = _layered()
    shapes, _g, _s, _a = A.build_shapes(part, 2.8, (80, 60))
    top = max(shapes, key=lambda item: item["z"])
    canvas = _render(shapes, (80, 60), skip=top["id"])
    region = labels == top["region"]
    inner = cv2.erode(region.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    assert not np.all(canvas[inner] == GROUND, axis=1).any()


def test_square_gives_four_straight_sides_and_corners():
    labels = np.zeros((40, 40), np.int32)
    labels[10:30, 10:30] = 1
    shapes, _g, _s, arcs = A.build_shapes(_partition(labels, ["#000000", "#ffffff"]), 2.8, (40, 40))
    loop = [arc for arc in arcs["arcs"] if arc["closed"]][0]
    ops = [cmd["op"] for cmd in loop["commands"]]
    assert ops.count("L") == 4 and "C" not in ops
    assert loop["corners"] == 4
    pts = {tuple(cmd["p"]) for cmd in loop["commands"] if "p" in cmd}
    assert pts == {(10.0, 10.0), (30.0, 10.0), (30.0, 30.0), (10.0, 30.0)}
    square = [shape for shape in shapes if shape["region"] == 1][0]
    assert len(square["anchors"]) == 4
    assert all(anchor["kind"] == "cusp" for anchor in square["anchors"])


# ---------- paperstack 两个旧缺陷在弧几何下的对应情形 ----------

BG, RING, B, C = 0, 1, 2, 3


def _ring_partition():
    labels = np.full((48, 48), BG, np.int32)
    labels[8:40, 8:40] = RING
    labels[16:32, 16:24] = B
    labels[16:32, 24:32] = C
    colors = ["#202020", "#e0e0e0", "#ff0000", "#00ff00"]
    return _partition(labels, colors, saliency=[0.0, 0.9, 0.0, 0.0], chroma=[0.0, 0.0, 0.2, 0.2])


def test_arcs_enclosed_regions_survive_later_drawn_encloser():
    shapes, ground, _s, _a = A.build_shapes(_ring_partition(), 2.8, (48, 48))
    canvas, _cover = ps.rasterize(shapes, [], (48, 48), ground, draw_strokes=False)
    assert tuple(canvas[24, 20]) == (255, 0, 0)
    assert tuple(canvas[24, 28]) == (0, 255, 0)
    assert tuple(canvas[12, 12]) == (224, 224, 224)


def test_arcs_rectangle_keeps_all_corners():
    labels = np.zeros((30, 50), np.int32)
    labels[0:21, 0:41] = 1
    shapes, _g, _s, _a = A.build_shapes(_partition(labels, ["#000000", "#ffffff"]), 2.8, (50, 30))
    # 两块里画在上面的那块，它的轮廓上必须有这个唯一不在画布边上的真实拐角
    upper = max(shapes, key=lambda item: item["z"])
    corners = {tuple(cmd["p"]) for cmd in upper["commands"] if "p" in cmd}
    assert (41.0, 21.0) in corners
    canvas = _render(shapes, (50, 30))
    white = np.all(canvas == 255, axis=2)
    assert white[19:21, 39:41].all() and not white[21:23, 41:43].any()
    assert int(white.sum()) >= 0.995 * int((labels == 1).sum())


def test_stack_mode_unchanged_and_arcs_exposed():
    import stage3

    assert stage3.DEFAULTS["geometry_mode"] == "arcs"
    assert stage3.parse_params({"geometry_mode": "stack"})["geometry_mode"] == "stack"
    assert stage3.parse_params({"geometry_mode": "bogus"})["geometry_mode"] == "arcs"
    svg = ps.assemble([], [], {"line_color_mode": "none"}, (10, 10), "#ffffff")
    assert re.search(r'id="canvas-ground"', svg)


def test_hole_inside_upper_shapes_is_not_painted_when_the_outline_is_tucked():
    """低层区域的洞整个开在上层里面时，轮廓只在上层底下垫一条边，洞就落在轮廓外面：不许再按奇偶规则填上它的颜色。"""
    from stage3.tidy import drawn_labels

    labels = np.zeros((160, 220), np.int32)
    labels[50:110, 20:70] = 1  # 左边一块：圈的上半、下半都挨着它
    labels[45:80, 70:170] = 2  # 圈的上半、下半，都排在它上面
    labels[80:115, 70:170] = 3
    labels[53:107, 78:162] = 4  # 圈里面：比左边一块大，排在它下面
    part = _partition(labels, ["#ffffff", "#c02020", "#202020", "#404040", "#20a040"])
    shapes, *_ = A.build_shapes(part, 1.5, (220, 160), {"geo_scale": 0.0})
    z = {shape["region"]: shape["z"] for shape in shapes}
    assert z[4] < z[1] < min(z[2], z[3])  # 前提：圈里面的在下，圈在上
    drawn = drawn_labels(shapes, labels.shape, (220, 160))
    assert not ((labels == 4) & (drawn == 1)).any()
    assert (drawn == labels).mean() > 0.98


def _neck_in_a_collar():
    """外套（1）围着脖子（2）和领口里的黑衣服（3），上面是脸（4）：脖子四周都压着更高的层，只有朝黑衣服的一面露着。"""
    labels = np.zeros((160, 200), np.int32)
    labels[50:, 20:180] = 1
    turn = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    wavy = 1 + 0.22 * np.sin(7 * turn)  # 花边的领口：绕着它走要很多笔
    cv2.fillPoly(labels, [np.stack([100 + 30 * wavy * np.cos(turn), 116 + 34 * wavy * np.sin(turn)], axis=1).round().astype(np.int32)], 3)
    labels[60:98, 76:125] = 2
    cv2.ellipse(labels, (100, 40), (34, 30), 0, 0, 360, 4, -1)
    return labels


COLLAR = ["#a0c0e0", "#203040", "#d0a090", "#101010", "#e0b0a0"]


def _collar_shapes(labels):
    part = {**_partition(labels, COLLAR), "thing": np.array([0, 3, 2, 1, 4])}  # 从最远到最近：墙、黑衣服、脖子、外套、脸
    return A.build_shapes(part, 2.0, (200, 160))[0]


def test_the_only_open_side_of_a_shape_may_lie_in_a_hole(monkeypatch):
    """脖子不许盖住领口里的黑衣服，自己也不许空着：叠完露出来的每一块都是它自己。"""
    labels = _neck_in_a_collar()
    want = np.array([ps._hex_rgb(color) for color in COLLAR])[labels]
    edge = np.zeros(labels.shape, np.uint8)
    edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    edge[1:] |= labels[1:] != labels[:-1]
    deep = cv2.distanceTransform(1 - edge, cv2.DIST_L2, 5) > 5
    wrong = lambda shapes: int(((_render(shapes, (200, 160)) != want).any(axis=2) & deep).sum())
    assert wrong(_collar_shapes(labels)) == 0
    monkeypatch.setattr(A, "_mend", lambda *_args: 0)
    assert wrong(_collar_shapes(labels)) > 500  # 不核对的话，黑衣服整块被盖住


def test_mending_touches_nothing_when_nothing_is_wrong():
    labels = _neck_in_a_collar()
    shapes = _collar_shapes(labels)
    before = [dict(shape) for shape in shapes]
    pm = A.planar_map(labels)
    fitted = [A.fit_arc(arc, 2.0, (1.0, 1.0), {**A.ARC_DEFAULTS, **A.REG_DEFAULTS}) for arc in pm["arcs"]]
    assert A._mend(shapes, pm, labels, fitted, (1.0, 1.0)) == 0 and shapes == before
    # 故意把黑衣服画没了：露出后面的墙，补回来
    bib = next(shape for shape in shapes if shape["region"] == 3)
    bib["commands"] = [{"op": "M", "p": [0, 0]}, {"op": "L", "p": [1, 0]}, {"op": "L", "p": [0, 1]}, {"op": "Z"}]
    A._mend(shapes, pm, labels, fitted, (1.0, 1.0))
    assert (_render(shapes, (200, 160))[130, 100] == ps._hex_rgb(COLLAR[3])).all()
