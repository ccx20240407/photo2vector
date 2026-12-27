"""形状整理（S-5）：圆的画圆（ovals.py）、直的画直、尖角留住、圆角相切（contour.py），理边不并块（redraw.neaten）。小合成图。"""

import math

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from stage3 import arcs as A
from stage3 import contour as C
from stage3 import ovals as O
from stage3 import redraw as G
from tests.test_contour_fit import _around, _fit, _points
from tests.test_redraw import _scene

W, H, K = 330, 200, 4


def _mask(draw, blur=2.0) -> np.ndarray:
    """按 4 倍大小画好再缩回来，磨掉一点（标签图的角总是被磨圆几个像素）。"""
    image = Image.new("L", (W * K, H * K))
    draw(ImageDraw.Draw(image))
    soft = np.asarray(image.resize((W, H), Image.BOX), np.float32) / 255.0
    return cv2.GaussianBlur(soft, (0, 0), blur) >= 0.5


def _disc(pen, x, y, a, b=None):
    b = b or a
    pen.ellipse([(x - a) * K, (y - b) * K, (x + a) * K, (y + b) * K], fill=255)


def _box(pen, x0, y0, x1, y1, radius=0):
    pen.rounded_rectangle([x0 * K, y0 * K, x1 * K, y1 * K], radius * K, fill=255)


def _joints(fit) -> list[float]:
    """闭合轮廓上每个接口的转折（度）。"""
    q, heads = np.array(fit["start"]), []
    for seg in fit["segs"]:
        p = np.array(seg["p"])
        a, b = (np.array(seg["h1"]), np.array(seg["h2"])) if seg["op"] == "C" else (p, q)
        heads.append((a - q, p - b))
        q = p
    turn = lambda u, v: abs((math.degrees(math.atan2(v[1], v[0]) - math.atan2(u[1], u[0])) + 180) % 360 - 180)
    return [turn(left[1], right[0]) for left, right in zip(heads, heads[1:] + heads[:1])]


def _shape(mask):
    pm, fitted, _jxy, info = _fit(mask.astype(np.int32), geo_ease=0.85)
    fit = max(_around(pm, fitted, 1), key=lambda item: len(_points(item)))
    raw = max((arc["pts"] for arc in pm["arcs"] if arc["left"] >= 0 and arc["right"] >= 0), key=len).astype(float)
    drawn = _points(fit)
    off = max(float(np.hypot(*(drawn - p).T).min()) for p in raw[::3])
    return fit, [seg["op"] for seg in fit["segs"]], _joints(fit), off, info


def test_capsule_has_straight_sides_and_round_ends():
    def draw(pen):
        _disc(pen, 80, 100, 30), _disc(pen, 250, 100, 30), pen.rectangle([80 * K, 70 * K, 250 * K, 130 * K], fill=255)

    _fit_, ops, joints, off, info = _shape(_mask(draw))
    assert ops.count("L") >= 2 and len(ops) <= 8
    assert max(joints) < 3.0, joints  # 直线和圆头切线相接，没有棱
    assert off < 3.5 and info["ellipse"] == 0  # 胶囊不是椭圆


def test_rounded_corners_are_tangent_and_sharp_ones_stay_sharp():
    _f, ops, joints, off, _i = _shape(_mask(lambda pen: _box(pen, 60, 50, 260, 150, 14)))
    assert ops.count("L") >= 4 and max(joints) < 3.0 and off < 3.5
    _f, ops, joints, _off, info = _shape(_mask(lambda pen: _box(pen, 60, 50, 260, 150, 3)))
    assert ops == ["L"] * 4 and min(joints) > 80.0 and info["ellipse"] == 0


def test_star_keeps_every_point():
    def draw(pen):
        pen.polygon([((160 + r * math.cos(a)) * K, (100 + r * math.sin(a)) * K)
                     for a, r in ((i * math.pi / 7 - 1.57, 85 if i % 2 == 0 else 40) for i in range(14))], fill=255)

    _f, ops, joints, off, _i = _shape(_mask(draw, 1.2))
    assert ops == ["L"] * 14 and min(joints) > 40.0 and off < 2.5


def test_cloud_keeps_its_bumps_and_flat_bottom():
    def draw(pen):
        _disc(pen, 90, 120, 24), _disc(pen, 145, 95, 38), _disc(pen, 215, 105, 32), pen.rectangle([90 * K, 100 * K, 215 * K, 144 * K], fill=255)

    fit, ops, joints, off, _i = _shape(_mask(draw))
    assert sum(j > 35.0 for j in joints) == 2, joints  # 两个凹口
    assert not any(12.0 < j < 35.0 for j in joints), joints  # 没有似折非折的
    assert "L" in ops
    bottom = [p for p in _points(fit) if 110 < p[0] < 195 and p[1] > 130]
    assert np.ptp([p[1] for p in bottom]) < 1.5


def _on(oval, pts):
    return float(oval.off(np.asarray(pts, float)).max())


def test_partly_hidden_ellipse_and_rim_of_several_colours():
    """盘子被方块挡住一段，里面分成三块颜色：露出来的边都落在真椭圆上，几截用的是同一个椭圆。"""
    yy, xx = np.mgrid[:H, :W]
    labels = np.zeros((H, W), np.int32)
    plate = ((xx - 160) / 110.0) ** 2 + ((yy - 100) / 62.0) ** 2 <= 1
    inner = ((xx - 160) / 88.0) ** 2 + ((yy - 100) / 45.0) ** 2 <= 1
    labels[plate] = 1
    labels[inner & (xx < 120)], labels[inner & (xx >= 120) & (yy < 104)], labels[inner & (xx >= 120) & (yy >= 104)] = 2, 3, 4
    labels[85:200, 200:225] = 5
    pm, fitted, _jxy, info = _fit(labels, geo_ease=0.85)
    outer, rim = O.Oval((160, 100), 110, 62, 0.0), O.Oval((160, 100), 88, 45, 0.0)
    seen = 0
    for arc, fit in zip(pm["arcs"], fitted):
        pair = {arc["left"], arc["right"]}
        true = outer if pair == {0, 1} else rim if 1 in pair and pair & {2, 3, 4} else None
        if true is None or len(arc["pts"]) < 12:
            continue
        seen += 1
        assert _on(true, _points(fit)) < 1.8, pair
        # 除了紧挨着方块的一小步，画的都是椭圆弧
        q, short = np.array(fit["start"]), 0.0
        for seg, kind in zip(fit["segs"], fit["kinds"]):
            short += float(np.hypot(*(np.array(seg["p"]) - q))) if kind != "ellipse" else 0.0
            q = np.array(seg["p"])
        assert short < 8.0, (pair, fit["kinds"])
    assert seen >= 4 and info["ellipse"] == 2 and info["unsafe"] == 0


def test_clothes_are_never_a_perfect_circle():
    """上衣再圆也不画成一个球；从外面那块看到的同一圈也不算。肩膀那样的一段弧照认。"""
    yy, xx = np.mgrid[:H, :W]
    ball = (np.hypot(xx - 160, yy - 100) <= 50).astype(np.int32)
    pm = A.planar_map(ball)
    pts = [arc["pts"].astype(np.float64) for arc in pm["arcs"]]
    tols, frame = [np.full(len(p), 2.0) for p in pts], [arc["left"] < 0 or arc["right"] < 0 for arc in pm["arcs"]]
    assert len(O.find(pm, pts, tols, frame)[0]) == 1
    assert not O.find(pm, pts, tols, frame, {1})[0]


@pytest.mark.parametrize("shape", [lambda pen: _box(pen, 100, 60, 180, 140), lambda pen: _box(pen, 60, 80, 260, 120, 8),
                                   lambda pen: pen.polygon([(80 * K, 150 * K), (250 * K, 150 * K), (160 * K, 40 * K)], fill=255)])
def test_polygons_are_not_mistaken_for_ellipses(shape):
    assert _shape(_mask(shape))[4]["ellipse"] == 0


def test_borders_without_a_real_edge_are_one_soft_stroke():
    """同一条折线边界：有真实边缘时折角留着；没有（天空的渐变）就是一笔弧线，没有直线也没有角。"""
    yy, xx = np.mgrid[:H, :W]
    labels = (yy > np.where(xx < 160, 60 + 0.42 * xx, 127 - 0.35 * (xx - 160))).astype(np.int32)
    for value, sharp in ((1.0, True), (0.0, False)):
        # 支持度由外面算好放进来，每条弧一份
        from stage3.arcs import planar_map

        support = [np.full(len(arc["pts"]), value) for arc in planar_map(labels)["arcs"]]
        pm, fitted, _jxy, _info = _fit(labels, geo_ease=0.85, support=support, tidy_boost=0.8)
        (fit,) = [f for a, f in zip(pm["arcs"], fitted) if {a["left"], a["right"]} == {0, 1}]
        joints = _joints(fit)[:-1]
        assert ("L" in [seg["op"] for seg in fit["segs"]]) == sharp
        assert (max(joints, default=0.0) > 30.0) == sharp, joints


class _Line:
    """只有 _graze 用得到的那几样。"""

    closed = False

    def __init__(self, pieces, nodes, ends, marks=None):
        self.pieces, self.nodes, self.ends, self.marks = pieces, nodes, ends, marks or {}

    def limit(self):
        return np.full(2, 5.0)


def test_shallow_meetings_end_tangent():
    """浅浅地斜着碰上穿过去的线：顺着它收尾，端点不动；陡的、又长又直的不动。"""
    lane = _Line([C._line((0, 0), (50, 0), 0, 5), C._line((50, 0), (100, 0), 5, 9)], {5: 0}, (8, 9), {5: 1})

    def meet(p1, h1):
        stop = _Line([C._cubic((50, 0), h1, (p1[0] - 8, p1[1] - 4), p1, 0, 9)], {}, (0, 7))
        C._graze([lane, stop], np.full(10, -1), set())
        return stop.pieces[0]

    shallow = meet((90, 30), (60, 4))
    assert abs(C._heading(shallow, True)[1]) < 1e-9 and tuple(shallow["p0"]) == (50, 0)
    steep = meet((60, 40), (52, 12))
    assert C._angle(C._heading(steep, True), np.array([1.0, 0.0])) > 60


def test_a_clash_only_tightens_the_stretch_around_it():
    P = np.stack([np.arange(400.0), np.zeros(400)], axis=1)
    chain = C._Chain(P, np.full(400, 5.0), [(3, False, 0, 180), (4, False, 180, 200), (5, False, 200, 399)], {180: 1, 200: 2}, (0, 9),
                     0.8, np.zeros(400, np.int32))
    chain.tighten(4, True)
    assert (chain.limit()[:160] == 4.0).all() and (chain.limit()[220:] == 4.0).all() and (chain.limit()[182:198] == 2.0).all()
    assert (chain.mark[182:198] == -1).all() and (chain.mark[:160] == 0).all()


def test_neaten_moves_borders_but_keeps_blocks_and_colours():
    """一样东西的受光和暗部，交界毛糙又没有真实边缘；东西和背景之间夹着一像素宽的过渡色带。
    理边之后：色带没了，交界变短，外轮廓不动，块和颜色一样不少。"""
    rng = np.random.default_rng(4)
    labels = np.zeros((160, 220), np.int32)
    labels[30:130, 40:180] = 1
    edge = 105 + np.round(5 * np.sin(np.arange(100) / 2.7) + rng.normal(0, 2.0, 100)).astype(int)
    for row in range(100):
        labels[30 + row, edge[row] : 180] = 2
    labels[29, 40:180], labels[130, 40:180] = 3, 3
    colors = [(0.90, 0.0, 0.02), (0.52, 0.09, 0.05), (0.47, 0.085, 0.045), (0.70, 0.046, 0.033)]
    part, lab = _scene(labels, colors, noise=0.004)
    # 明暗的交界在照片里是渐变，不是边
    ramp = np.clip((np.arange(220) - 60) / 100.0, 0, 1)[None, :, None]
    inside = (labels == 1) | (labels == 2)
    lab[inside] = (np.array(colors[1]) * (1 - ramp) + np.array(colors[2]) * ramp).repeat(160, axis=0)[inside]
    before = part["labels"].copy()
    params = {"gen_level": 0.0, "gen_neat": 1}
    out = G.neaten(part, part, part, lab, params)
    assert (part["labels"] == before).all() and out["hex"] == part["hex"]
    left = np.bincount(out["labels"].ravel(), minlength=4)
    assert left[3] == 0 and left[0] > 0 and min(left[1], left[2]) > 0.8 * min(np.bincount(before.ravel())[1:3])
    length = lambda l: int((((l[:, 1:] == 1) & (l[:, :-1] == 2)) | ((l[:, 1:] == 2) & (l[:, :-1] == 1))).sum()
                          + (((l[1:] == 1) & (l[:-1] == 2)) | ((l[1:] == 2) & (l[:-1] == 1))).sum())
    assert length(out["labels"]) < 0.8 * length(before)
    thing = (out["labels"] == 1) | (out["labels"] == 2)
    assert thing[32:128, 42:178].all() and not thing[:26].any() and not thing[:, :38].any()
    assert G.neaten(part, part, part, lab, {"gen_neat": 0}) is part


def test_a_deep_notch_is_not_smoothed_over():
    """圆盘上缺一个小口：浅的顺着圆画过去，深的要留住。"""
    yy, xx = np.mgrid[:H, :W]
    disc = np.hypot(xx - 160, yy - 100) <= 70
    for deep, kept in ((2, False), (9, True)):
        labels = (disc & ~((np.abs(yy - 100) <= 5) & (xx > 230 - deep))).astype(np.int32)
        pm, fitted, _jxy, _info = _fit(labels, geo_ease=0.85)
        drawn = _points(max(_around(pm, fitted, 1), key=lambda item: len(_points(item))))
        reach = drawn[np.abs(drawn[:, 1] - 100) < 2.5]
        assert (reach[reach[:, 0] > 160][:, 0].min() < 226.0) == kept


def test_outlines_hug_the_labels_next_to_a_focus_seam():
    """重点区域：全图和局部各画各的，越靠近接缝越要贴着边界，两边的线才对得上。"""
    from stage3 import focus

    rng = np.random.default_rng(2)
    yy, xx = np.mgrid[:H, :W]
    edge = 100 + 3.5 * np.sin(np.arange(W) / 9.0) + rng.normal(0, 0.4, W)
    labels = (yy > edge[None, :]).astype(np.int32)
    inside = np.zeros((H, W), bool)
    inside[60:140, 200:280] = True
    seam = focus._from_seam(inside)
    assert seam[100, 199] == seam[100, 200] == 1 and seam[100, 150] > 45 and seam[100, 240] > 35

    def miss(**extra):
        pm, fitted, _jxy, _info = _fit(labels, geo_ease=0.85, **extra)
        (fit,) = [f for a, f in zip(pm["arcs"], fitted) if {a["left"], a["right"]} == {0, 1}]
        drawn = _points(fit)
        raw = next(a["pts"] for a in pm["arcs"] if {a["left"], a["right"]} == {0, 1}).astype(float)
        off = np.array([np.hypot(*(drawn - p).T).min() for p in raw])
        near = np.abs(raw[:, 0] - 200) < 5
        return off[near].max(), off[np.abs(raw[:, 0] - 100) < 60].max()

    loose, tight = miss(), miss(seam=seam)
    assert tight[0] < 1.6 < tight[1]  # 接缝旁贴着走，远处照样概括
    assert tight[0] <= loose[0] + 1e-6


def test_firm_smoothing_files_burrs_without_shrinking_long_curves():
    """理边用的高阶核：长椭圆保持原来的长短，边上的毛刺照样磨掉。普通高斯核会把它揉圆。"""
    from stage3.tidy import _mbo

    yy, xx = np.mgrid[:220, :320]
    true = ((xx - 160) / 120.0) ** 2 + ((yy - 110) / 45.0) ** 2 <= 1
    rough = true.copy()
    rough[60:70:3, 100:220:7] ^= True
    for k in range(8):
        rough[148 + (k % 3) : 156, 90 + 18 * k : 94 + 18 * k] = True
    free = np.ones(true.shape, bool)
    out = {firm: _mbo(rough.astype(np.int32), free, 9.0, 2, None, None, 0.5, 1.5, firm).astype(bool) for firm in (False, True)}
    miss = {firm: int((got ^ true).sum()) for firm, got in out.items()}
    long = {firm: int(np.ptp(np.flatnonzero(got.any(axis=0)))) for firm, got in out.items()}
    assert miss[True] < 0.7 * miss[False]
    assert long[False] < long[True] and long[True] > 234
    edge = np.flatnonzero(out[True][:, 160])  # 毛刺磨掉了：上下边回到椭圆上
    assert abs(int(edge[0]) - 65) <= 2 and abs(int(edge[-1]) - 155) <= 2


def test_neaten_leaves_a_smooth_low_contrast_shape_alone():
    yy, xx = np.mgrid[:200, :300]
    oval = (((xx - 150) / 100.0) ** 2 + ((yy - 100) / 42.0) ** 2 <= 1).astype(np.int32)
    part, lab = _scene(oval, [(0.56, 0.02, 0.0), (0.56, 0.052, -0.018)], noise=0.02)
    out = G.neaten(part, part, part, lab, {"gen_neat": 1})["labels"]
    assert (out != oval).sum() < 0.015 * oval.sum()


def test_curve_handles_are_never_vanishingly_short():
    """手柄极短的曲线名义上相切，看上去仍是折角：给定切线的一头至少有圆弧该有的一半长。"""
    t0, t1 = np.array([0.0, -1.0]), np.array([0.0, 1.0])
    piece = C._fair(C._cubic((0, 0), (0, -0.5), (30, -0.5), (30, 0), 0, 40), t0, t1)
    assert np.allclose(piece["h1"], [0, -10]) and np.allclose(piece["h2"], [30, -10])  # 半圆该有 20
    kept = C._fair(C._cubic((0, 0), (0, -18), (30, -18), (30, 0), 0, 40), t0, t1)
    assert np.allclose(kept["h1"], [0, -18]) and np.allclose(kept["h2"], [30, -18])
    free = C._fair(C._cubic((0, 0), (0, -0.5), (30, -0.5), (30, 0), 0, 40), None, None)
    assert np.allclose(free["h1"], [0, -0.5])


def test_blunt_ray_ends_in_one_round_stroke():
    """圆头的星芒（标签图里头部被切成方头）：两条直边之间一笔画完，和两边都相切。"""
    labels = np.zeros((H, W), np.int32)
    cv2.fillPoly(labels, [np.array([[300, 60], [300, 140], [60, 110], [56, 106], [56, 92], [60, 88]])], 1)
    labels[:, 299:] = 1
    pm, fitted, _jxy, _info = _fit(labels, geo_ease=0.85)
    (fit,) = [f for a, f in zip(pm["arcs"], fitted) if {a["left"], a["right"]} == {0, 1}]
    points = _points(fit)
    tip = points[points[:, 0] < 72]
    assert tip[:, 0].min() < 60 and len(tip)
    q, inner = np.array(fit["start"]), []
    for seg in fit["segs"]:
        p = np.array(seg["p"])
        if seg["op"] == "C" and min(q[0], p[0]) < 72:
            inner.append((q, np.array(seg["h1"]), np.array(seg["h2"]), p))
        q = p
    assert len(inner) == 1
    a, b, c, d = inner[0]
    assert min(np.hypot(*(b - a)), np.hypot(*(c - d))) > 0.16 * np.hypot(*(d - a))


def test_a_highlight_with_a_small_bump_becomes_a_plain_ellipse():
    yy, xx = np.mgrid[:H, :W]
    blob = ((xx - 160) / 30.0) ** 2 + ((yy - 100) / 19.0) ** 2 <= 1
    blob |= np.hypot(xx - 183, yy - 89) <= 5.5
    pm, fitted, _jxy, info = _fit(blob.astype(np.int32), geo_ease=0.85)
    fit = max(_around(pm, fitted, 1), key=lambda item: len(_points(item)))
    assert info["ellipse"] == 1 and set(fit["kinds"]) == {"ellipse"} and len(fit["segs"]) == 4


def _bends(fit) -> int:
    """画出来的一条边来回拐了几次（不到 6° 的弯看不出来，不算）。"""
    ways = np.diff(_points(fit)[::4], axis=0)
    turn = np.degrees((np.diff(np.arctan2(ways[:, 1], ways[:, 0])) + math.pi) % (2 * math.pi) - math.pi)
    turn = turn[np.abs(turn) > 0.05]
    lobes = np.array([part.sum() for part in np.split(turn, np.flatnonzero(np.diff(turn > 0)) + 1)])
    return int(np.count_nonzero(np.diff(lobes[np.abs(lobes) >= 6.0] > 0)))


def _hill(ripple: float) -> np.ndarray:
    """横穿画面的一道缓坡，边上带着浅浅的波纹（照片里的头发、衣褶）。"""
    x = np.arange(W)
    edge = 125 - 0.0021 * (x - 60) * (300 - x) + ripple * np.sin(2 * np.pi * x / 47.0) + 0.5 * ripple * np.sin(2 * np.pi * x / 29.0 + 1.0)
    return (np.mgrid[:H, :W][0] >= edge[None]).astype(np.int32)


def test_shallow_ripples_within_the_tolerance_are_drawn_as_one_sweep(monkeypatch):
    """同样在容差之内，一道顺的弧比几道浅浅的波浪干净；真的大起伏照画。"""

    def drawn(labels):
        pm, fitted, _jxy, _info = _fit(labels, geo_ease=0.85)
        (fit,) = [f for a, f in zip(pm["arcs"], fitted) if {a["left"], a["right"]} == {0, 1}]
        return fit

    fit = drawn(_hill(2.5))
    points, edge = _points(fit), np.argmax(_hill(2.5), axis=0)
    off = np.abs(points[:, 1] - np.interp(points[:, 0], np.arange(W) + 0.5, edge))
    assert _bends(fit) == 0 and off.max() < 6.0
    # 只留贴得最紧的一档，就会跟着波纹走
    with monkeypatch.context() as patch:
        patch.setattr(C, "_LEVELS", C._LEVELS[:1])
        assert _bends(drawn(_hill(2.5))) > 5
    assert _bends(drawn(_hill(12.0))) > 10


def test_waves_count_changes_of_direction_only():
    def waves(*pieces):
        return C._waves(C._bends(list(pieces)))

    arch = C._cubic((0, 0), (10, -20), (40, -20), (50, 0), 0, 50)
    snake = C._cubic((0, 0), (20, -30), (30, 30), (50, 0), 0, 50)
    line = C._line((50, 0), (80, 0), 50, 80)
    assert waves() == waves(line) == waves(arch) == 0
    assert waves(snake) == 1
    assert waves(arch, C._cubic((50, 0), (60, 20), (90, 20), (100, 0), 50, 100)) == 1
    # 看不出来的一点点弯不算
    assert waves(C._cubic((0, 0), (20, -0.4), (30, 0.4), (50, 0), 0, 50)) == 0


def test_smoothing_waves_away_never_loses_a_real_notch():
    """波纹可以抹掉，波纹中间的一道深缺口不行。"""
    x = np.arange(W)
    edge = np.argmax(_hill(2.5), axis=0).astype(float)
    edge[np.abs(x - 170) <= 6] += 11
    labels = (np.mgrid[:H, :W][0] >= edge[None]).astype(np.int32)
    pm, fitted, _jxy, _info = _fit(labels, geo_ease=0.85)
    (fit,) = [f for a, f in zip(pm["arcs"], fitted) if {a["left"], a["right"]} == {0, 1}]
    points = _points(fit)
    around = np.median(edge[(np.abs(x - 170) > 10) & (np.abs(x - 170) < 26)])
    assert points[np.abs(points[:, 0] - 170) < 4][:, 1].max() > around + 6.0
