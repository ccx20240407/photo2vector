"""描线（D-4）：轮廓线取共享弧，材质边画、阴影边不画；阶段二笔画只留内部特征线；弧穿过交汇点接成长路径。"""

import math

import numpy as np

from stage3 import arcs as A
from stage3 import outline as O
from stage3 import parse_params
from stage3.edge_routing import _flatten

SIZE = (60, 40)  # 显示尺寸 = 工作尺寸


def _partition(labels, kinds, materials, pairs, colors=None):
    count = len(kinds)
    area = np.bincount(labels.ravel(), minlength=count).astype(np.float64)
    colors = colors or ["#202020", "#e0e0e0", "#808080"][:count]
    extraction = {
        "regions": [{"id": i, "kind": kinds[i], "material": materials[i]} for i in range(count)],
        "boundaries": [{"a": a, "b": b, "type": t} for (a, b), t in pairs.items()],
    }
    return {
        "labels": labels.astype(np.int32),
        "area": area,
        "saliency": np.full(count, 0.8, np.float32),
        "chroma": np.zeros(count, np.float32),
        "hex": colors,
        "fill": np.zeros((count, 3), np.float32),
        "extraction": extraction,
    }


def _lab_from(labels, lights):
    lab = np.zeros(labels.shape + (3,), np.float32)
    lab[..., 0] = np.asarray(lights, np.float32)[labels]
    return lab


def _run(partition, lab, kept=(), size=SIZE, **params):
    _shapes, _ground, _stats, arc_data = A.build_shapes(partition, 1.0, size)
    user = parse_params({"line_mode": "outline", **params})
    sal = np.full(partition["labels"].shape, 0.8, np.float32)
    return O.build(arc_data, partition, [], list(kept), lab, sal, user, size)


def _stroke(points, closed=False):
    cmds = [{"op": "M", "p": list(map(float, points[0]))}] + [{"op": "L", "p": list(map(float, p))} for p in points[1:]]
    return {"commands": cmds, "closed": closed, "s_mean": 0.8}


def _two_materials():
    labels = np.zeros((SIZE[1], SIZE[0]), np.int32)
    labels[:, 30:] = 1
    part = _partition(labels, ["material", "material"], [0, 1], {(0, 1): "material"})
    return labels, part, _lab_from(labels, [0.2, 0.9])


def test_two_materials_get_one_line_on_their_arc():
    _labels, part, lab = _two_materials()
    strokes, stats = _run(part, lab)
    primary = [s for s in strokes if s["paint_tier"] == "primary"]
    assert len(primary) == 1
    pts = _flatten(primary[0]["commands"], 1.0)
    assert np.allclose(pts[:, 0], 30.0, atol=0.6)
    assert pts[:, 1].min() <= 0.5 and pts[:, 1].max() >= SIZE[1] - 0.5
    assert stats["material_lined_share"] == 1.0


def test_material_and_its_shade_part_get_no_line():
    labels = np.zeros((SIZE[1], SIZE[0]), np.int32)
    labels[:, 30:] = 1
    part = _partition(labels, ["material", "shade"], [0, 0], {(0, 1): "shadow"})
    strokes, stats = _run(part, _lab_from(labels, [0.9, 0.5]))
    assert not [s for s in strokes if s["paint_tier"] == "primary"]
    assert stats["shadow_lined_share"] == 0.0


def test_stroke_on_arc_is_not_drawn_twice_and_interior_stroke_is_kept():
    _labels, part, lab = _two_materials()
    on_arc = _stroke([(30.5, 2.0), (30.5, 38.0)])
    inside = _stroke([(5.0, 10.0), (20.0, 12.0), (22.0, 28.0)])
    strokes, stats = _run(part, lab, [on_arc, inside])
    secondary = [s for s in strokes if s["paint_tier"] == "secondary"]
    assert len(secondary) == 1
    assert np.allclose(_flatten(secondary[0]["commands"], 1.0)[0], [5.0, 10.0])
    assert stats["interior"]["duplicate"] == 1 and stats["interior"]["kept"] == 1


def test_stroke_on_shadow_boundary_is_dropped():
    labels = np.zeros((SIZE[1], SIZE[0]), np.int32)
    labels[:, 30:] = 1
    part = _partition(labels, ["material", "shade"], [0, 0], {(0, 1): "shadow"})
    strokes, stats = _run(part, _lab_from(labels, [0.9, 0.5]), [_stroke([(30.0, 2.0), (30.0, 38.0)])])
    assert not strokes
    assert stats["interior"]["shadow"] == 1


def test_arcs_through_a_junction_chain_into_one_path():
    # 左边背景，右边上下两块是同一材质的亮部和阴影：竖直的材质边穿过 T 形交汇点，应是一条路径
    labels = np.zeros((SIZE[1], SIZE[0]), np.int32)
    labels[:20, 30:] = 1
    labels[20:, 30:] = 2
    part = _partition(labels, ["material", "material", "shade"], [0, 1, 1],
                      {(0, 1): "material", (0, 2): "material", (1, 2): "shadow"})
    strokes, stats = _run(part, _lab_from(labels, [0.15, 0.9, 0.6]))
    primary = [s for s in strokes if s["paint_tier"] == "primary"]
    assert len(primary) == 1
    pts = _flatten(primary[0]["commands"], 1.0)
    assert np.allclose(pts[:, 0], 30.0, atol=0.6)
    assert pts[:, 1].max() - pts[:, 1].min() >= SIZE[1] - 1
    assert stats["paths"] == 1 and stats["shadow_lined_share"] == 0.0


def test_outline_strokes_share_one_width():
    labels = np.zeros((SIZE[1], SIZE[0]), np.int32)
    labels[5:20, 5:25] = 1
    labels[22:36, 30:55] = 2
    part = _partition(labels, ["material", "material", "material"], [0, 1, 2],
                      {(0, 1): "material", (0, 2): "material"})
    strokes, _stats = _run(part, _lab_from(labels, [0.9, 0.2, 0.4]))
    primary = [s for s in strokes if s["paint_tier"] == "primary"]
    assert len(primary) == 2
    assert len({s["paint_width"] for s in primary}) == 1
    assert all(s["closed"] for s in primary)


def test_line_mode_strokes_is_the_default_and_illustration_uses_outline():
    from stage3 import illustrate

    rng = np.random.default_rng(3)
    lab = np.zeros((48, 64, 3), np.float32)
    lab[..., 0] = 0.85
    lab[10:38, 14:40, 0] = 0.25
    lab += rng.normal(0, 0.003, lab.shape).astype(np.float32)
    paths = [{"commands": [{"op": "M", "p": [14.0, 10.0]}, {"op": "L", "p": [14.0, 38.0]}], "closed": False,
              "tier": "primary", "stroke_width": 1.6}]
    base = illustrate(lab, paths, None)
    same = illustrate(lab, paths, {"line_mode": "strokes"})
    assert base["svg_text"] == same["svg_text"]
    assert base["outline_stats"] is None
    assert parse_params({"preset": "illustration"})["line_mode"] == "outline"
    out = illustrate(lab, paths, {"preset": "illustration"})
    assert out["outline_stats"] is not None
    assert 'id="strokes-primary"' in out["svg_text"] and 'id="strokes-secondary"' in out["svg_text"]


def test_same_fill_material_boundary_lined_only_on_stroke_evidence():
    # 两块不同材质配成了同一种颜色：原图边缘再强，没有阶段二笔画就不画；有笔画时画（按笔画本身，作内部线）
    labels = np.zeros((SIZE[1], SIZE[0]), np.int32)
    labels[:, 30:] = 1
    part = _partition(labels, ["material", "material"], [0, 1], {(0, 1): "material"}, colors=["#336633", "#336633"])
    lab = _lab_from(labels, [0.2, 0.9])
    strokes, stats = _run(part, lab)
    assert not strokes
    assert stats["same_fill_lined_diag"] == 0.0
    crease = _stroke([(30.5, 2.0), (30.5, 38.0)])
    strokes, stats = _run(part, lab, [crease])
    assert not [s for s in strokes if s["paint_tier"] == "primary"]
    secondary = [s for s in strokes if s["paint_tier"] == "secondary"]
    assert len(secondary) == 1 and stats["interior"]["same_fill"] == 1
    # 填色不同的同一对材质照常描轮廓
    part["hex"] = ["#336633", "#cc9966"]
    strokes, _stats = _run(part, lab)
    assert len([s for s in strokes if s["paint_tier"] == "primary"]) == 1


def test_tangle_of_short_strokes_is_thinned_but_isolated_crease_is_kept():
    # 一整块材质里：左边一团来回折的短线（头发、岩石的纹理），右边一条孤立的长而顺的折痕
    size = (300, 200)
    labels = np.zeros((size[1], size[0]), np.int32)
    part = _partition(labels, ["material"], [0], {})
    _shapes, _ground, _stats, arc_data = A.build_shapes(part, 1.0, size)
    user = parse_params({"line_mode": "outline"})
    sal = np.full(labels.shape, 0.8, np.float32)
    rng = np.random.default_rng(5)
    tangle = []
    for k in range(8):
        x0, y0 = 20.0 + rng.uniform(0, 40), 30.0 + rng.uniform(0, 60)
        pts = [(x0 + 6.0 * j, y0 + (5.0 if j % 2 else 0.0)) for j in range(6)]  # 锯齿
        tangle.append(_stroke(pts))
    crease = _stroke([(200.0 + 3.0 * math.sin(t / 15.0), 20.0 + t) for t in range(0, 160, 4)])
    strokes, stats = O.build(arc_data, part, [], tangle + [crease], _lab_from(labels, [0.5]), sal, user, size)
    kept = [_flatten(s["commands"], 1.0) for s in strokes if s["paint_tier"] == "secondary"]
    assert any(p[:, 0].min() > 190 for p in kept)  # 折痕留着
    assert sum(p[:, 0].max() < 120 for p in kept) <= 2  # 乱线基本去掉
    assert stats["interior"]["scribble"] >= 6
    # 关掉过滤时全部留下
    off = parse_params({"line_mode": "outline", "line_scribble_dense": 0})
    strokes, stats = O.build(arc_data, part, [], tangle + [crease], _lab_from(labels, [0.5]), sal, off, size)
    assert stats["interior"]["scribble"] == 0 and stats["interior"]["kept"] == 9


def test_auto_line_color_lightens_lines_between_two_dark_fills_only():
    # 左：暗对暗（两种深色）；右：深色对浅色。auto 时只有暗对暗那条线换成中灰，全图最多两种线色
    labels = np.zeros((SIZE[1], SIZE[0]), np.int32)
    labels[:, 20:40] = 1
    labels[:, 40:] = 2
    part = _partition(labels, ["material"] * 3, [0, 1, 2], {(0, 1): "material", (1, 2): "material"},
                      colors=["#1c1a18", "#3a2a20", "#e8e0d0"])
    part["fill"] = np.array([[0.20, 0.0, 0.0], [0.28, 0.02, 0.02], [0.90, 0.0, 0.01]], np.float32)
    lab = _lab_from(labels, [0.20, 0.28, 0.90])
    ink = [_stroke([(20.0, 1.0), (20.0, 39.0)]), _stroke([(40.0, 1.0), (40.0, 39.0)])]
    strokes, stats = _run(part, lab, ink, line_color="auto")
    primary = [s for s in strokes if s["paint_tier"] == "primary"]
    by_x = {round(float(_flatten(s["commands"], 1.0)[:, 0].mean())): s["hex"] for s in primary}
    assert by_x[20] == O._DARK_LINE and by_x[40] == "#000000"
    assert len({s["hex"] for s in strokes}) <= 2 and stats["light_line_diag"] > 0
    # 默认（black）全是黑线
    strokes, _stats = _run(part, lab, ink)
    assert {s["hex"] for s in strokes} == {"#000000"}
    assert parse_params({"preset": "illustration"})["line_color"] == "auto"


def _thin_and_wide():
    # 浅色纸上：一道 2 像素宽的深色细带（墨线）和一块 16 像素宽的同色深色块，各是一种材质
    labels = np.zeros((SIZE[1], SIZE[0]), np.int32)
    labels[4:36, 10:12] = 1
    labels[4:36, 30:46] = 2
    part = _partition(labels, ["material"] * 3, [0, 1, 2], {(0, 1): "material", (0, 2): "material"},
                      colors=["#f0ead8", "#1a2f80", "#1a2f80"])
    part["fill"] = np.array([[0.94, 0.0, 0.02], [0.33, -0.01, -0.13], [0.33, -0.01, -0.13]], np.float32)
    return labels, part, _lab_from(labels, [0.94, 0.33, 0.33])


def test_thin_band_region_is_not_outlined_but_wide_region_is():
    labels, part, lab = _thin_and_wide()
    # 阶段二沿细带有一圈笔画（证据足够画线）；测试画布很小，线宽取上限，细带门槛约 3.5 像素
    ink = _stroke([(10.0, 4.0), (12.0, 4.0), (12.0, 36.0), (10.0, 36.0), (10.0, 4.0)], closed=True)
    strokes, stats = _run(part, lab, [ink], line_width=12.0)
    primary = [s for s in strokes if s["paint_tier"] == "primary"]
    xs = np.concatenate([_flatten(s["commands"], 1.0)[:, 0] for s in primary])
    assert xs.min() >= 29.0  # 细带两侧都没有线
    assert len(primary) == 1 and primary[0]["closed"]  # 宽块一圈照常描
    assert stats["thin_skipped_diag"] > 0
    # 关掉（line_thin=0）时细带也被描
    strokes, _stats = _run(part, lab, [ink], line_width=12.0, line_thin=0.0)
    assert len([s for s in strokes if s["paint_tier"] == "primary"]) == 2


def test_band_thin_in_one_place_keeps_lines_where_it_is_wide():
    # 一块区域上半截是 2 像素细带，下半截是 16 像素宽块：只有宽的那一截描线
    labels = np.zeros((SIZE[1], SIZE[0]), np.int32)
    labels[2:20, 20:22] = 1
    labels[20:38, 14:30] = 1
    part = _partition(labels, ["material"] * 2, [0, 1], {(0, 1): "material"}, colors=["#f0ead8", "#1a2f80"])
    part["fill"] = np.array([[0.94, 0.0, 0.02], [0.33, -0.01, -0.13]], np.float32)
    strokes, _stats = _run(part, _lab_from(labels, [0.94, 0.33]), line_width=12.0, line_thin=8.0)
    primary = [s for s in strokes if s["paint_tier"] == "primary"]
    assert primary
    pts = np.concatenate([_flatten(s["commands"], 1.0) for s in primary])
    assert pts[:, 1].max() >= 30.0  # 宽块的边有线
    assert pts[:, 1].min() >= 12.0  # 细带的顶端那一截没有线


# ---------- D-7：形体明暗不描、亮细带只描一道 ----------

SKIN = (0.78, 0.05, 0.06)
SKIN_SHADE = (0.60, 0.06, 0.06)


def _colored(labels, colors, sal=None, blur=1.0):
    """每块一种 OKLab 颜色（区域均色 = 填色 = 原图颜色），原图按 blur 模糊成软边；相邻的每一对都是材质边。"""
    from scipy.ndimage import gaussian_filter

    colors = np.asarray(colors, np.float32)
    count = len(colors)
    pairs = set()
    for a, b in ((labels[:, :-1], labels[:, 1:]), (labels[:-1, :], labels[1:, :])):
        diff = a != b
        pairs |= {(int(min(x, y)), int(max(x, y))) for x, y in zip(a[diff], b[diff])}
    part = _partition(labels, ["material"] * count, list(range(count)), {pair: "material" for pair in pairs},
                      colors=[f"#{17 * (i + 1):06x}" for i in range(count)])
    part["mean"] = colors.copy()
    part["fill"] = colors.copy()
    if sal is not None:
        part["saliency"] = np.asarray(sal, np.float32)
    lab = colors[labels]
    if blur > 0:
        lab = np.stack([gaussian_filter(lab[..., c], blur) for c in range(3)], axis=-1).astype(np.float32)
    return part, lab


def _halves(right, sal=None, blur=1.0):
    labels = np.zeros((SIZE[1], SIZE[0]), np.int32)
    labels[:, 30:] = 1
    return labels, *_colored(labels, [SKIN, right], sal, blur)


def _primary(strokes):
    return [s for s in strokes if s["paint_tier"] == "primary"]


def test_form_shading_step_gets_no_line_and_its_stage2_stroke_is_dropped():
    # 同一色系、明度只差一档、原图软边：同一块皮肤上的亮面与暗面，不描；阶段二沿这里的笔画也不当内部线
    _labels, part, lab = _halves(SKIN_SHADE)
    edge = _stroke([(30.5, 2.0), (30.5, 38.0)])
    strokes, stats = _run(part, lab, [edge])
    assert not strokes
    assert stats["form_skipped_diag"] > 0 and stats["interior"]["duplicate"] == 1
    # 关掉（line_form=0）时照旧描
    strokes, _stats = _run(part, lab, [edge], line_form=0)
    assert len(_primary(strokes)) == 1


def test_object_evidence_keeps_the_line():
    # 每一种证据单独出现都足以描线：色相不同、明度差大、锐边、原图上有暗线、主体与背景之间
    cases = {
        "hue": dict(right=(0.60, -0.03, -0.08)),
        "lightness": dict(right=(0.35, 0.03, 0.035)),
        "figure": dict(right=SKIN_SHADE, sal=[0.9, 0.3]),
    }
    for name, kw in cases.items():
        _labels, part, lab = _halves(**kw)
        strokes, stats = _run(part, lab, [_stroke([(30.5, 2.0), (30.5, 38.0)])])
        assert len(_primary(strokes)) == 1, name
        assert stats["form_skipped_diag"] == 0, name
    # 锐边：同样的颜色，原图边缘量出的模糊宽度低于 _FORM_SHARP（估计器对理想台阶给出约 0.76，只有画出来的硬边更低）
    _labels, part, lab = _halves(SKIN_SHADE)
    _shapes, _ground, _stats, arc_data = A.build_shapes(part, 1.0, SIZE)
    arcs = arc_data["arcs"]
    inner = np.array([a["left"] >= 0 and a["right"] >= 0 for a in arcs])
    for blur, expect in ((1.2, True), (0.3, False)):
        form = O.form_shading(arcs, part, np.full(len(arcs), blur), np.zeros(len(arcs)), 1.5)
        assert form[inner].all() == expect and not form[~inner].any()
    # 暗线：同样的明暗台阶，原图在交界处有一道 2 像素的暗线（眼皮、唇缝）
    _labels, part, lab = _halves(SKIN_SHADE)
    lab[:, 29:31, 0] = 0.3
    strokes, _stats = _run(part, lab)
    assert len(_primary(strokes)) == 1


def test_small_dark_spot_is_outlined_but_large_shading_patch_is_not():
    # 同一片皮肤上两块颜色相同的暗块：3×3 的小暗块（鼻孔、眼睛）描一圈，12×12 的大块是形体明暗，不描
    labels = np.zeros((SIZE[1], SIZE[0]), np.int32)
    labels[10:13, 10:13] = 1
    labels[14:26, 36:48] = 2
    part, lab = _colored(labels, [(0.70, 0.05, 0.06), (0.58, 0.05, 0.05), (0.58, 0.05, 0.05)])
    ink = [_stroke([(10, 10), (13, 10), (13, 13), (10, 13), (10, 10)], closed=True),
           _stroke([(36, 14), (48, 14), (48, 26), (36, 26), (36, 14)], closed=True)]
    strokes, _stats = _run(part, lab, ink)
    primary = _primary(strokes)
    assert len(primary) == 1
    assert _flatten(primary[0]["commands"], 1.0)[:, 0].max() < 20


def test_object_outline_is_bridged_across_a_short_form_arc(monkeypatch):
    # 白墙（上）前面一条手臂：左段皮肤对白墙是物体轮廓；中间 20 像素是高光，高光对白墙、高光对皮肤都像形体明暗；
    # 右边是蓝衣服。轮廓线不该在高光处断开：沿最顺的形体明暗弧接到右边的线上；高光与皮肤之间（竖的）仍不描
    size = (600, 400)
    labels = np.zeros((size[1], size[0]), np.int32)
    labels[200:, :300] = 1
    labels[200:, 300:320] = 2
    labels[200:, 320:] = 3
    part, lab = _colored(labels, [(0.95, 0.0, 0.0), (0.70, 0.045, 0.055), (0.85, 0.02, 0.025), (0.45, -0.03, -0.10)])

    def gap_lined(strokes):
        pts = np.concatenate([_flatten(s["commands"], 1.0) for s in _primary(strokes)])
        on_gap = pts[(np.abs(pts[:, 1] - 200) < 2) & (pts[:, 0] > 303) & (pts[:, 0] < 317)]
        down = pts[(np.abs(pts[:, 0] - 300) < 2) & (pts[:, 1] > 215)]
        return len(on_gap) > 0, len(down) > 0

    strokes, stats = _run(part, lab, size=size)
    assert gap_lined(strokes) == (True, False)
    assert stats["form_lined_diag"] > 0
    monkeypatch.setattr(O, "_BRIDGE_ARCS", 0)
    strokes, _stats = _run(part, lab, size=size)
    assert gap_lined(strokes) == (False, False)


def test_thin_light_band_keeps_one_line_not_two():
    # 深色 | 4 像素宽的白带 | 浅暖色：白带贴着深色的一侧不描（深色本身交代了边），另一侧描一道，白带不被两道线盖住
    labels = np.zeros((SIZE[1], SIZE[0]), np.int32)
    labels[:, 20:24] = 1
    labels[:, 24:] = 2
    part, lab = _colored(labels, [(0.15, 0.0, 0.0), (0.95, 0.0, 0.0), (0.80, 0.05, 0.06)], blur=0.0)

    def xs(strokes):
        return sorted({round(float(_flatten(s["commands"], 1.0)[:, 0].mean())) for s in _primary(strokes)})

    assert xs(_run(part, lab, line_width=12.0, line_thin_light=8.0)[0]) == [24]
    assert xs(_run(part, lab, line_width=12.0, line_thin_light=0.0)[0]) == [20, 24]


def test_same_family_colours():
    assert O.same_family(SKIN, SKIN_SHADE)
    assert not O.same_family(SKIN, (0.60, -0.03, -0.08))  # 色相不同
    assert not O.same_family((0.70, 0.12, 0.03), (0.70, 0.04, 0.01))  # 同色相、同明度，彩度差得多：两种东西
    assert O.same_family((0.95, 0.0, 0.0), (0.85, 0.02, 0.025))  # 高光把皮肤冲成近白
    assert not O.same_family((0.50, 0.0, 0.0), (0.32, 0.03, 0.03))  # 中灰的剑对褐色的布：无彩色一侧不够亮，不是高光
    assert O.same_family((0.50, 0.0, 0.0), (0.35, 0.01, 0.0))  # 两侧都近于无彩色
