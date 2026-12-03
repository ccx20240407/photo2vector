"""描线（D-4）：轮廓线取共享弧，材质边画、阴影边不画；阶段二笔画只留内部特征线；弧穿过交汇点接成长路径。"""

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


def _run(partition, lab, kept=(), **params):
    _shapes, _ground, _stats, arc_data = A.build_shapes(partition, 1.0, SIZE)
    user = parse_params({"line_mode": "outline", **params})
    sal = np.full(partition["labels"].shape, 0.8, np.float32)
    return O.build(arc_data, partition, [], list(kept), lab, sal, user, SIZE)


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
