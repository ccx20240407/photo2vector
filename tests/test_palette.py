"""配色（stage3.palette）的合成分区回归：近似色并档、明度档、点睛色、阴影推色、色度整理、off 恒等、同色相邻合并。"""

import math

import numpy as np

from stage3 import illustrate, parse_params
from stage3.edge_routing import lab_to_hex
from stage3.palette import _in_gamut, _retain_local_pigment, design

W = 120


def _lab(light, chroma, hue_deg):
    h = math.radians(hue_deg)
    return [light, chroma * math.cos(h), chroma * math.sin(h)]


def _partition(labels, colors, sal=0.3, kinds=None, boundaries=None):
    """由标签图和每个区域的 OKLab 颜色造一份分区；kinds=[(kind, material)] 时附带提取信息。"""
    labels = np.asarray(labels, np.int32)
    n = int(labels.max()) + 1
    fill = np.asarray(colors, np.float32)
    area = np.bincount(labels.ravel(), minlength=n).astype(np.float64)
    part = {
        "labels": labels,
        "fill": fill,
        "mean": fill.copy(),
        "area": area,
        "saliency": np.full(n, sal, np.float32),
        "chroma": np.hypot(fill[:, 1], fill[:, 2]).astype(np.float32),
        "hex": [lab_to_hex(c) for c in fill],
        "palette": [],
        "previews": {},
        "region_count": n,
    }
    if kinds is not None:
        part["extraction"] = {
            "regions": [
                {"id": i, "kind": k, "material": m, "lab": list(map(float, fill[i])), "area": float(area[i])}
                for i, (k, m) in enumerate(kinds)
            ],
            "boundaries": boundaries or [],
            "materials": sum(1 for k, _m in kinds if k == "material"),
            "shade_parts": sum(1 for k, _m in kinds if k == "shade"),
        }
    return part


def _stripes(widths):
    """竖条标签图：每条一个区域，宽度按列数给。"""
    cols = np.concatenate([np.full(w, i) for i, w in enumerate(widths)])
    return np.tile(cols, (W, 1))


def _params(**extra):
    return parse_params({"palette_mode": "design", **extra})


def _hue(lab):
    return math.degrees(math.atan2(lab[2], lab[1])) % 360.0


def test_off_is_identity():
    part = _partition(_stripes([60, 60]), [_lab(0.6, 0.1, 250), _lab(0.4, 0.05, 40)])
    out, info = design(part, parse_params({"palette_mode": "off"}))
    assert out is part and info is None


def test_near_duplicates_collapse():
    blue = [_lab(0.60, 0.10, 250), _lab(0.612, 0.104, 252), _lab(0.605, 0.097, 248)]
    part = _partition(_stripes([30, 30, 30, 30]), blue + [_lab(0.80, 0.02, 80)])
    out, info = design(part, _params(pal_merge=False))
    assert len({out["hex"][i] for i in range(3)}) == 1
    assert info["region_entry"][0] == info["region_entry"][1] == info["region_entry"][2]


def test_two_blues_of_different_lightness_stay_two_steps():
    # 同一种蓝的亮、暗两档（饱和度 C/L 相同）
    part = _partition(_stripes([60, 60]), [_lab(0.45, 0.06, 250), _lab(0.75, 0.10, 250)])
    out, info = design(part, _params())
    assert out["hex"][0] != out["hex"][1]
    e0, e1 = (info["entries"][info["region_entry"][i]] for i in (0, 1))
    assert e0["family"] == e1["family"]
    assert e1["lab"][0] - e0["lab"][0] > 0.2


def test_small_vivid_region_kept_as_accent():
    labels = _stripes([40, 40, 40])
    labels[50:56, 10:16] = 3  # 0.25% 画布的小红块，离所有调色盘颜色都远
    colors = [_lab(0.55, 0.09, 250), _lab(0.62, 0.095, 245), _lab(0.80, 0.02, 80), _lab(0.55, 0.19, 28)]
    part = _partition(labels, colors)
    part["saliency"][3] = 0.9
    out, info = design(part, _params())
    entry = info["entries"][info["region_entry"][3]]
    assert entry["role"] == "accent"
    assert np.linalg.norm(np.asarray(out["fill"][3]) - np.asarray(colors[3])) < 0.03


def test_local_pigment_reuses_a_swatch_without_moving_the_main_colour():
    source = np.array([[0.74, 0.018, 0.048], [0.766, -0.009, 0.071],
                       [0.40, 0.023, 0.037], [0.40, 0.024, 0.033]])
    share = np.array([0.89, 0.003, 0.004, 0.103])
    sal = np.full(4, 0.7)
    entries = [{"lab": source[i].copy(), "weight": 0.0, "role": "lit", "family": 0, "step": 0} for i in (0, 2, 3)]
    assigned = np.array([0, 0, 1, 2])
    edges = [{"a": 0, "b": 1, "edge_px": 44, "supported_px": 0, "type": "material"}]
    _retain_local_pigment(entries, assigned, source, share, share, sal, np.ones(4, bool), edges, lambda i, lab: True)
    assert assigned.tolist() == [0, 0, 1, 2]
    edges[0]["supported_px"] = 44
    _retain_local_pigment(entries, assigned, source, share, share, sal, np.ones(4, bool), edges, lambda i, lab: True)
    assert len(entries) == 3
    assert assigned.tolist() == [0, 1, 2, 2]
    assert np.allclose(entries[0]["lab"], source[0])
    assert np.allclose(entries[1]["lab"][1:], source[1, 1:])
    assert np.isclose(entries[1]["lab"][0], source[0, 0])


def test_shade_colour_comes_from_parent():
    labels = _stripes([70, 14, 36])
    lit = _lab(0.75, 0.10, 55)
    odd = _lab(0.50, 0.03, 75)  # 阴影块自己的像素色：彩度偏低、色相略偏，不该被直接用
    colors = [lit, odd, _lab(0.6, 0.1, 250)]
    kinds = [("material", 0), ("shade", 0), ("material", 2)]
    bounds = [{"a": 0, "b": 1, "type": "shadow", "length": 120.0}, {"a": 1, "b": 2, "type": "material", "length": 120.0}]
    part = _partition(labels, colors, kinds=kinds, boundaries=bounds)
    # 不重新分配（pal_refine=0）时就是五的推法：受光部的颜色按明度等比压暗
    out, info = design(part, _params(pal_shade="darken", pal_refine=0))
    lit_f, shade_f = out["fill"][0], out["fill"][1]
    assert shade_f[0] < lit_f[0] - 0.05
    assert abs(((_hue(shade_f) - _hue(lit_f) + 180) % 360) - 180) < 3.0
    # 压暗保持饱和度 C/L
    sat = lambda c: math.hypot(c[1], c[2]) / c[0]  # noqa: E731
    assert abs(sat(shade_f) / sat(lit_f) - 1.0) < 0.1
    # 重新分配（D-8）可以让阴影向自己的颜色靠，但仍在所属材质的色系里（色相差不超过 35°），并且比受光部暗半档以上
    out, info = design(part, _params(pal_shade="darken"))
    lit_f, shade_f = out["fill"][0], out["fill"][1]
    assert shade_f[0] <= lit_f[0] - 0.035
    assert abs(((_hue(shade_f) - _hue(lit_f) + 180) % 360) - 180) <= 35.0
    out, info = design(part, _params(pal_shade="cool"))
    shade_f = out["fill"][1]
    assert shade_f[0] < out["fill"][0][0]
    assert abs(((_hue(shade_f) - 265.0 + 180) % 360) - 180) < 45.0
    assert info["entries"][info["region_entry"][1]]["role"] == "shade"


def test_chroma_treatment_keeps_neutrals_and_gamut():
    colors = [_lab(0.5, 0.004, 90), _lab(0.92, 0.008, 250), _lab(0.62, 0.26, 30), _lab(0.55, 0.04, 140)]
    part = _partition(_stripes([30, 30, 30, 30]), colors)
    for strength in (0.25, 2.0):
        for refine in (0, 20):
            close = 0.0 if refine == 0 else 0.03
            out, _info = design(part, _params(pal_chroma=strength, pal_chroma_floor=0.06, pal_refine=refine, pal_close=close))
            for i in (0, 1):
                assert math.hypot(out["fill"][i][1], out["fill"][i][2]) < 0.02
            for i in range(4):
                assert _in_gamut(out["fill"][i])
            assert abs(_hue(out["fill"][3]) - 140.0) < 3.0
            # 不收紧、不重新分配时灰绿被提纯；重新分配后颜色取成员的颜色（色度取成员色度的均值），至少不比原来灰
            c = math.hypot(out["fill"][3][1], out["fill"][3][2])
            assert c > 0.045 if refine == 0 else c >= 0.04 - 1e-3


def test_same_colour_neighbours_merge_only_across_shadow_edges():
    labels = _stripes([40, 40, 40])
    same = _lab(0.6, 0.1, 250)
    kinds = [("material", 0), ("material", 1), ("material", 2)]
    bounds = [
        {"a": 0, "b": 1, "type": "material", "length": 120.0},
        {"a": 1, "b": 2, "type": "shadow", "length": 120.0},
    ]
    part = _partition(labels, [same, same, same], kinds=kinds, boundaries=bounds)
    out, info = design(part, _params())
    assert out["region_count"] == 2
    assert out["labels"][0, 0] != out["labels"][0, 60]
    assert out["labels"][0, 60] == out["labels"][0, 100]
    ext = out["extraction"]
    assert [r["id"] for r in ext["regions"]] == [0, 1]
    assert ext["regions"][1]["merged_from"] == [1, 2]
    assert all(b["a"] != b["b"] for b in ext["boundaries"])
    assert {(b["a"], b["b"], b["type"]) for b in ext["boundaries"]} == {(0, 1, "material")}
    assert np.isclose(out["area"].sum(), part["area"].sum())
    assert len(info["region_entry"]) == 2
    # rd 分区没有边界类型：同色相邻就并
    part = _partition(labels, [same, same, _lab(0.3, 0.05, 40)])
    out, _info = design(part, _params())
    assert out["region_count"] == 2


def test_illustrate_palette_modes():
    lab = np.zeros((96, 96, 3), np.float32)
    lab[:] = _lab(0.6, 0.08, 250)
    lab[:, 48:] = _lab(0.4, 0.06, 40)
    lab[30:60, 30:60] = _lab(0.61, 0.082, 251)
    off = illustrate(lab, [], {"palette_mode": "off"})
    on = illustrate(lab, [], {"palette_mode": "design"})
    assert off["palette_design"] is None
    assert on["palette_design"]["mode"] == "design"
    assert on["illustration_stats"]["palette_hex"]
    assert on["illustration_stats"]["shape_count"]["bg"] + on["illustration_stats"]["shape_count"]["fg"] <= (
        off["illustration_stats"]["shape_count"]["bg"] + off["illustration_stats"]["shape_count"]["fg"]
    )


def test_dark_teal_next_to_larger_cyan_keeps_teal_hue():
    # 大块青色背景旁边一块深青（同色系、落在同一档），远处还有一小块灰蓝（同色相组、另一色系）；
    # 深青与青色拆开时不许换成灰蓝，也不许变灰
    grey_blue, dark, cyan, teal = _lab(0.78, 0.04, 225), _lab(0.30, 0.07, 195), _lab(0.80, 0.125, 194), _lab(0.70, 0.10, 195)
    labels = _stripes([15, 20, 60, 25])
    kinds = [("material", i) for i in range(4)]
    bounds = [{"a": i, "b": i + 1, "type": "material", "length": float(W)} for i in range(3)]
    part = _partition(labels, [grey_blue, dark, cyan, teal], kinds=kinds, boundaries=bounds)
    out, info = design(part, _params(pal_merge=False, pal_steps=1))
    fill = out["fill"][3]
    assert abs((_hue(fill) - 195 + 180) % 360 - 180) <= 20.0 and math.hypot(fill[1], fill[2]) >= 0.05
    assert out["hex"][3] != out["hex"][2]
    assert info["hue_shift"]["violations"] == 0
    # 关掉全部保真约束、也不重新分配时这个场景确实会出错：有区域被配到远离提取色的颜色
    off = {"pal_hue_tol": 180, "pal_fid_de": 1.0, "pal_fid_l": 1.0, "pal_fid_c": 1.0, "pal_adj_de": 0.0, "pal_refine": 0, "pal_close": 0.0}
    old, _info = design(part, _params(pal_merge=False, pal_steps=1, **off))
    colors = [grey_blue, dark, cyan, teal]
    assert max(np.linalg.norm(np.asarray(old["fill"][i]) - np.asarray(colors[i])) for i in range(4)) > 0.1


# ---------------------------------------------------------------------------
# 保真保证与跟着画面走的预算（区域多时）


def _grid(n_side=8, cell=15):
    """n_side × n_side 的方格标签图，每格一个区域。"""
    idx = np.arange(n_side * cell) // cell
    return (idx[:, None] * n_side + idx[None, :]).astype(np.int32)


def _jitter(rng, base, dl=0.02, dc=0.008, dh=3.0):
    light, chroma, hue = base
    return _lab(light + rng.uniform(-dl, dl), chroma + rng.uniform(-dc, dc), hue + rng.uniform(-dh, dh))


def _assigned(out, labels, region):
    """原区域 region 配到的颜色（配色后可能已与邻居合并）。"""
    ys, xs = np.nonzero(labels == region)
    return np.asarray(out["fill"][out["labels"][ys[0], xs[0]]], np.float64)


def test_white_frame_among_many_skin_regions_stays_white():
    rng = np.random.default_rng(1)
    labels = _grid()
    labels[50:54, 50:54] = 64  # 0.1% 画布的白框（略偏蓝，色度过了中性线），夹在 56 块肤色和 8 块浅蓝里
    colors = [_jitter(rng, (0.70, 0.08, 50)) if i % 8 else _jitter(rng, (0.78, 0.06, 240)) for i in range(64)]
    colors.append(_lab(0.93, 0.025, 240))
    part = _partition(labels, colors, sal=0.5)
    # 每个色相组只许一档时，白框所在的蓝色系只有一档浅蓝：旧做法把白框涂成浅蓝
    for extra in ({}, {"pal_steps": 1}):
        out, info = design(part, _params(**extra))
        white = _assigned(out, labels, 64)
        assert white[0] >= 0.88 and np.linalg.norm(white - np.asarray(colors[64])) <= 0.1
        assert sum(info["fidelity"]["violations"].values()) == 0.0


def test_dark_region_not_lightened_beyond_bound():
    rng = np.random.default_rng(2)
    labels = _grid()
    colors = [_jitter(rng, (0.62 + 0.12 * (i % 2), 0.07, 45)) for i in range(64)]
    colors[27] = _lab(0.30, 0.05, 45)  # 一块深色把手，同色相
    part = _partition(labels, colors, sal=0.5)
    for extra in ({}, {"pal_steps": 1}):
        out, info = design(part, _params(**extra))
        dark = _assigned(out, labels, 27)
        assert abs(dark[0] - 0.30) <= 0.08
        assert info["fidelity"]["violations"]["light"] == 0.0


def test_neutral_grey_never_becomes_chromatic():
    rng = np.random.default_rng(3)
    labels = _grid()
    colors = [_jitter(rng, (0.55, 0.10, 36 * (i % 10)), dl=0.04) for i in range(64)]
    greys = (9, 30, 45)
    for i in greys:
        colors[i] = _lab(0.55, 0.006, 90)  # 与周围同明度的灰
    part = _partition(labels, colors, sal=0.5)
    # 总色数上限压得很紧时也不许把灰配成彩色、把彩色配成灰
    for extra in ({}, {"pal_colors": 8}):
        out, _info = design(part, _params(**extra))
        for i in range(64):
            c = math.hypot(*_assigned(out, labels, i)[1:])
            assert (c < 0.02) == (i in greys)


def test_many_regions_of_one_material_collapse_to_one_colour():
    rng = np.random.default_rng(4)
    labels = _grid()
    colors = [_jitter(rng, (0.65, 0.09, 30), dl=0.012, dc=0.004, dh=2.0) for _ in range(64)]
    part = _partition(labels, colors, sal=0.5)
    out, info = design(part, _params())
    assert out["region_count"] == 1
    assert info["colors"] == 1


def _materials(n_regions, n_materials, seed):
    rng = np.random.default_rng(seed)
    side = int(round(math.sqrt(n_regions)))
    labels = _grid(side, 120 // side)
    bases = [(0.35 + 0.5 * (k % 2), 0.09, 360.0 * k / n_materials) for k in range(n_materials)]
    colors = [_jitter(rng, bases[i % n_materials], dl=0.01, dc=0.004, dh=2.0) for i in range(side * side)]
    return _partition(labels, colors, sal=0.5)


def test_budget_follows_distinct_materials_not_region_count():
    few_many = design(_materials(64, 2, 5), _params())[1]["budget"]
    few_some = design(_materials(16, 2, 6), _params())[1]["budget"]
    lots = design(_materials(64, 7, 7), _params())[1]["budget"]
    assert few_many["distinct"] == few_some["distinct"] == 2
    assert few_many["budget"] == few_some["budget"]
    assert lots["distinct"] == 7
    assert lots["budget"] > few_many["budget"]
    assert lots["budget"] <= lots["hard"] <= 20


def test_small_saturated_accent_kept_among_sixty_regions():
    rng = np.random.default_rng(8)
    labels = _grid()
    labels[95:100, 20:25] = 64  # 0.17% 画布的红点
    colors = [_jitter(rng, (0.55 + 0.2 * (i % 3 == 0), 0.05, 220 + 30 * (i % 3))) for i in range(64)]
    colors.append(_lab(0.58, 0.19, 25))
    part = _partition(labels, colors, sal=0.4)
    part["saliency"][64] = 0.9
    out, info = design(part, _params())
    red = _assigned(out, labels, 64)
    entry = info["entries"][info["region_entry"][int(out["labels"][97, 22])]]
    assert entry["role"] == "accent"
    assert np.linalg.norm(red - np.asarray(colors[64])) < 0.03


# ---------------------------------------------------------------------------
# 细节层：细节与父区域的关系


def _with_details(labels, colors, details, sal=0.5):
    """details：{细节 id: 父区域 id}。提取信息里大色块记 layer=base，细节记 layer=detail 和父区域。"""
    from stage3.palette import _pairs

    kinds = [("detail", i) if i in details else ("material", i) for i in range(len(colors))]
    part = _partition(labels, colors, sal=sal, kinds=kinds)
    for item in part["extraction"]["regions"]:
        i = item["id"]
        item["layer"] = "detail" if i in details else "base"
        item["parent"] = details.get(i, -1)
        item["detail_level"] = 1 if i in details else 0
    part["extraction"]["boundaries"] = [
        {"a": a, "b": b, "type": "material", "length": length} for a, b, _kind, length in _pairs(labels, None)
    ]
    return part


def _face_scene():
    """几块红、几块绿和蓝，一块褐色的头（父区域），头里一块浅肤色的脸（细节）。"""
    rng = np.random.default_rng(11)
    labels = _grid()
    colors = [
        _jitter(rng, (0.50, 0.16, 25)) if i % 4 == 0 else _jitter(rng, (0.40 + 0.3 * (i % 3 == 0), 0.05, 140 + 60 * (i % 2)))
        for i in range(64)
    ]
    colors[27] = _lab(0.53, 0.09, 45)  # 褐色的头，右边紧挨着红色块（28 号）
    colors[28] = _lab(0.50, 0.16, 25)
    labels[49:56, 52:59] = 64  # 头里的脸
    colors.append(_lab(0.68, 0.07, 50))
    return labels, colors, _with_details(labels, colors, {64: 27})


def test_skin_detail_on_brown_parent_keeps_skin_hue_and_stays_lighter():
    labels, colors, part = _face_scene()
    out, info = design(part, _params())
    face, head = _assigned(out, labels, 64), _assigned(out, labels, 27)
    assert abs((_hue(face) - 50 + 180) % 360 - 180) <= 15.0
    assert math.hypot(face[1], face[2]) <= 0.07 * 1.25 + 0.01
    assert face[0] > head[0]
    assert np.linalg.norm(face - head) >= 0.7 * np.linalg.norm(np.asarray(colors[64]) - np.asarray(colors[27]))
    assert info["details"]["flips"] == 0 and info["details"]["same_as_parent"] == 0


def test_dark_neutral_detail_stays_neutral():
    rng = np.random.default_rng(12)
    labels = _grid()
    colors = [_jitter(rng, (0.45, 0.08, 140)) for _ in range(64)]  # 一片绿
    labels[20:26, 20:26] = 64
    colors.append(_lab(0.20, 0.012, 80))  # 绿里一块近黑的中性色
    part = _with_details(labels, colors, {64: 9})
    out, _info = design(part, _params())
    dark = _assigned(out, labels, 64)
    assert math.hypot(dark[1], dark[2]) < 0.02
    assert dark[0] < 0.3


def test_detail_reuses_existing_colour_within_bound():
    rng = np.random.default_rng(13)
    labels = _grid()
    colors = [_jitter(rng, (0.70, 0.08, 50)) if i % 2 else _jitter(rng, (0.35, 0.06, 250), dl=0.01) for i in range(64)]
    labels[34:41, 4:11] = 64  # 蓝色块（16 号）里的一小块肤色细节：调色盘里已经有肤色
    colors.append(_lab(0.705, 0.081, 50))
    out, info = design(_with_details(labels, colors, {64: 16}), _params())
    assert info["details"]["new_colors"] == 0
    face = _assigned(out, labels, 64)
    assert np.linalg.norm(face - np.asarray(colors[64])) <= 0.06
    # 用的就是某块肤色大色块的颜色
    assert any(np.allclose(face, _assigned(out, labels, i)) for i in range(1, 64, 2))


def test_detail_never_gets_parent_fill():
    rng = np.random.default_rng(14)
    labels = _grid()
    colors = [_jitter(rng, (0.60, 0.09, 40), dl=0.06) for _ in range(64)]
    parents = (3, 20, 41, 58)
    for k, i in enumerate(parents):
        y, x = (i // 8) * 15, (i % 8) * 15
        labels[y + 4:y + 11, x + 4:x + 11] = 64 + k
        colors.append(_lab(colors[i][0] + (0.11 if k % 2 else -0.11), 0.09, 40))  # 同色系、只差明暗的细节
    part = _with_details(labels, colors, {64 + k: i for k, i in enumerate(parents)})
    out, info = design(part, _params())
    for k, i in enumerate(parents):
        d, p = _assigned(out, labels, 64 + k), _assigned(out, labels, i)
        assert np.linalg.norm(d - p) >= 0.05
        assert (d[0] - p[0]) * (colors[64 + k][0] - colors[i][0]) > 0
    assert info["details"]["flips"] == 0 and info["details"]["same_as_parent"] == 0


def test_no_details_output_unchanged_by_detail_handling():
    labels, colors, _part = _face_scene()
    colors = colors[:64]
    labels = np.where(labels == 64, 27, labels)
    plain = _with_details(labels, colors, {})
    out_a, info_a = design(plain, _params())
    for item in plain["extraction"]["regions"]:  # 没有细节层字段的旧提取信息
        for name in ("layer", "parent", "detail_level"):
            item.pop(name)
    out_b, info_b = design(plain, _params())
    assert "details" not in info_a and "details" not in info_b
    assert out_a["hex"] == out_b["hex"]
    assert np.array_equal(out_a["labels"], out_b["labels"])


# ---------------------------------------------------------------------------
# 总色数的硬上限跟着色相种类走


def _ladder_scene(hues, seed):
    """64 块：每种色相（None 为中性灰）的区域明度从暗到亮铺开，只差明暗的颜色很多。"""
    rng = np.random.default_rng(seed)
    labels = _grid()
    colors = []
    for i in range(64):
        hue = hues[i % len(hues)]
        light = 0.15 + 0.75 * ((i // len(hues)) % 16) / 15.0 + rng.uniform(-0.01, 0.01)
        colors.append(_lab(light, 0.005, 0.0) if hue is None else _lab(light, 0.07, hue + rng.uniform(-3, 3)))
    return labels, colors


def test_few_hue_families_get_a_smaller_hard_cap():
    labels, colors = _ladder_scene([60, None], 21)  # 暗调单色：一种暖褐加灰，只差明暗
    out, info = design(_partition(labels, colors, sal=0.5), _params())
    assert info["budget"]["groups"] == 2
    assert info["budget"]["hard"] == 14
    assert info["colors"] <= 14


def test_many_hue_families_keep_the_full_cap():
    labels, colors = _ladder_scene([30, 100, 170, 240, 310], 22)
    _out, info = design(_partition(labels, colors, sal=0.5), _params())
    assert info["budget"]["groups"] >= 3
    assert info["budget"]["hard"] == 20


# ---------------------------------------------------------------------------
# 相邻区域：提取时分得清的，配色后仍分得清（D-2⁵）


def _hair_scene(isolate=False):
    """多数是肤色，几块蓝、几块深褐；两块金发（27、36 号）与旁边的皮肤色差约 0.045，主要差在色相。
    isolate 时金发四周都换成蓝色：金发与任何皮肤都不相邻。"""
    rng = np.random.default_rng(5)
    labels = _grid()
    colors = []
    for i in range(64):
        if i % 7 == 3:
            colors.append(_jitter(rng, (0.55, 0.10, 250)))
        elif i % 9 == 4:
            colors.append(_jitter(rng, (0.40, 0.06, 45)))
        else:
            colors.append(_jitter(rng, (0.76, 0.07, 48), dl=0.03))
    colors[27] = colors[36] = _lab(0.75, 0.10, 68)
    if isolate:
        for j in (19, 20, 26, 28, 29, 35, 37, 44):
            colors[j] = _lab(0.55, 0.10, 250)
    return labels, colors


def test_adjacent_hair_and_skin_stay_apart_under_tight_cap():
    labels, colors = _hair_scene()
    part = _partition(labels, colors, sal=0.5)
    for extra in ({}, {"pal_colors": 6}):
        out, info = design(part, _params(**extra))
        hair = _assigned(out, labels, 27)
        for j in (19, 26, 28, 35):  # 金发上下左右的皮肤
            d0 = np.linalg.norm(np.asarray(colors[27]) - np.asarray(colors[j]))
            assert np.linalg.norm(hair - _assigned(out, labels, j)) >= min(d0, max(0.5 * d0, 0.025)) - 1e-6
        assert info["neighbours"]["vanished"] == 0 and info["neighbours"]["kept"] == 1.0
    # （D-2⁵ 之前的配色把金发并进紧挨着的一块皮肤；D-8 之后凑总色数按色差合并，关掉 pal_adj_de 也不再这样，不再单独演示）


def test_non_adjacent_similar_colours_may_still_share():
    labels, colors = _hair_scene(isolate=True)
    part = _partition(labels, colors, sal=0.5)
    out, info = design(part, _params(pal_colors=4))
    assert info["colors"] <= 4
    hair = _assigned(out, labels, 27)
    skins = [i for i in range(64) if colors[i][0] > 0.7 and i not in (27, 36)]
    assert any(np.allclose(hair, _assigned(out, labels, i)) for i in skins)
    assert info["neighbours"]["vanished"] == 0


def test_adjacent_lightness_order_kept():
    # 同一色相、只差明暗的两块（亮的在左），夹在许多同色相、明度连续铺开的区域里：配色后不许左暗右亮、也不许同色
    rng = np.random.default_rng(6)
    labels = _grid()
    colors = [_jitter(rng, (0.45 + 0.4 * ((i * 37) % 64) / 63.0, 0.06, 50), dl=0.0) for i in range(64)]
    colors[27], colors[28] = _lab(0.65, 0.06, 50), _lab(0.60, 0.06, 50)
    part = _partition(labels, colors, sal=0.5)
    out, info = design(part, _params(pal_colors=8))
    left, right = _assigned(out, labels, 27), _assigned(out, labels, 28)
    assert left[0] - right[0] >= 0.025
    assert info["neighbours"]["flips"] == 0
    # （D-2⁵ 之前的配色在这个场景里把两块落进同一明度档，配成同一种颜色）


# ---------------------------------------------------------------------------
# 配色不洗掉颜色（D-8）：收紧、按色差合并、重新分配


def _sofa_scene(seed=7):
    """奶白毛衣、粉格子、肤色三种相近的浅色各 10 块，夹在许多深浅不一的绿（沙发）和几块红里。"""
    rng = np.random.default_rng(seed)
    labels = _grid()
    kinds = ["cream"] * 10 + ["pink"] * 10 + ["skin"] * 10 + ["red"] * 6 + ["green"] * 28
    rng.shuffle(kinds)
    base = {"cream": (0.90, 0.035, 90), "pink": (0.76, 0.08, 8), "skin": (0.78, 0.07, 55), "red": (0.52, 0.16, 25)}
    colors = []
    for k in kinds:
        if k == "green":
            colors.append(_jitter(rng, (rng.uniform(0.25, 0.55), 0.08, 135), dl=0.0))
        else:
            colors.append(_jitter(rng, base[k]))
    return labels, colors, kinds


def _mean_de(out, labels, colors):
    return float(np.mean([np.linalg.norm(_assigned(out, labels, i) - np.asarray(colors[i])) for i in range(len(colors))]))


def test_similar_light_colours_stay_apart_under_tight_cap():
    labels, colors, kinds = _sofa_scene()
    part = _partition(labels, colors, sal=0.4)
    out, info = design(part, _params(pal_colors=10))
    by_kind = {k: [i for i in range(64) if kinds[i] == k] for k in ("cream", "pink", "skin")}
    for k, idx in by_kind.items():
        for i in idx:
            # 每块都配在自己那一类附近，不并进旁边另一类相近的浅色（奶白不变粉、不变肤色）
            got = _assigned(out, labels, i)
            own = np.linalg.norm(got - np.asarray(colors[i]))
            for other, jdx in by_kind.items():
                if other != k:
                    assert own < min(np.linalg.norm(got - np.asarray(colors[j])) for j in jdx)
    # 与不收紧、不重新分配（D-8 之前的做法）相比，平均色差更小，颜色数不多
    old, _info = design(part, _params(pal_colors=10, pal_refine=0, pal_close=0.0))
    assert _mean_de(out, labels, colors) < _mean_de(old, labels, colors)
    assert len(set(out["hex"])) <= len(set(old["hex"])) + 1


def test_refine_never_adds_colours_or_error():
    for seed in (3, 11):
        labels, colors, _kinds = _sofa_scene(seed=seed)
        part = _partition(labels, colors, sal=0.4)
        out, _info = design(part, _params(pal_colors=12))
        old, _info = design(part, _params(pal_colors=12, pal_refine=0))
        assert len(set(out["hex"])) <= len(set(old["hex"]))
        assert _mean_de(out, labels, colors) <= _mean_de(old, labels, colors) + 1e-9


# ---------------------------------------------------------------------------
# 配色的组织（T-4）：类别跟着颜色走，每片色相的明度档数收在 pal_steps + 1 以内


def _levels_by_patch(info):
    """配色结果里每片色相（同一色相组）正在用的颜色的明度档数（与 palette._levels 同一数法）。"""
    from stage3.palette import _levels

    groups: dict = {}
    fam_group = {f["id"]: f["hue_group"] for f in info["families"]}
    for entry in info["entries"]:
        if entry["area"] <= 0 or entry["role"] == "accent":
            continue
        key = -1 if entry["family"] < 0 else fam_group[entry["family"]]
        groups.setdefault(key, []).append(entry["lab"][0])
    return {key: _levels(values) for key, values in groups.items()}


def _brush_scene(seed, chroma=0.035):
    """暗调厚涂：一种暖褐（色度在中性线附近）从暗到亮铺满 16 档明度，加几块灰。"""
    rng = np.random.default_rng(seed)
    labels = _grid()
    colors = []
    for i in range(64):
        light = 0.15 + 0.75 * (i % 16) / 15.0 + rng.uniform(-0.01, 0.01)
        if i % 9 == 0:
            colors.append(_lab(light, 0.006, 90))
        else:
            colors.append(_lab(light, chroma + rng.uniform(-0.008, 0.008), 70 + rng.uniform(-4, 4)))
    return labels, colors


def test_cap_levels_aligns_lightness_within_a_hue_patch():
    from stage3.palette import _cap_levels, _levels

    # 一片色相里 8 种颜色、8 档明度（合并到预算之后常见）：收成 6 档，每种颜色只挪明度，色相、色度不动
    entries = [{"family": k % 2, "group": 0, "role": "lit", "weight": 1.0 + k, "lab": np.array(_lab(0.2 + 0.09 * k, 0.06, 50 + 10 * (k % 2)))}
               for k in range(8)]
    entries.append({"family": -1, "group": -1, "role": "lit", "weight": 1.0, "lab": np.array(_lab(0.5, 0.005, 0))})
    entry_of = np.arange(9)
    before = [e["lab"].copy() for e in entries]
    _cap_levels(entries, entry_of, 6)
    assert _levels([e["lab"][0] for e in entries[:8]]) <= 6
    for old, entry in zip(before, entries):
        assert np.allclose(old[1:], entry["lab"][1:], atol=1e-6)
    assert np.allclose(before[8], entries[8]["lab"])  # 中性色是另一片
    # 条件不许时不挪（救回、细节之后再收时，已经保住的关系不破坏）
    entries2 = [{**e, "lab": b.copy()} for e, b in zip(entries, before)]
    _cap_levels(entries2, entry_of, 6, cond=lambda i, lab: abs(float(lab[0]) - float(before[i][0])) < 1e-9)
    for old, entry in zip(before, entries2):
        assert np.allclose(old, entry["lab"])


def test_brush_scene_lightness_steps_held():
    labels, colors = _brush_scene(31)
    _out, info = design(_partition(labels, colors, sal=0.5), _params())
    assert max(_levels_by_patch(info).values()) <= 5 + 1


def test_colours_are_clearly_neutral_or_clearly_chromatic():
    # 色度在中性线附近的暖褐：配色后的颜色要么是中性色（色度 < pal_neutral），要么是彩色（色度 ≥ pal_chroma_floor），
    # 不落在两者之间（之前取成员均值后会落在 0.02–0.035 之间，色系的归属随参数来回跳）
    for seed in (34, 35):
        for chroma in (0.024, 0.03):
            labels, colors = _brush_scene(seed, chroma)
            _out, info = design(_partition(labels, colors, sal=0.5), _params())
            for entry in info["entries"]:
                if entry["area"] <= 0 or entry["role"] == "accent":
                    continue
                c = entry["chroma"]
                # （很暗的颜色在 sRGB 色域里色度到不了下限时，按色域降一点）
                assert c < 0.02 or c >= 0.03, (seed, chroma, entry)
                assert (entry["family"] < 0) == (c < 0.02)


def test_material_partition_palette_still_faithful_with_level_cap():
    # 收明度档不破坏已有的保真：深色把手、白框照样（与上面的老测试同一场景，组织更紧时）
    rng = np.random.default_rng(2)
    labels = _grid()
    colors = [_jitter(rng, (0.15 + 0.75 * (i % 16) / 15.0, 0.07, 45)) for i in range(64)]
    _out, info = design(_partition(labels, colors, sal=0.5), _params())
    assert max(_levels_by_patch(info).values()) <= 6
    assert info["fidelity"]["violations"]["category"] == 0.0
