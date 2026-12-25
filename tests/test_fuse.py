"""去无边色块（T-3：stage3.palette.fuse、stage3.tonesplit.mark_support）：边缘支持的量法、无边色带并成一块、
有边的淡轮廓不并、并色不偏离成员太远、碎块按代价并、同色相邻跨材质边合并只在不描轮廓线时。"""

import numpy as np

from stage3 import parse_params
from stage3.edge_routing import lab_to_hex
from stage3.palette import design, fuse
from stage3.tonesplit import mark_support

H, W = 120, 200


def _partition(labels, colors, support, sal=0.3):
    """标签图 + 每个区域的颜色 + {(a, b): 支持比例} 造一份带边缘支持的分区（像素对数取真实的边界长度）。"""
    labels = np.asarray(labels, np.int32)
    n = int(labels.max()) + 1
    fill = np.asarray(colors, np.float32)
    area = np.bincount(labels.ravel(), minlength=n).astype(np.float64)
    lengths: dict = {}
    for a, b in ((labels[:, :-1], labels[:, 1:]), (labels[:-1, :], labels[1:, :])):
        mask = a != b
        for lo, hi in zip(np.minimum(a[mask], b[mask]).tolist(), np.maximum(a[mask], b[mask]).tolist()):
            lengths[(lo, hi)] = lengths.get((lo, hi), 0) + 1
    bounds = []
    for (lo, hi), length in sorted(lengths.items()):
        share = support.get((lo, hi), 1.0)
        bounds.append({"a": lo, "b": hi, "type": "material", "length": float(length), "edge_px": float(length),
                       "supported_px": float(length) * share, "support": share})
    return {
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
        "extraction": {
            "regions": [{"id": i, "kind": "material", "material": i, "layer": "base", "parent": -1, "detail_level": 0,
                         "lab": [float(v) for v in fill[i]], "area": float(area[i])} for i in range(n)],
            "boundaries": bounds,
            "materials": n,
            "shade_parts": 0,
            "details": 0,
        },
    }


def _stripes(widths):
    cols = np.concatenate([np.full(w, i) for i, w in enumerate(widths)])
    return np.tile(cols, (H, 1))


def _region_at(out, x, y=H // 2):
    return int(out["labels"][y, x])


def test_off_or_without_support_is_identity():
    part = _partition(_stripes([100, 100]), [[0.6, 0.0, -0.1], [0.65, 0.0, -0.1]], {(0, 1): 0.0})
    assert fuse(part, 0.0) is part
    for item in part["extraction"]["boundaries"]:
        for key in ("edge_px", "supported_px", "support"):
            item.pop(key)
    assert fuse(part, 0.1) is part
    # 没有提取信息（rd 分区）也原样返回
    assert fuse({**part, "extraction": None}, 0.1)["labels"] is part["labels"]


def test_edgeless_band_fuses_but_weak_real_edge_stays():
    # 0 | 1 之间没有边（渐变被切开），1 | 2 之间是一条淡而真实的边：色差一样
    colors = [[0.70, 0.0, -0.05], [0.75, 0.0, -0.05], [0.80, 0.0, -0.05]]
    part = _partition(_stripes([60, 60, 80]), colors, {(0, 1): 0.05, (1, 2): 0.85})
    out = fuse(part, 0.07)
    assert _region_at(out, 10) == _region_at(out, 90)
    assert _region_at(out, 90) != _region_at(out, 150)
    assert out["region_count"] == 2
    assert np.isclose(out["area"].sum(), part["area"].sum())
    # 并后的颜色是成员按面积的均值；编号不变，并掉的面积记 0
    keep = _region_at(out, 10)
    assert np.allclose(out["fill"][keep], [0.725, 0.0, -0.05], atol=1e-5)
    assert np.count_nonzero(out["area"] > 0) == 2 and len(out["area"]) == 3
    assert {(b["a"], b["b"]) for b in out["extraction"]["boundaries"]} == {(min(keep, 2), max(keep, 2))}
    # 原分区不被修改
    assert part["region_count"] == 3 and len(np.unique(part["labels"])) == 3


def test_long_gradient_becomes_a_few_bands_each_true_to_its_members():
    n = 8
    colors = [[0.45 + 0.04 * i, 0.0, -0.08] for i in range(n)]
    support = {(i, i + 1): 0.0 for i in range(n - 1)}
    part = _partition(_stripes([25] * n), colors, support)
    out = fuse(part, 0.07)
    assert 2 <= out["region_count"] < n
    for i in range(n):
        got = out["fill"][_region_at(out, 25 * i + 12)]
        assert np.linalg.norm(got - np.asarray(colors[i], np.float32)) <= 0.07 + 1e-6


def _island(radius, inner, outer=(0.6, 0.0, -0.1)):
    yy, xx = np.mgrid[:H, :W]
    labels = ((yy - H // 2) ** 2 + (xx - W // 2) ** 2 <= radius * radius).astype(np.int32)
    return _partition(labels, [outer, inner], {(0, 1): 1.0}, sal=0.0)


def test_small_faint_speck_goes_small_striking_detail_stays():
    # 小而与周围差不多的杂斑并掉
    out = fuse(_island(3, (0.63, 0.0, -0.1)), 0.07)
    assert out["region_count"] == 1
    # 同样小、但醒目的（白色镜框、深色的嘴）留下
    out = fuse(_island(3, (0.95, 0.0, 0.0)), 0.07)
    assert out["region_count"] == 2
    # 大块即使颜色接近、只要轮廓有边就不并（浅色皮肤对浅色墙）
    out = fuse(_island(30, (0.63, 0.0, -0.1)), 0.07)
    assert out["region_count"] == 2


def test_recovered_tonal_detail_survives_area_based_fusion():
    part = _island(3, (0.66, 0.0, -0.1))
    assert fuse(part, 0.09)["region_count"] == 1
    part["extraction"]["regions"][1]["tonal_structure"] = True
    assert fuse(part, 0.09)["region_count"] == 2


def test_mark_support_tells_a_step_from_a_gradient_cut():
    h, w = 120, 240
    img = np.zeros((h, w, 3), np.float32)
    # 左半：缓渐变（明度 0.4 → 0.6），在中间被切开；右半：明度 0.5 / 0.56 的台阶
    img[:, :120, 0] = np.linspace(0.4, 0.6, 120)[None, :]
    img[:, 120:180, 0] = 0.5
    img[:, 180:, 0] = 0.56
    labels = np.zeros((h, w), np.int32)
    labels[:, 60:120] = 1
    labels[:, 120:180] = 2
    labels[:, 180:] = 3
    bounds = [{"a": 0, "b": 1}, {"a": 1, "b": 2}, {"a": 2, "b": 3}]
    mark_support(bounds, labels, img, None)
    by = {(b["a"], b["b"]): b for b in bounds}
    assert by[(0, 1)]["support"] < 0.1
    assert by[(2, 3)]["support"] > 0.9
    assert by[(2, 3)]["edge_px"] == h
    # 压着线稿的边界即使原图上没有台阶也算有支持
    ink = np.zeros((h, w), bool)
    ink[:, 60] = True
    mark_support(bounds, labels, img, ink)
    assert {(b["a"], b["b"]): b for b in bounds}[(0, 1)]["support"] > 0.9


def test_same_colour_neighbours_merge_across_material_edges_only_without_outlines():
    same = [0.6, 0.02, -0.1]
    labels = _stripes([60, 60, 80])
    part = _partition(labels, [same, same, [0.3, 0.05, 0.05]], {(0, 1): 1.0, (1, 2): 1.0})
    flat = parse_params({"palette_mode": "design", "pal_fuse": 0.07, "line_mode": "strokes"})
    out, _info = design(part, flat)
    assert out["region_count"] == 2
    # 描轮廓线时材质边照样分开（那里要画线）；pal_fuse=0 时与之前相同
    for params in ({**flat, "line_mode": "outline"}, {**flat, "pal_fuse": 0.0}):
        out, _info = design(part, params)
        assert out["region_count"] == 3


def test_cache_key_tells_outlined_from_unlined_when_fusing():
    # 同一张图先画勾线平涂再画无线平涂（或反过来），不能拿到对方缓存的配色结果
    from stage3.palette import key
    base = parse_params({"palette_mode": "design", "pal_fuse": 0.07, "line_mode": "outline"})
    assert key(base) != key({**base, "line_mode": "strokes"})
    assert key(base) != key({**base, "line_mode": "none"})
    # pal_fuse=0 时描不描线不影响配色，缓存可以共用
    off = {**base, "pal_fuse": 0.0}
    assert key(off) == key({**off, "line_mode": "none"})


# ---------------------------------------------------------------------------
# 纹理区（T-4，pal_tex）：两侧都是纹理时，部分有支持的分界和纹理里的小块并掉；没有纹理时照旧


def _textured(part, tex):
    for item in part["extraction"]["regions"]:
        item["tex"] = float(tex[item["id"]]) if hasattr(tex, "__getitem__") else float(tex)
    return part


def test_partly_supported_boundary_in_texture_fuses_only_with_pal_tex():
    # 两条厚涂的笔触带：分界 60% 有「支持」（笔触的起伏），颜色差 0.05
    colors = [(0.30, 0.02, 0.03), (0.35, 0.02, 0.03)]
    part = _partition(_stripes([100, 100]), colors, {(0, 1): 0.6})
    assert fuse(_textured(part, 1.0), 0.09)["region_count"] == 2
    assert fuse(_textured(part, 1.0), 0.09, 1.0)["region_count"] == 1
    # 没有纹理（平涂、皮肤）时，60% 有支持的边界是淡而真实的轮廓，照样留着
    assert fuse(_textured(part, 0.0), 0.09, 1.0)["region_count"] == 2
    # 几乎整条有支持的分界即使在纹理里也留着（物体的轮廓）
    part = _partition(_stripes([100, 100]), colors, {(0, 1): 0.95})
    assert fuse(_textured(part, 1.0), 0.09, 1.0)["region_count"] == 2


def test_texture_patch_goes_striking_detail_stays():
    # 纹理里一块约 0.5% 画布的小块（比普通碎块的面积门槛大），与周围差 0.06、轮廓处处有「支持」：pal_tex 时并掉，关掉时留着
    patch = _textured(_island(6, (0.36, 0.0, -0.1), outer=(0.30, 0.0, -0.1)), 1.0)
    assert fuse(patch, 0.09)["region_count"] == 2
    assert fuse(patch, 0.09, 1.0)["region_count"] == 1
    # 同样大小、醒目的（与周围差 0.3）留下
    bright = _textured(_island(6, (0.60, 0.0, -0.1), outer=(0.30, 0.0, -0.1)), 1.0)
    assert fuse(bright, 0.09, 1.0)["region_count"] == 2
    # 没有纹理时照旧不并
    flat = _textured(_island(6, (0.36, 0.0, -0.1), outer=(0.30, 0.0, -0.1)), 0.0)
    assert fuse(flat, 0.09, 1.0)["region_count"] == 2


# ---- 两样东西不并、不配成同色（C-1：pal_apart）


def _apart(part, value):
    """在每条边界上记「两侧是两样东西」的把握（value：{(a, b): 把握}，缺省 0）。"""
    for item in part["extraction"]["boundaries"]:
        p = value.get((item["a"], item["b"]), 0.0)
        item["apart"], item["apart_px"] = p, p * item["edge_px"]
    return part


def test_two_things_do_not_fuse_even_without_an_edge():
    colors = [[0.70, 0.0, -0.05], [0.74, 0.0, -0.05], [0.78, 0.0, -0.05]]
    part = _apart(_partition(_stripes([60, 60, 80]), colors, {(0, 1): 0.05, (1, 2): 0.05}), {(1, 2): 0.9})
    loose, strict = fuse(part, 0.07), fuse(part, 0.07, 0.0, 0.5)
    assert loose["region_count"] == 1
    assert strict["region_count"] == 2
    assert _region_at(strict, 10) == _region_at(strict, 90) != _region_at(strict, 150)
    # 并组之后，边界两侧的把握按长度合起来
    left = strict["extraction"]["boundaries"]
    assert len(left) == 1 and abs(left[0]["apart"] - 0.9) < 1e-6


def test_small_thing_is_not_swallowed_when_it_reads_as_something_else():
    assert fuse(_island(3, (0.63, 0.0, -0.1)), 0.07, 0.0, 0.5)["region_count"] == 1
    part = _apart(_island(3, (0.63, 0.0, -0.1)), {(0, 1): 0.9})
    assert fuse(part, 0.07)["region_count"] == 1  # 关掉时照旧并掉
    assert fuse(part, 0.07, 0.0, 0.5)["region_count"] == 2


def test_palette_keeps_two_close_things_visibly_apart():
    """两样东西颜色只差 0.03（主要差在明暗，平时会配成同一档）：记了把握之后，配色后仍看得出差别。"""
    colors = [[0.40, 0.01, 0.02], [0.43, 0.01, 0.02], [0.80, 0.02, 0.03], [0.62, 0.01, 0.02]]
    base = parse_params({"preset": "flat"})

    def gap(limit):
        part = _apart(_partition(_stripes([60, 60, 40, 40]), colors, {}), {(0, 1): 0.9})
        out, _info = design(part, {**base, "pal_apart": limit})
        fill = np.asarray(out["fill"], np.float64)
        return float(np.linalg.norm(fill[_region_at(out, 30)] - fill[_region_at(out, 90)]))

    assert gap(0.0) < 0.02
    assert gap(0.5) >= 0.025 - 1e-6


def test_cache_key_follows_pal_apart():
    from stage3.palette import key

    base = parse_params({"preset": "flat"})
    assert key({**base, "pal_apart": 0.0}) != key({**base, "pal_apart": 0.5})
    off = {**base, "palette_mode": "off"}
    assert key({**off, "pal_apart": 0.0}) != key({**off, "pal_apart": 0.5})
