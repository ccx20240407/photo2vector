"""重绘概括（S-2，stage3/redraw.py）：并成大块、两样东西不并、每样东西少档明暗、清楚的边不挪、固有色取占主导的那种。
小合成图，几秒内跑完。"""

import copy

import cv2
import numpy as np
import pytest

from stage3 import cues, parse_params
from stage3 import redraw as G
from stage3.edge_routing import lab_to_hex
from stage3.palette import _Fidelity, PAL_DEFAULTS, _make_room, design
from stage3.palette import _Keeps

POSTER = parse_params({"preset": "poster"})


def _scene(labels, colors, noise=0.0, ink=None, sal=0.3, seed=0, stored=True):
    """标签图 + 每块的颜色 → (分区, 工作图)。ink：线稿；stored：像提取那样把线索累计量记下来。"""
    labels = np.asarray(labels, np.int32)
    n = int(labels.max()) + 1
    fill = np.asarray(colors, np.float32)
    lab = fill[labels] + np.random.default_rng(seed).normal(0, noise, labels.shape + (3,)).astype(np.float32)
    lab = np.ascontiguousarray(lab, dtype=np.float32)
    found = cues.table(labels, cues.fields(lab), ink)
    step = cues.steps(found, labels, lab)
    part = cues.odds(cues.features(found, step))
    bounds = [{"a": int(a), "b": int(b), "type": "material", "length": float(e[0]), "edge_px": float(e[0]), "supported_px": float(e[2]),
               "support": float(e[2] / e[0]), "apart": float(p), "apart_px": float(p * e[0])}
              for (a, b), e, p in zip(found.pairs.tolist(), found.edge, part)]
    area = np.bincount(labels.ravel(), minlength=n).astype(np.float64)
    extraction = {
        "regions": [{"id": i, "kind": "material", "material": i, "layer": "base", "parent": -1, "detail_level": 0,
                     "lab": [float(v) for v in fill[i]], "area": float(area[i])} for i in range(n)],
        "boundaries": bounds, "materials": n, "shade_parts": 0, "details": 0,
    }
    if stored:
        extraction["cues"] = {"node": found.node, "pairs": found.pairs, "edge": np.column_stack([found.edge, step * found.edge[:, 0]])}
    return {
        "labels": labels, "fill": fill, "mean": fill.copy(), "area": area, "saliency": np.full(n, sal, np.float32),
        "chroma": np.hypot(fill[:, 1], fill[:, 2]).astype(np.float32), "hex": [lab_to_hex(c) for c in fill], "palette": [],
        "previews": {}, "region_count": n, "extraction": extraction,
    }, lab


def _redraw(scene, **params):
    partition, lab = scene
    return G.generalise(partition, partition, lab, {**POSTER, **params})


def _patchwork(seed=0, noise=0.01):
    """随机拼块：几十块颜色各异的小方块，铺在两大块底色上。"""
    rng = np.random.default_rng(seed)
    labels = np.zeros((160, 220), np.int32)
    labels[:, 110:] = 1
    colors = [(0.75, 0.02, 0.05), (0.45, -0.04, -0.06)]
    for _ in range(40):
        x, y, w, h = int(rng.integers(0, 200)), int(rng.integers(0, 145)), int(rng.integers(5, 24)), int(rng.integers(5, 24))
        labels[y : y + h, x : x + w] = len(colors)
        colors.append((float(rng.uniform(0.2, 0.9)), float(rng.uniform(-0.1, 0.1)), float(rng.uniform(-0.1, 0.1))))
    ids, flat = np.unique(labels, return_inverse=True)
    return _scene(flat.reshape(labels.shape), np.array(colors)[ids], noise, seed=seed)


def test_level_zero_returns_the_same_partition():
    scene = _patchwork()
    assert _redraw(scene, gen_level=0.0) is scene[0]


def test_higher_level_never_leaves_more_blocks_and_input_is_untouched():
    scene = _patchwork()
    before = copy.deepcopy(scene[0])
    counts = [_redraw(scene, gen_level=v)["region_count"] for v in (0.1, 0.3, 0.5, 0.8)]
    assert counts == sorted(counts, reverse=True)
    assert counts[0] <= before["region_count"] and counts[-1] < counts[0]
    np.testing.assert_array_equal(scene[0]["labels"], before["labels"])
    np.testing.assert_array_equal(scene[0]["fill"], before["fill"])
    assert scene[0]["extraction"]["boundaries"] == before["extraction"]["boundaries"]


def test_result_is_consistent():
    """区域、边界、面积三处对得上：边界正好是标签图上相邻的那些对，长度是像素对数。"""
    out = _redraw(_patchwork(3))
    alive = np.flatnonzero(out["area"] > 0)
    assert set(np.unique(out["labels"])) == set(alive.tolist()) == {item["id"] for item in out["extraction"]["regions"]}
    assert out["region_count"] == len(alive)
    pairs = {}
    for a, b in ((out["labels"][:, :-1], out["labels"][:, 1:]), (out["labels"][:-1], out["labels"][1:])):
        edge = a != b
        for x, y in zip(a[edge].tolist(), b[edge].tolist()):
            key = (min(x, y), max(x, y))
            pairs[key] = pairs.get(key, 0) + 1
    assert {(item["a"], item["b"]): item["length"] for item in out["extraction"]["boundaries"]} == pairs


def test_scene_without_stored_cues_gives_the_same_redraw():
    """旧场景没有记线索累计量：用工作图现算，结果一样。"""
    labels, colors = _patchwork(5)[0]["labels"], _patchwork(5)[0]["fill"]
    new, old = _redraw(_scene(labels, colors)), _redraw(_scene(labels, colors, stored=False))
    np.testing.assert_array_equal(new["labels"], old["labels"])
    np.testing.assert_allclose(new["fill"], old["fill"])


def test_similar_colours_of_two_things_stay_apart():
    """米白的手举在浅蓝的天前面，边上有线稿：颜色再接近也不并，配色后也看得出分别。"""
    labels = np.zeros((160, 220), np.int32)
    labels[90:] = 1
    labels[30:120, 60:90] = 2
    ink = np.zeros(labels.shape, bool)
    ink[28:122, 58:92] = True
    ink[33:117, 63:87] = False
    scene = _scene(labels, [(0.85, -0.005, -0.035), (0.55, 0.03, 0.08), (0.90, 0.014, 0.017)], 0.004, ink)
    out = _redraw(scene, gen_level=0.5)
    assert out["labels"][40, 75] != out["labels"][40, 20]
    drawn, _info = design(out, {**POSTER, "pal_fuse": 1e-6})
    hand, sky = drawn["fill"][drawn["labels"][40, 75]], drawn["fill"][drawn["labels"][40, 20]]
    assert np.linalg.norm(hand - sky) > 0.03


@pytest.mark.parametrize("tones", [1, 2])
def test_one_thing_gets_few_tones(tones):
    """一件格子外套（同一色相、四种深浅、有纹理）：画完最多 tones 档颜色，挨着的同档并成一块。"""
    rng = np.random.default_rng(2)
    labels = np.kron(rng.integers(0, 4, (8, 10)), np.ones((18, 20), int)).astype(np.int32)
    colors = [(v, -0.07, 0.09) for v in (0.42, 0.47, 0.70, 0.75)]
    out = _redraw(_scene(labels, colors, 0.03), gen_tones=tones)
    alive = out["area"] > 0
    assert len({out["hex"][i] for i in np.flatnonzero(alive)}) <= tones


def test_thin_crisp_bars_survive():
    """光斑打在墙上（同一面墙的受光和暗部，边很清楚）：窗格之间的细木条不断，边不挪。"""
    labels = np.zeros((240, 320), np.uint8)
    for row in range(2):
        for col in range(3):
            x, y = 40 + col * 80 - row * 30, 30 + row * 95
            cv2.fillPoly(labels, [np.array([(x + 30, y), (x + 98, y), (x + 68, y + 85), (x, y + 85)])], 1 + row * 3 + col)
    colors = [(0.38, 0.12, 0.07)] + [(0.78, 0.09, 0.08)] * 6
    out = _redraw(_scene(labels, colors, 0.004), gen_level=0.5)
    wall = out["labels"] == out["labels"][5, 5]
    truth = labels == 0
    assert np.count_nonzero(wall != truth) / truth.size < 0.01


def test_blurry_tone_edge_is_simplified_but_the_outline_is_not():
    """同一件衣服里参差的明暗交界理顺（变短），衣服的外轮廓一个像素都不动。"""
    rng = np.random.default_rng(1)
    labels = np.zeros((220, 300), np.int32)
    labels[30:190, 40:260] = 1
    wave = np.repeat(rng.integers(-9, 10, 40), 6)[:220]
    for k, x in enumerate(range(40, 260)):
        labels[30 : 110 + wave[k], x] = 2
    colors = [(0.85, 0.0, 0.0), (0.50, -0.06, 0.08), (0.64, -0.06, 0.08)]
    scene = _scene(labels, colors, 0.05)
    out = G._calm_tones(labels, [[1, 2]], set(), scene[1])

    def edge(image):
        return int(np.count_nonzero((image[:-1] != image[1:]) & (image[:-1] > 0) & (image[1:] > 0))
                   + np.count_nonzero((image[:, :-1] != image[:, 1:]) & (image[:, :-1] > 0) & (image[:, 1:] > 0)))

    np.testing.assert_array_equal(out == 0, labels == 0)
    assert edge(out) < 0.75 * edge(labels)
    assert abs(np.count_nonzero(out == 1) - np.count_nonzero(labels == 1)) < 0.05 * np.count_nonzero(labels == 1)


def test_drawn_tone_edge_does_not_move():
    """交界压着线稿（眼眶、眉毛）：列进 drawn 的不挪。"""
    labels = np.zeros((120, 160), np.int32)
    labels[20:100, 20:140] = 1
    labels[20:60, 20:140] = 2
    labels[54:60, 20:140:6] = 1  # 梳齿状的交界
    labels[54:60, 21:140:6] = 1
    lab = _scene(labels, [(0.8, 0, 0), (0.5, 0.05, 0.05), (0.6, 0.05, 0.05)], 0.05)[1]
    kept = G._calm_tones(labels, [[1, 2]], {(1, 2)}, lab)
    np.testing.assert_array_equal(kept, labels)
    assert np.any(G._calm_tones(labels, [[1, 2]], set(), lab) != labels)


def test_sliver_between_two_things_goes_to_the_closer_side():
    """两块之间一条细细的、颜色夹在中间的过渡带：并给颜色更近的一侧。"""
    labels = np.zeros((160, 200), np.int32)
    labels[:, 100:101] = 1
    labels[:, 101:] = 2
    colors = [(0.30, 0.0, 0.0), (0.66, 0.05, 0.02), (0.80, 0.07, 0.03)]
    out = _redraw(_scene(labels, colors, 0.003), gen_level=0.2)
    assert out["area"][1] == 0
    assert out["labels"][80, 100] == out["labels"][80, 180] != out["labels"][80, 20]


def test_local_colour_is_the_dominant_one_not_the_average():
    """绿车顶上有白圈和火焰：并成一块后是绿的，不是平均出来的灰。"""
    labels = np.zeros((40, 100), np.int32)
    labels[:, 60:85] = 1
    labels[:, 85:] = 2
    green = (0.45, -0.09, 0.05)
    partition, lab = _scene(labels, [green, (0.95, 0.0, 0.0), (0.65, 0.14, 0.11)])
    canvas = G._Canvas(partition, G._cue_table(partition, partition, lab))
    whole = canvas.unite(canvas.unite(0, 1), 2)
    np.testing.assert_allclose(canvas.paint(whole), green, atol=1e-6)
    assert np.linalg.norm(np.array(canvas.mean(whole)) - green) > 0.1


def test_pure_texture_is_not_flattened_to_a_blank():
    """整张都是草地：概括到最狠也还留着几块。"""
    rng = np.random.default_rng(7)
    noise = cv2.GaussianBlur(rng.normal(size=(200, 260)).astype(np.float32), (0, 0), 6.0)
    count, labels = cv2.connectedComponents((noise > np.quantile(noise, 0.7)).astype(np.uint8), connectivity=4)
    colors = [(0.45, -0.05, 0.06)] + [(0.45 + 0.1 * rng.random(), -0.05, 0.06) for _ in range(count - 1)]
    out = _redraw(_scene(labels, colors, 0.03), gen_level=1.0)
    assert out["region_count"] >= 2


def test_tint_limit_catches_what_the_hue_limit_misses():
    """米色配成浅蓝：两种都很淡，色相角的界限放过去了，色味界限拦得住；默认关闭时不拦。"""
    beige, pale_blue = np.array([[0.87, 0.012, 0.024]]), np.array([0.86, 0.001, -0.034])

    def broken(tint):
        opts = {**PAL_DEFAULTS, "pal_tint": tint, "pal_fid_de": 1.0, "pal_hue_tol": 180.0}
        return _Fidelity(beige, np.array([0.05]), np.array([0.3]), np.array([False]), [0], np.array([True]), opts).broken(0, pale_blue)

    assert "tint" in broken(0.04)
    assert "tint" not in broken(0.0)


def test_make_room_merges_the_closest_pair_only():
    """名额满了腾位置：并的是最像的一对，别的颜色原样；相邻要分得清的一对不许并。"""
    color = np.array([(0.50, 0.10, 0.02), (0.52, 0.10, 0.02), (0.50, -0.08, 0.05), (0.80, 0.0, 0.0)])
    n = len(color)
    opts = dict(PAL_DEFAULTS)
    share = np.full(n, 0.2)
    faithful = _Fidelity(color, share, np.full(n, 0.3), np.zeros(n, bool), list(range(n)), np.ones(n, bool), opts)

    def run(conflicts):
        entries = [{"lab": c.copy(), "weight": 0.2, "role": "lit", "family": 0} for c in color]
        entry_of = np.arange(n)
        keeps = _Keeps(color, share, [], conflicts, np.ones(n, bool), 100.0, opts)
        return _make_room(entries, entry_of, share, faithful, keeps), entry_of

    done, entry_of = run([])
    assert done and entry_of[0] == entry_of[1] and len(set(entry_of.tolist())) == 3
    done, entry_of = run([(0, 1, 50.0)])
    assert entry_of[0] != entry_of[1]


@pytest.mark.parametrize("seed", [9, 10, 11])
def test_poster_colours_stay_true_and_below_the_cap(seed):
    """四十来种随机颜色的画面（比照片难得多）：重绘后不超过 23 种，九成五以上的面积色味没有明显跑偏。"""
    out = _redraw(_patchwork(seed), gen_level=0.15)
    drawn, info = design(out, {**POSTER, "pal_fuse": 1e-6})
    assert len({drawn["hex"][i] for i in np.flatnonzero(drawn["area"] > 0)}) <= 23
    want, got = out["fill"][out["labels"]], drawn["fill"][drawn["labels"]]
    off = np.hypot(want[..., 1] - got[..., 1], want[..., 2] - got[..., 2])
    assert np.mean(off < 0.05) > 0.95
    assert off.mean() < 0.01
