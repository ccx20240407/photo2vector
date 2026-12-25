"""重切明暗（S-7，stage3/shading.py）：同一样东西里没有清楚边缘的明暗块丢掉，按大的受光面重切一两刀。小合成图。"""

import cv2
import numpy as np

from stage3 import draw_params, parse_params, shading
from stage3 import redraw as G
from tests.test_redraw import _scene

ON, OFF = {"gen_shade": 0.8, "gen_blade": 0.0}, {"gen_shade": 0.0, "gen_blade": 0.0}
GRID = np.mgrid[:480, :640]
WALL, GREEN, SKIN = (0.85, -0.03, -0.04), (-0.08, 0.10), (0.03, 0.05)


def _cloth(seed=0):
    """一只格子袖子：左边受光、右边背光，明暗是慢慢过渡的，上面又被格纹切成一片迷彩似的碎块。返回 (分区, 工作图, 袖子)。"""
    rng = np.random.default_rng(seed)
    yy, xx = GRID
    sleeve = (np.abs(xx - 320) <= 110) & (np.abs(yy - 240) <= 80)
    sway = cv2.GaussianBlur(rng.normal(size=xx.shape).astype(np.float32), (0, 0), 7.0)
    light = 0.62 - 0.0010 * (xx - 320) + 0.07 * sway / sway.std()  # 从左到右暗下去，加上格纹
    tone = np.digitize(light, [0.52, 0.62, 0.72])
    labels, colors = np.zeros(xx.shape, np.int32), [WALL]
    for k in range(4):
        count, parts = cv2.connectedComponents((sleeve & (tone == k)).astype(np.uint8), connectivity=4)
        for i in range(1, count):
            labels[parts == i] = len(colors)
            colors.append((0.47 + 0.1 * k, *GREEN))
    part, lab = _scene(labels, colors, noise=0.004, seed=seed)
    # 照片上没有清楚的分界：明度是连续的，还带着布纹
    weave = cv2.GaussianBlur(rng.normal(size=xx.shape).astype(np.float32), (0, 0), 1.0)
    lab[..., 0] = np.where(sleeve, light + 0.02 * weave / weave.std(), lab[..., 0]).astype(np.float32)
    return part, lab, sleeve


def _pieces(labels, where, least=20):
    ids, count = np.unique(labels[where], return_counts=True)
    return ids[count >= least]


def _main_two(labels, where):
    """最大的两片，和它们一共占了多少。"""
    ids, count = np.unique(labels[where], return_counts=True)
    top = np.argsort(-count)[:2]
    return ids[top], count[top].sum() / count.sum()


def _redrawn(part, lab, params, designed=None):
    return G.neaten(designed or part, part, part, lab, {"gen_level": 0.0, "gen_neat": 0, "gen_spots": 0.0, **params})


def test_a_patchy_sleeve_becomes_one_base_and_one_shadow():
    part, lab, sleeve = _cloth()
    assert len(_pieces(part["labels"], sleeve)) > 12
    out = _redrawn(part, lab, ON)
    ids = _pieces(out["labels"], sleeve, 400)
    assert 2 <= len(ids) <= 3  # 底色加影子；很大的一片可以再多一档
    assert np.isin(out["labels"][sleeve], ids).mean() > 0.99  # 只在外轮廓上剩一两粒碎屑
    middle = {int(k): np.nonzero((out["labels"] == k) & sleeve)[1].mean() for k in ids}
    order = sorted(middle, key=middle.get)
    # 从左到右一档比一档暗；颜色从原来配好的那几种里挑
    assert all(out["fill"][a][0] > out["fill"][b][0] + 0.05 for a, b in zip(order[:-1], order[1:]))
    right = order[-1]
    known = {tuple(np.round(c, 5)) for c in part["fill"]}
    assert all(tuple(np.round(out["fill"][k], 5)) in known for k in ids)
    # 分界是一条干脆的线：每一行只从亮换到暗一次
    rows = out["labels"][180:300, 215:425] == right
    assert np.mean(np.abs(np.diff(rows.astype(int), axis=1)).sum(axis=1) == 1) > 0.9
    # 外轮廓、墙一个像素都不动
    assert np.array_equal(out["labels"][~sleeve], part["labels"][~sleeve])
    assert not np.isin(out["labels"][sleeve], [0]).any()


def test_off_changes_nothing():
    part, lab, _sleeve = _cloth()
    assert _redrawn(part, lab, OFF) is part
    assert not shading.active(OFF) and shading.active(ON)


def test_straight_blade_cuts_a_straight_line():
    part, lab, sleeve = _cloth(3)
    yy, xx = GRID
    lab[..., 0] = np.where(sleeve, 0.62 - 0.0016 * (xx - 320) - 0.0012 * (yy - 240), lab[..., 0]).astype(np.float32)
    out = _redrawn(part, lab, {**ON, "gen_blade": 1.0})
    ids, share = _main_two(out["labels"], sleeve)
    assert share > 0.9
    dark, bright = sorted(ids, key=lambda k: out["fill"][k][0])
    ys, xs = np.nonzero((out["labels"][:, 1:] == dark) & (out["labels"][:, :-1] == bright))
    line = np.polyfit(ys, xs, 1)
    assert len(ys) > 60 and np.abs(xs - np.polyval(line, ys)).max() < 3.0


def _face():
    """一张脸：大块肤色上零星几处没有清楚边缘的东西（鼻尖、脸颊的高光，嘴）；再加两只边缘清楚的眼睛。"""
    yy, xx = np.mgrid[:260, :260]

    def spot(cx, cy, a, b):
        return ((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2 <= 1

    labels = np.zeros((260, 260), np.int32)
    colors = [WALL, (0.62, *SKIN), (0.72, *SKIN), (0.72, *SKIN), (0.52, *SKIN), (0.25, 0.01, 0.02), (0.25, 0.01, 0.02)]
    for k, shape in enumerate([(130, 130, 95, 115), (130, 140, 14, 18), (80, 155, 18, 14), (130, 195, 30, 9), (95, 100, 12, 8), (165, 100, 12, 8)], 1):
        labels[spot(*shape)] = k
    part, lab = _scene(labels, colors, noise=0.004)
    soft = cv2.GaussianBlur(np.array([c[0] for c in colors[:5]] + [0.62, 0.62], np.float32)[labels], (0, 0), 6.0)
    inside = (labels >= 1) & (labels <= 4)
    lab[..., 0] = np.where(inside & spot(130, 130, 85, 105), soft, lab[..., 0]).astype(np.float32)
    return part, lab


def test_a_plain_base_with_a_few_details_is_left_alone():
    part, lab = _face()
    assert _redrawn(part, lab, {"gen_shade": 1.0, "gen_blade": 0.0})["labels"].tolist() == part["labels"].tolist()


def test_clear_edges_and_other_things_stay():
    """同样是碎块：边缘清楚的（画出来的格子）不归到一起；色味不同的两样东西，中间的边再糊也不归到一起。"""
    yy, xx = np.mgrid[:200, :300]
    check = ((yy // 25 + xx // 25) % 2).astype(np.int32)
    labels = np.zeros((200, 300), np.int32)
    colors = []
    for k in range(2):
        count, parts = cv2.connectedComponents((check == k).astype(np.uint8), connectivity=4)
        for i in range(1, count):
            labels[parts == i] = len(colors)
            colors.append((0.5 + 0.2 * k, *GREEN))
    part, lab = _scene(labels, colors, noise=0.004)
    assert np.array_equal(_redrawn(part, lab, ON)["labels"], part["labels"])
    part, lab, sleeve = _cloth(5)
    labels = part["labels"].copy()
    pink = sleeve & (GRID[0] >= 240)
    colors = [tuple(c) for c in part["fill"]]
    for k in np.unique(labels[pink]):
        colors.append((colors[k][0], 0.12, 0.02))
        labels[pink & (labels == k)] = len(colors) - 1
    part, _lab = _scene(labels, colors, noise=0.004)
    lab[..., 1:] = np.where(pink[..., None], (0.12, 0.02), lab[..., 1:])
    out = _redrawn(part, lab, ON)
    top, bottom = _pieces(out["labels"], sleeve & ~pink), _pieces(out["labels"], pink)
    assert not set(top.tolist()) & set(bottom.tolist())
    assert (out["fill"][top][:, 1] < 0).all() and (out["fill"][bottom][:, 1] > 0).all()


def test_a_chain_of_greys_does_not_tie_white_to_black():
    """白眼珠、黑鼻子中间隔着一串一块比一块深的灰：两头不许连成一组。"""
    labels = np.repeat(np.minimum(np.arange(300) // 50, 5)[None], 120, axis=0).astype(np.int32)
    tones = [0.90, 0.74, 0.58, 0.42, 0.26, 0.12]
    part, lab = _scene(labels, [(t, 0.0, 0.0) for t in tones], noise=0.004)
    lab[..., 0] = cv2.GaussianBlur(lab[..., 0], (0, 0), 9.0)
    canvas = G._Canvas(part, G._cue_table(part, part, lab))
    evidence = G._edge_map(labels, lab, lambda item: item)
    for group in shading.groups(canvas, labels, evidence, [list(range(6))], shading._VAGUE):
        assert not {0, 5} <= set(group)


def test_cut_drops_crumbs_and_never_returns_more_pieces_than_asked():
    rng = np.random.default_rng(1)
    noise = cv2.GaussianBlur(rng.normal(size=(200, 200)).astype(np.float32), (0, 0), 9.0)
    mask = np.ones((200, 200), bool)
    mask[:, 95:105] = False  # 断成两截
    for most in (2, 3, 6):
        parts = shading.cut(0.5 + 0.15 * noise / noise.std(), mask, 1024, 0.0, most)
        assert (parts[~mask] == 0).all() and (parts[mask] > 0).all()
        assert 2 <= parts.max() <= max(most, 2)
    flat = shading.cut(np.full((60, 60), 0.5, np.float32), np.ones((60, 60), bool), 1024)
    assert flat.max() == 1  # 没有明暗：只有一个底色


def test_presets_and_old_scenes():
    for preset in ("illustration", "flat", "poster"):
        assert parse_params({"preset": preset})["gen_shade"] == 0.8
    assert parse_params({"preset": "flat", "photo_detail": 1})["gen_shade"] == 0.0  # 照片细节档要的就是细碎的色面
    assert parse_params(None)["gen_shade"] == 0.0
    old = {k: v for k, v in parse_params({"preset": "flat"}).items() if not k.startswith(("gen_shade", "gen_blade", "ink_"))}
    assert draw_params({"params": old})["gen_shade"] == 0.0  # 旧场景重画出来和当时一样
    assert draw_params({"params": old})["ink_ref"] == ""
