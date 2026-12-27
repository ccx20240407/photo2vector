"""概括乱处（S-16，stage3/masses.py）：乱的画成几大块，干净的不动，扎眼的留着；接进照草稿画。小合成图，不碰模型。"""

import cv2
import numpy as np
import pytest

import stage3
from color_space import srgb_to_oklab
from stage3 import masses as M
from stage3 import parse_params
from stage3 import sketch as K

WIDE, HIGH = 400, 300


def _lab(image):
    return srgb_to_oklab(np.asarray(image, np.float32) / 255.0).astype(np.float32)


def _thicket(seed=4, dark=(40, 60, 34), light=(150, 170, 96)):
    """一丛树叶：上面亮、下面暗，满是一两个像素的碎片（画布小，碎片也得小：抹多宽是按长边算的）。"""
    noise = np.random.default_rng(seed).normal(0, 1, (HIGH, WIDE)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 0.7)
    noise /= noise.std()
    lit = (np.linspace(0.9, -0.9, HIGH, dtype=np.float32)[:, None] + noise) > 0
    return np.where(lit[..., None], np.array(light), np.array(dark)).astype(np.uint8)


def _box(top=40, left=60, high=220, wide=280):
    mask = np.zeros((HIGH, WIDE), bool)
    mask[top : top + high, left : left + wide] = True
    return mask


def test_a_messy_thing_becomes_a_few_big_masses():
    mask, lab = _box(), _lab(_thicket())
    parts, kinds = M.masses(mask, lab, WIDE, 1.0)
    count = int(parts.max())
    assert np.array_equal(parts > 0, mask) and len(kinds) == count + 1 and 2 <= count <= 12 and len(set(kinds[1:].tolist())) <= 3
    whole = np.unique(np.floor(lab[mask] / 0.05), axis=0)
    assert len(whole) >= 2 and np.bincount(parts.ravel())[1:].min() >= M._CRUMB[1] * mask.sum()  # 没有零碎的
    top, bottom = np.zeros_like(mask), np.zeros_like(mask)
    top[45:80], bottom[215:255] = True, True
    light = np.array([lab[parts == k, 0].mean() if k else 0.0 for k in range(count + 1)])[parts]
    assert light[top & mask].mean() > light[bottom & mask].mean() + 0.1  # 哪边亮哪边暗还看得出


def test_a_clean_thing_is_left_alone():
    image = np.full((HIGH, WIDE, 3), (210, 120, 60), np.uint8)
    image[:, 180:] = (110, 56, 30)
    assert M.masses(_box(), _lab(image), WIDE, 1.0) is None  # 一刀影子
    assert M.masses(_box(), _lab(np.full((HIGH, WIDE, 3), 128, np.uint8)), WIDE, 1.0) is None  # 一种颜色


def test_stripes_are_not_a_mess():
    image = np.full((HIGH, WIDE, 3), (240, 236, 226), np.uint8)
    for left in range(60, 340, 40):
        image[:, left : left + 20] = (190, 40, 44)
    assert M.masses(_box(), _lab(image), WIDE, 1.0) is None


def test_small_things_and_zero_amount_are_skipped():
    lab = _lab(_thicket())
    assert M.masses(_box(100, 100, 20, 20), lab, WIDE, 1.0) is None and M.masses(_box(), lab, WIDE, 0.0) is None


def test_the_limit_moves_with_the_amount(monkeypatch):
    monkeypatch.setattr(M, "_order", lambda *_: 0.5)
    mask, lab = _box(), _lab(_thicket())
    assert M.masses(mask, lab, WIDE, 1.0) is None and M.masses(mask, lab, WIDE, 2.0) is not None


def test_a_red_cross_on_a_messy_wall_is_kept():
    image = _thicket(dark=(90, 88, 84), light=(196, 192, 184))
    image[120:160, 180:220] = (214, 28, 36)
    mask, lab = _box(), _lab(image)
    parts, kinds = M.masses(mask, lab, WIDE, 1.0)
    plain = np.where(mask, 1, 0)
    plain[120:160, 180:220] = 2
    out, names = M.with_loud(parts, kinds, plain, mask, lab, WIDE)
    cross = out[120:160, 180:220]
    assert np.array_equal(out > 0, mask) and len(names) == out.max() + 1 == len(np.unique(out))
    assert len(np.unique(cross)) == 1 and np.count_nonzero(out == cross[0, 0]) == cross.size  # 自成一块，颜色不和别的混
    assert names[cross[0, 0]] not in names[np.unique(out[(out != cross[0, 0]) & mask])]


def test_loud_covering_a_whole_mass_leaves_no_empty_number():
    mask = np.ones((60, 80), bool)
    parts = np.ones(mask.shape, np.int32)
    parts[:, 40:60] = 2
    lab = np.zeros((*mask.shape, 3), np.float32)
    lab[..., 0], lab[:, 40:60, 1] = 0.5, 0.2
    under = lab.copy()
    under[:, 40:60, 1] = 0.0
    plain = np.where(np.arange(80)[None] // 20 == 2, 2, 1) * np.ones(mask.shape, np.int64)
    out, names = M.with_loud(parts, np.array([0, 1, 2]), plain, mask, lab, 80)
    assert out.min() == 1 and len(names) == out.max() + 1


# ---------- 接进照草稿画 ----------


@pytest.fixture(scope="module")
def garden():
    """一堵干净的墙前面一大丛碎叶子。"""
    image = np.full((HIGH, WIDE, 3), (222, 214, 196), np.uint8)
    leaves = _box(60, 80, 200, 240)
    image[leaves] = _thicket()[leaves]
    plan = {"w": WIDE, "h": HIGH, "things": [
        {"name": "墙", "fill": "auto", "kind": "straight", "polys": [[[0, 0], [WIDE, 0], [WIDE, HIGH], [0, HIGH]]]},
        {"name": "树丛", "fill": "auto", "kind": "straight", "polys": [[[80, 60], [320, 60], [320, 260], [80, 260]]]}]}
    out = stage3.extract(_lab(image), [], {"preset": "flat"}, display_size=(WIDE, HIGH), source_rgb=image)
    return {**out, "sketch": K.check(plan)}


def _count(scene, **more):
    out = stage3.draw(scene, {"sketch": 1, **more})
    return sum(shape["layer"] == "树丛" for shape in out["shapes"]), out["svg_text"]


def test_drawing_uses_the_masses_and_can_be_switched_off(garden, monkeypatch):
    real, used = M.masses, []
    monkeypatch.setattr(M, "masses", lambda mask, lab, side, amount: used.append(real(mask, lab, side, amount)) or used[-1])
    broad, with_masses = _count(garden)
    assert any(item is not None for item in used) and 2 <= broad <= 12  # 亮的一块、暗的一块，不是一整片平均色，也不是一地碎片
    used.clear()
    _plain, without = _count(garden, sk_broad=0.0)
    assert not any(item is not None for item in used) and with_masses != without


def test_line_drawings_are_not_simplified(garden, monkeypatch):
    seen = []
    monkeypatch.setattr(K.silhouette, "inked", lambda _lab: True)
    monkeypatch.setattr(M, "masses", lambda _mask, _lab, _side, amount: seen.append(amount))
    _count(garden)
    assert seen and set(seen) == {0.0}


def test_the_switch_is_checked_and_belongs_to_the_drawing_layer():
    plain = parse_params({"preset": "flat"})
    assert plain["sk_broad"] == 1.0 and "sk_broad" in stage3.DRAW_KEYS
    assert parse_params({"preset": "flat", "sk_broad": 9})["sk_broad"] == K.SKETCH_RANGES["sk_broad"][1]
