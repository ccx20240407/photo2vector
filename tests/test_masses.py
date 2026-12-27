"""概括乱处（S-16，stage3/masses.py）：乱的画成几大块，干净的、花纹、本来就没几块的不动，扎眼的留着；接进照草稿画。小合成图，不碰模型。"""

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


def _thicket(seed=4, dark=(40, 60, 34), light=(150, 170, 96), clump=0.0):
    """一丛树叶：上面亮、下面暗，满是一两个像素的碎片（画布小，碎片也得小：抹多宽是按长边算的）。
    clump：掺进多少巴掌大的一团一团，照常分的时候才分得出很多块。"""
    dice = np.random.default_rng(seed)

    def leaves(size):
        noise = cv2.GaussianBlur(dice.normal(0, 1, (HIGH, WIDE)).astype(np.float32), (0, 0), size)
        return noise / noise.std()

    noise = (1.0 - clump) * leaves(0.7) + clump * leaves(8.0)
    slope = 0.6 if clump else 0.9
    lit = (np.linspace(slope, -slope, HIGH, dtype=np.float32)[:, None] + noise / noise.std()) > 0
    return np.where(lit[..., None], np.array(light), np.array(dark)).astype(np.uint8)


def _box(top=40, left=60, high=220, wide=280):
    mask = np.zeros((HIGH, WIDE), bool)
    mask[top : top + high, left : left + wide] = True
    return mask


def _crumbs(mask, lab, step=12):
    """照常分出来的块：这里拿小格子充当，要多碎有多碎。"""
    rows, cols = np.indices(mask.shape) // step
    parts = np.where(mask, rows * (WIDE // step + 1) + cols + 1, 0)
    left, parts = np.unique(parts, return_inverse=True)
    return parts.reshape(mask.shape), np.arange(len(left))


def _masses(mask, lab, amount=1.0, plain=None):
    parts, spots = _crumbs(mask, lab) if plain is None else plain
    return M.masses(mask, lab, WIDE, amount, parts, spots)


def test_a_messy_thing_becomes_a_few_big_masses():
    mask, lab = _box(), _lab(_thicket())
    parts, kinds, pure = _masses(mask, lab)
    count = int(parts.max())
    assert np.array_equal(parts > 0, mask) and len(kinds) == count + 1 and 2 <= count <= 12 and len(set(kinds[1:].tolist())) <= 3
    assert np.bincount(parts.ravel())[1:].min() >= M._CRUMB[1] * mask.sum()  # 没有零碎的
    top, bottom = np.zeros_like(mask), np.zeros_like(mask)
    top[45:80], bottom[215:255] = True, True
    light = np.array([np.median(lab[(parts == k) & pure, 0]) if k else 0.0 for k in range(count + 1)])[parts]
    assert light[top & mask].mean() > light[bottom & mask].mean() + 0.1  # 哪边亮哪边暗还看得出


def test_the_colour_of_a_mass_is_that_of_the_majority():
    """只看占多数的那种，不取平均：黑石头缝里的雪平均进来，黑就成了脏灰。"""
    mask, lab = _box(), _lab(_thicket(dark=(24, 22, 22), light=(240, 240, 240)))
    parts, _kinds, pure = _masses(mask, lab)
    dark = min(range(1, int(parts.max()) + 1), key=lambda k: lab[parts == k, 0].mean())
    here = parts == dark
    assert lab[here, 0].mean() > 0.3 > 0.25 > np.median(lab[here & pure, 0]) and 0.5 < pure[here].mean() < 1.0


def test_a_clean_thing_is_left_alone():
    image = np.full((HIGH, WIDE, 3), (210, 120, 60), np.uint8)
    image[:, 180:] = (110, 56, 30)
    assert _masses(_box(), _lab(image)) is None  # 一刀影子
    assert _masses(_box(), _lab(np.full((HIGH, WIDE, 3), 128, np.uint8))) is None  # 一种颜色


def test_a_thing_with_only_a_few_pieces_is_left_alone():
    """毛茸茸的，照常分却只有上下几条：本来就干净，不用再概括。"""
    mask, lab = _box(), _lab(_thicket())
    parts = np.where(mask, np.indices(mask.shape)[0] // 60 + 1, 0)
    assert 0.5 < M._crowd(parts, mask) < M._CROWDED and _masses(mask, lab, plain=(parts, np.arange(6))) is None
    assert _masses(mask, lab, amount=2.0, plain=(parts, np.arange(6))) is not None  # 力度大了就算


def test_patterns_are_not_a_mess():
    rows, cols = np.indices((HIGH, WIDE)) // 3
    check = np.where(((rows + cols) % 2 == 0)[..., None], (240, 236, 226), (30, 30, 34)).astype(np.uint8)
    mask, lab = _box(), _lab(check)
    assert M._regular(lab[..., 0], mask) > M._REPEAT > 0.3 > M._regular(_lab(_thicket())[..., 0], mask)
    assert _masses(mask, lab) is None
    assert M._regular(np.full(mask.shape, 0.5, np.float32), mask) == 0.0


def test_small_things_and_zero_amount_are_skipped():
    lab = _lab(_thicket())
    assert _masses(_box(100, 100, 20, 20), lab) is None and _masses(_box(), lab, amount=0.0) is None


def test_the_limit_moves_with_the_amount(monkeypatch):
    monkeypatch.setattr(M, "_order", lambda *_: 0.5)
    mask, lab = _box(), _lab(_thicket())
    assert _masses(mask, lab) is None and _masses(mask, lab, amount=2.0) is not None


def test_places_apart_are_judged_on_their_own():
    """背景里剩下的一块平地和一丛树叶不是一样东西：树叶概括，平地照旧，编号、归到哪一处都不变。"""
    image = np.full((HIGH, WIDE, 3), (120, 160, 210), np.uint8)
    left, right = _box(40, 20, 220, 150), _box(40, 230, 220, 150)
    image[left] = _thicket()[left]
    mask, lab = left | right, _lab(image)
    parts, spots = _crumbs(mask, lab)
    calm = np.where(right, np.where(np.indices(mask.shape)[0] < 150, 1, 2), 0)
    parts = np.where(right, calm, np.where(left, parts + 2, 0))
    out, group, pure = _masses(mask, lab, plain=(parts, np.concatenate([[0, 7, 7], spots[1:] + 100, [999, 999]])))
    assert np.array_equal(out > 0, mask) and len(np.unique(out[right])) == 2 and set(group[np.unique(out[right])].tolist()) == {7}
    assert len(np.unique(out[left])) <= 12 and pure[right].all() and not set(group[np.unique(out[left])].tolist()) & {7}


def test_an_animal_is_never_simplified():
    """同样一片乱毛，是猫就照常画：花纹、眼睛正是要看的。"""
    image, mask = _thicket(), _box()
    lab = _lab(image)
    source, evidence = _crumbs(mask, lab)[0], np.full(mask.shape, 5.0, np.float32)
    thing = {"name": "bush", "fill": "auto"}
    plain = K._pieces(thing, mask, lab, source, evidence, WIDE, 0.0, 1.0, 0.0)[0].max()
    assert K._pieces(thing, mask, lab, source, evidence, WIDE, 0.0, 1.0, 1.0)[0].max() < 0.5 * plain
    assert K._pieces({**thing, "name": "persian cat"}, mask, lab, source, evidence, WIDE, 0.0, 1.0, 1.0)[0].max() == plain


def test_wheels_are_kept():
    """圆整、深浅又差得明显的一块留着：没了轮子就看不出是车。歪歪扭扭的一条、差得不明显的不留。"""
    wheel, worm, faint = (np.zeros((120, 200), np.uint8) for _ in range(3))
    cv2.circle(wheel, (50, 70), 14, 1, -1)
    cv2.polylines(worm, [np.array([[90, 100], [105, 60], [120, 100], [135, 60]])], False, 1, 4)
    cv2.circle(faint, (170, 60), 14, 1, -1)
    assert M._round(wheel > 0) and not M._round(worm > 0)
    mask = np.ones(wheel.shape, bool)
    lab = np.zeros((*mask.shape, 3), np.float32)
    lab[..., 0] = 0.25 + 0.22 * (wheel + worm) + 0.1 * faint
    plain = 1 + wheel.astype(int) + 2 * worm + 3 * faint
    out, names, pure = M._loud(np.ones(mask.shape, np.int64), np.array([0, 1]), mask.copy(), plain, mask, lab, 200)
    assert out.max() == 2 and np.array_equal(out == 2, wheel > 0) and names.tolist() == [0, 1, 2] and pure.all()


def test_a_red_cross_on_a_messy_wall_is_kept():
    image = _thicket(dark=(90, 88, 84), light=(196, 192, 184))
    image[120:160, 180:220] = (214, 28, 36)
    mask, lab = _box(), _lab(image)
    parts, spots = _crumbs(mask, lab)
    parts[120:160, 180:220] = parts.max() + 1
    left, parts = np.unique(parts, return_inverse=True)
    out, names, pure = _masses(mask, lab, plain=(parts.reshape(mask.shape), np.arange(len(left))))
    cross = out[120:160, 180:220]
    assert np.array_equal(out > 0, mask) and len(names) == out.max() + 1 == len(np.unique(out))
    assert len(np.unique(cross)) == 1 and np.count_nonzero(out == cross[0, 0]) == cross.size and pure[120:160, 180:220].all()  # 自成一块，颜色不和别的混
    assert names[cross[0, 0]] not in names[np.unique(out[(out != cross[0, 0]) & mask])]


# ---------- 接进照草稿画 ----------


@pytest.fixture(scope="module")
def garden():
    """一堵干净的墙前面一大丛碎叶子。"""
    image = np.full((HIGH, WIDE, 3), (222, 214, 196), np.uint8)
    leaves = _box(60, 80, 200, 240)
    image[leaves] = _thicket(clump=0.6)[leaves]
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
    monkeypatch.setattr(M, "masses", lambda *given: used.append(real(*given)) or used[-1])
    broad, with_masses = _count(garden)
    assert any(item is not None for item in used) and 2 <= broad <= 12  # 亮的一块、暗的一块，不是一整片平均色，也不是一地碎片
    used.clear()
    _plain, without = _count(garden, sk_broad=0.0)
    assert not any(item is not None for item in used) and with_masses != without


def test_line_drawings_are_not_simplified(garden, monkeypatch):
    seen = []
    monkeypatch.setattr(K.silhouette, "inked", lambda _lab: True)
    monkeypatch.setattr(M, "masses", lambda _mask, _lab, _side, amount, *_plain: seen.append(amount))
    _count(garden)
    assert seen and set(seen) == {0.0}


def test_the_switch_is_checked_and_belongs_to_the_drawing_layer():
    plain = parse_params({"preset": "flat"})
    assert plain["sk_broad"] == 1.0 and "sk_broad" in stage3.DRAW_KEYS
    assert parse_params({"preset": "flat", "sk_broad": 9})["sk_broad"] == K.SKETCH_RANGES["sk_broad"][1]
