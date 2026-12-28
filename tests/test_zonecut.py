"""沿颜色分区切（S-19，stage3/zonecut.py）：拉开对比的分区图、每张照片自己的比例、切格子，以及后面几步怎么用它。小合成图。"""

import cv2
import numpy as np
import pytest

import stage3
from color_space import srgb_to_oklab
from stage3 import figure, parse_params, redraw, tonesplit, zonecut, zones
from test_cutout import _extract

H, W = 240, 320


def _lab(rgb):
    return srgb_to_oklab(np.asarray(rgb, np.float32) / 255.0)


def _mean(values, mask):
    return values[mask].mean(axis=0)


def _face():
    """一张肤色的脸，上面一张红嘴，旁边贴着一个泡泡：下巴到泡泡是一段柔和的过渡。背景深蓝。返回 (照片, 脸, 嘴, 泡泡)。"""
    yy, xx = np.mgrid[:H, :W]
    face, lips, bubble = np.hypot(xx - 120, yy - 110) < 78, (np.abs(xx - 168) < 13) & (np.abs(yy - 128) < 8), np.hypot(xx - 222, yy - 142) < 42
    image = np.empty((H, W, 3), np.float32)
    image[:] = (40, 58, 84)
    image[face] = (212, 166, 144)
    image[bubble] = (178, 166, 196)
    image = cv2.GaussianBlur(image, (0, 0), 2.2)  # 交界是柔的：单看相邻几个像素，几乎没有台阶
    image[lips] = (190, 92, 92)
    image += np.random.default_rng(3).normal(size=(H, W, 1)) * 1.5
    return np.clip(image, 0, 255).astype(np.uint8), face & ~bubble & ~lips, lips, bubble


# ---------- 分区图 ----------


def test_near_colours_are_pulled_apart_and_light_is_not():
    """整张都是相近的颜色时，两种米色在分区图上也隔得远；同一种颜色只是亮一点暗一点，仍挨在一起。"""
    rgb = np.empty((90, 160, 3), np.float32)
    rgb[:, :80], rgb[:, 80:] = (176, 158, 138), (172, 150, 146)
    rgb[45:] *= 0.72
    values = zonecut.field(_lab(rgb), (0.05, 0.05, 0.1))
    a, b, dark = values[20, 30], values[20, 130], values[70, 30]
    apart = np.linalg.norm(a[:4] - b[:4])
    assert apart > 1.5 and np.linalg.norm(a[:4] - dark[:4]) < 0.4 * apart
    assert a[4] > dark[4] + 0.5 and values.shape == (90, 160, 5) and values.dtype == np.float32


def test_dark_corners_and_flat_pictures_stay_calm():
    """死黑的地方颜色不可信，往灰里收；整张一个颜色、一两个像素大的图也不出错。"""
    rgb = np.empty((40, 60, 3), np.float32)
    rgb[:, :30], rgb[:, 30:] = (3, 0, 0), (0, 3, 1)
    values = zonecut.field(_lab(rgb), (0.03, 0.03, 0.06))
    assert np.linalg.norm(values[20, 10, :4] - values[20, 50, :4]) < 0.3
    for shape in ((40, 60), (1, 1), (2, 90), (7, 5)):
        labels, values, scale = zonecut.cut(_lab(np.full((*shape, 3), (120, 90, 200), np.uint8)))
        assert labels.shape == shape and labels.min() == 0 and labels.max() == len(np.unique(labels)) - 1
        assert np.isfinite(values).all() and all(value > 0 for value in scale)


def test_each_picture_has_its_own_measure():
    """淡的照片自动放大，浓的不放大：两张构图一样、只是浓淡不同的图，差多少算「两个颜色」跟着变。"""
    rgb = np.full((180, 240, 3), 128.0, np.float32)
    rgb[40:140, 40:110] += (26, -10, -14)
    rgb[40:140, 130:200] += (-14, 6, 24)
    rgb = cv2.GaussianBlur(rgb, (0, 0), 1.6)  # 照片的边都有一点软
    weak = zonecut.cut(_lab(128 + (rgb - 128) * 0.12))[2]
    strong = zonecut.cut(_lab(128 + (rgb - 128) * 2.0))[2]
    assert weak[0] < 0.7 * strong[0] and strong[0] <= 0.116 and weak[0] >= 0.02


def test_cells_follow_the_zones():
    image, face, lips, bubble = _face()
    labels, _values, _scale = zonecut.cut(_lab(image))
    inner = {name: cv2.erode(mask.astype(np.uint8), np.ones((5, 5))) > 0 for name, mask in (("face", face), ("lips", lips), ("bubble", bubble))}
    owned = {name: set(np.unique(labels[mask]).tolist()) for name, mask in inner.items()}
    assert not owned["face"] & owned["lips"] and not owned["face"] & owned["bubble"] and not owned["lips"] & owned["bubble"]
    assert len(np.unique(labels[inner["face"]])) < 0.4 * inner["face"].sum() / 10  # 平的地方并掉了一大半，不是一地小格
    again = zonecut.cut(_lab(image))[0]
    assert (again == labels).all()


def test_more_weight_keeps_more_colours_apart():
    image = _face()[0]
    counts = [zonecut.cut(_lab(image), weight)[0].max() for weight in (0.4, 1.0, 2.0)]
    assert counts[0] <= counts[1] <= counts[2] and counts[0] < counts[2]
    one, two = (zonecut.cut(_lab(image), weight)[2] for weight in (1.0, 2.0))
    assert two[0] < one[0] and two[2] == pytest.approx(one[2], rel=0.2)  # 只加颜色的分量，明暗的比例不动


def test_edges_lie_on_the_border_between_zones():
    rgb = np.full((100, 140, 3), (150, 120, 100), np.uint8)
    rgb[:, 70:] = (100, 130, 150)
    values = zonecut.field(_lab(rgb), (0.05, 0.05, 0.1))
    across, down = zonecut.edges(values)
    assert across.shape == (100, 139) and down.shape == (99, 140)
    assert across[:, 69].all() and not across[:, :60].any() and not across[:, 80:].any() and not down.any()
    jump = zonecut.jump(values[..., :4])
    assert jump[50, 70] > 0.4 * np.linalg.norm(values[50, 20, :4] - values[50, 120, :4]) and jump[50, 20] < 0.05


def test_clear_goes_from_no_to_yes():
    assert zonecut.clear(0.0) == zonecut.clear(zonecut.APART[0]) == 0.0 and zonecut.clear(zonecut.APART[1]) == zonecut.clear(9.0) == 1.0
    assert 0.0 < zonecut.clear(0.7) < 1.0 and zonecut.clear(0.02, 0.01, 0.03) == pytest.approx(0.5)


# ---------- 提取 ----------


def test_chin_does_not_run_into_the_bubble():
    """泡泡糖那张的毛病：下巴顺着柔和的过渡，一格一格并进泡泡。照颜色分区切就不会。"""
    image, face, lips, bubble = _face()
    scene = _extract(image)
    labels = np.asarray(scene["partition"]["labels"])
    chin = cv2.dilate(bubble.astype(np.uint8), np.ones((11, 11))).astype(bool) & face & (cv2.dilate(bubble.astype(np.uint8), np.ones((7, 7))) == 0)
    core = cv2.erode(bubble.astype(np.uint8), np.ones((9, 9))) > 0
    assert chin.sum() > 60 and not set(np.unique(labels[chin])) & set(np.unique(labels[core]))
    assert len(scene["partition"]["extraction"]["zone_scale"]) == 3


def test_only_the_cutout_preset_uses_it_and_grey_photos_do_not():
    assert {name: parse_params({"preset": name})["ts_zone"] for name in ("faithful", "illustration", "flat", "poster", "cutout")} == {
        "faithful": 0.0, "illustration": 0.0, "flat": 0.0, "poster": 0.0, "cutout": 1.0}
    assert "ts_zone" in stage3.EXTRACT_KEYS and parse_params({"ts_zone": 7})["ts_zone"] == tonesplit.TS_RANGES["ts_zone"][1]
    image = _face()[0]
    grey = np.repeat(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)
    for photo, preset in ((image, "flat"), (grey, "cutout")):
        scene = _extract(photo, preset)
        assert "zone_scale" not in scene["partition"]["extraction"] and zonecut.of(scene) is None
    old, new = (_extract(grey, "cutout", ts_zone=weight)["partition"]["labels"] for weight in (0.0, 1.0))
    assert (old == new).all()


# ---------- 后面几步 ----------


def test_the_drawing_step_sees_the_same_zones(tmp_path):
    """绘制层照存下来的比例重算分区图，和切的时候用的是同一张；存盘再读也一样。"""
    image = _face()[0]
    scene = _extract(image)
    values = zonecut.of(scene)
    _labels, cut, scale = zonecut.cut(np.asarray(scene["lab"], np.float32))
    assert scale == scene["partition"]["extraction"]["zone_scale"] and np.allclose(values, cut, rtol=2e-3, atol=2e-3)
    stage3.save_scene(scene, tmp_path / "a.npz")
    assert stage3.draw(stage3.load_scene(tmp_path / "a.npz"))["svg_text"] == stage3.draw(scene)["svg_text"]


def test_lips_stay_and_the_base_is_not_recoloured_first(monkeypatch):
    """底稿先不配色：几种颜色配成一种，会把分区认出来的两块又合成一块。画完嘴还在，颜色总数照样低于 24。"""
    image, _face_, lips, _bubble = _face()
    scene = _extract(image)
    seen = {}
    real = stage3.design_palette
    monkeypatch.setattr(stage3, "design_palette", lambda partition, params: seen.update(params) or real(partition, params))
    drawn = stage3.draw(scene)
    assert seen["palette_mode"] == "off" and seen["pal_fuse"] > 0 and len(drawn["palette"]) < 24  # 平滑处、纹理里的碎块照样并
    stage3.draw(scene, {"cut_merge": 0.0, "scheme": 0.0})
    assert seen["palette_mode"] == "design"  # 关掉剪影平涂，配色照旧
    from metrics.render import render

    picture = render(drawn["svg_text"], (W, H)).astype(float)
    red = picture[lips].mean(axis=0) - picture[cv2.dilate(lips.astype(np.uint8), np.ones((25, 25))).astype(bool) & _face_].mean(axis=0)
    assert red[1] < -30 and red[0] > red[1] + 20


def test_spots_of_two_zones_are_two_things_only_when_the_eye_can_tell():
    """收拾明暗时，分属两个颜色区的两块当作两样东西；照片上几乎看不出差别的（脸上的花斑，被放大了）不算。"""
    labels = np.zeros((60, 80), np.int64)
    labels[:, 40:] = 1
    zone = np.zeros((60, 80, 5), np.float32)
    zone[:, 40:, 0] = 2.0  # 分区图上差得很远

    def apart(tint):
        fill = np.array([[0.6, 0.02, 0.02], [0.6, 0.02 + tint, 0.02]])
        part = {"labels": labels, "area": np.array([2400, 2400]), "fill": fill, "saliency": np.full(2, 0.3)}
        table = redraw._cue_table(part, part, fill[labels].astype(np.float32))
        return redraw._Canvas(part, table, zone).apart(0, 1), redraw._Canvas(part, table).apart(0, 1)

    faint, plain = apart(0.008)
    assert faint == pytest.approx(plain)
    clear, _plain = apart(0.04)
    assert clear == 1.0


def _seen(rgb):
    lab = _lab(rgb)
    scene = {"lab": lab, "saliency": np.full(lab.shape[:2], 0.3, np.float32), "measured": [], "work_size": {"width": lab.shape[1], "height": lab.shape[0]}}
    return {**zones.maps(scene), "zone": zonecut.field(lab, (0.03, 0.03, 0.06))[..., : zonecut.COLORS]}


def test_a_mouth_wrapped_in_a_face_is_harder_to_merge_than_a_patch_at_its_side(monkeypatch):
    """同样大小、同样颜色的一小块：整个被脸包住的是嘴，留着；大半挨着别处的只是一片杂色，照常并。"""
    labels = np.zeros((160, 200), np.int64)
    rgb = np.full((160, 200, 3), (206, 160, 140), np.float32)
    rgb[:, 120:], labels[:, 120:] = (60, 64, 70), 1
    rgb[70:82, 50:70], labels[70:82, 50:70] = (198, 142, 132), 2
    graph, much = zones.Graph(labels, _seen(cv2.GaussianBlur(rgb, (0, 0), 1.5))), zones.FEATURE

    def cost(feature):
        monkeypatch.setattr(zones, "FEATURE", feature)
        return zones.join(graph, 99.0)(0, 2)

    assert cost(much) > 2.0 * cost(0.0) > 0
    graph.around[2] *= 4.0  # 换成大半条边都挨着别的东西
    assert cost(much) == cost(0.0)


def test_blocks_of_two_zones_are_not_merged_however_hard_we_try():
    rgb = np.full((120, 180, 3), (206, 160, 140), np.uint8)
    rgb[:, 90:] = (184, 168, 196)
    labels = np.zeros((120, 180), np.int64)
    labels[:, 45:90], labels[:, 90:] = 1, 2
    merged = zones.refine(labels, _seen(rgb), 2.4)
    assert merged[10, 10] == merged[10, 60] != merged[10, 150]


# ---------- 剪影照颜色改正 ----------


def _sides(colours, boxes, front, size=(120, 200)):
    """几块颜色 → (标签图, 改正后的 front)。boxes：第 1 块起各在哪；第 0 块是铺满的背景。"""
    labels = np.zeros(size, np.int64)
    rgb = np.empty((*size, 3), np.uint8)
    rgb[:] = colours[0]
    for k, box in enumerate(boxes, 1):
        labels[box], rgb[box] = k, colours[k]
    return labels, figure.sides(labels, np.array(front), zonecut.field(_lab(rgb), (0.05, 0.05, 0.1)))


def test_a_leg_of_the_same_brown_comes_back_even_when_it_does_not_touch():
    brown, wall = (120, 70, 40), (150, 158, 164)
    seat, front_leg, back_leg = np.s_[60:120, 80:320], np.s_[120:220, 100:107], np.s_[128:212, 240:247]
    _labels, front = _sides([wall, brown, brown, brown], [seat, front_leg, back_leg], [False, True, False, False], (240, 400))
    assert front.tolist() == [False, True, True, True]


def test_a_shadow_or_a_patch_of_other_light_does_not_join():
    """墙上只是暗一点的一块不是手脚；比起主角更像背景的一圈亮边（夜景里的塔尖）也不是。"""
    brown, wall = (92, 58, 36), (150, 158, 164)
    _labels, front = _sides([wall, brown, (104, 110, 114), (178, 188, 200)], [np.s_[30:90, 60:140], np.s_[60:80, 140:158], np.s_[24:30, 90:110]],
                            [False, True, False, False])
    assert front.tolist() == [False, True, False, False]


def test_a_bit_of_sky_taken_by_mistake_goes_back():
    brown, sky = (120, 70, 44), (96, 132, 190)
    _labels, front = _sides([sky, brown, (98, 134, 191)], [np.s_[40:120, 60:140], np.s_[30:40, 90:104]], [False, True, True])
    assert front.tolist() == [False, True, False]


def test_background_masses_split_by_zone_not_by_light():
    """收背景：粉的晚霞和蓝灰的天，照片上只差一点点，留成两片；同一种蓝由浅到深，并成一片。"""
    rgb = np.empty((120, 200, 3), np.uint8)
    rgb[:40], rgb[40:80], rgb[80:] = (150, 160, 178), (170, 156, 170), (142, 152, 169)
    labels = np.zeros((120, 200), np.int64)
    labels[40:80], labels[80:] = 1, 2
    lab = _lab(rgb)
    pink = figure.ground(labels, np.zeros(3, bool), figure.far_view(lab, zonecut.field(lab, (0.02, 0.02, 0.06))), 0.001, None, 1)
    assert pink[10, 5] != pink[60, 5]
    rgb[40:80] = (146, 156, 173)
    lab = _lab(rgb)
    blue = figure.ground(labels, np.zeros(3, bool), figure.far_view(lab, zonecut.field(lab, (0.02, 0.02, 0.06))), 0.001, None, 1)
    assert blue.max() == 0
    assert np.allclose(figure.far_view(lab), lab * [0.9, 1.9, 1.9])


def test_sky_and_cloud_of_opposite_hues_do_not_average_into_mud():
    """蓝灰的天和粉的云：并在一起平均出来是灰的，配色一提就成了棕的天。色相转过去了就不并；同一种蓝由浅到深不算转。"""
    labels = np.zeros((100, 160), np.int64)
    labels[50:] = 1
    rgb = np.empty((100, 160, 3), np.uint8)
    rgb[:50], rgb[50:] = (120, 134, 158), (168, 128, 128)
    view, front = np.zeros((100, 160, 1), np.float32), np.zeros(2, bool)  # 只剩色相这一条理由
    assert figure.ground(labels, front, view, 0.002, None, 1).max() == 0
    assert figure.ground(labels, front, view, 0.002, None, 1, _lab(rgb)).max() == 1
    rgb[50:] = (76, 88, 110)
    assert figure.ground(labels, front, view, 0.002, None, 1, _lab(rgb)).max() == 0
