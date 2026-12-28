"""剪影平涂（S-18，stage3/cutout.py）：整条画法接进绘制层。小合成照片，不用任何模型。"""

import copy
import re

import cv2
import numpy as np
import pytest

import stage3
from color_space import srgb_to_oklab
from stage3 import DRAW_KEYS, EXTRACT_KEYS, cutout, inks, parse_params, scheme, silhouette

W, H = 420, 320


def _photo():
    """虚掉的三色背景前面一只对着焦的壶：左亮右暗，带一只眼睛似的圆点；壶身压着画面下边。返回 (照片, 壶在哪)。"""
    dice = np.random.default_rng(1)
    image = np.empty((H, W, 3), np.float32)
    image[:] = (150, 160, 170)
    image[:, 250:] = (120, 135, 150)
    image[230:] = (110, 100, 84)
    image = cv2.GaussianBlur(image, (0, 0), 14.0)
    for x, y, r in ((60, 60, 26), (350, 90, 30), (330, 270, 24), (40, 280, 22)):  # 背景里的光斑
        cv2.circle(image, (x, y), r, (178, 176, 166), -1)
    image = cv2.GaussianBlur(image, (0, 0), 6.0)
    pot = np.zeros((H, W), np.uint8)
    cv2.ellipse(pot, (200, 190), (80, 100), 0, 0, 360, 1, -1)
    pot[190:, 130:270] = 1
    pot = pot > 0
    body = np.where((np.arange(W) < 215)[None, :, None], (176, 92, 60), (112, 54, 36)).astype(np.float32)
    grain = cv2.GaussianBlur(dice.normal(size=(H, W)).astype(np.float32), (0, 0), 0.9)
    image = np.where(pot[..., None], body + (12.0 * grain / grain.std())[..., None], image)
    cv2.circle(image, (170, 150), 14, (24, 24, 30), -1)
    return np.clip(image, 0, 255).astype(np.uint8), pot


def _extract(image, preset="cutout", raw=True, **more):
    return stage3.extract(srgb_to_oklab(image.astype(np.float32) / 255.0), [], {"preset": preset, **more}, display_size=(image.shape[1], image.shape[0]),
                          **({"source_rgb": image} if raw else {}))


@pytest.fixture(scope="module")
def pot():
    return _photo()[1]


@pytest.fixture(scope="module")
def scene():
    return _extract(_photo()[0])


@pytest.fixture(scope="module")
def drawn(scene):
    return stage3.draw(scene)


def _groups(svg):
    """SVG 里各组的色块：{组名: [颜色…]}。"""
    return {name: re.findall(r'<path[^>]*fill="(#[0-9a-f]{6})"', body) for name, body in re.findall(r'(?s)<g id="([^"]+)"[^>]*>(.*?)</g>', svg)}


# ---------- 参数 ----------


def test_preset_is_the_flat_one_cut_along_the_zones_and_redrawn():
    flat, cut = parse_params({"preset": "flat"}), parse_params({"preset": "cutout"})
    assert [key for key in EXTRACT_KEYS if cut[key] != flat[key]] == ["ts_zone"]
    assert {key for key in cut if cut[key] != flat[key]} == {"preset", "cut_merge", "scheme", "ts_zone"}
    assert parse_params({"preset": "cutout", "photo_detail": 1})["photo_detail"] == 0
    assert cut["pal_colors"] + cut["pal_detail_colors"] < 24
    assert {*cutout.CUT_DEFAULTS, "scheme"} <= DRAW_KEYS and not cutout.active(flat) and cutout.active(cut)
    assert parse_params({"preset": "cutout", "cut_calm": 9})["cut_calm"] == cutout.CUT_RANGES["cut_calm"][1]


def test_switched_off_it_is_the_flat_drawing(monkeypatch):
    flat, same = _extract(_photo()[0], "flat"), _extract(_photo()[0], ts_zone=0.0)
    want = stage3.draw(flat)["svg_text"]
    monkeypatch.setattr(cutout, "build", lambda *_: pytest.fail("cut_merge=0 不该走到这里"))
    assert stage3.draw(same, {"cut_merge": 0.0, "scheme": 0.0})["svg_text"] == want
    assert stage3.draw(flat, {"cut_bold": 2.0, "cut_calm": 0.3, "scheme": 1.0})["svg_text"] == want


# ---------- 画出来 ----------


def test_subject_stays_detailed_and_the_ground_calms_down(scene, drawn, pot):
    flat = stage3.draw(scene, {"cut_merge": 0.0, "scheme": 0.0})
    assert drawn["illustration_stats"]["shape_coverage"] > 0.999
    counts = drawn["illustration_stats"]["shape_count"]
    groups = _groups(drawn["svg_text"])
    assert 1 <= counts["bg"] <= 4 and len(groups["bg-shapes"]) == counts["bg"] and len(groups["fg-base-silhouettes"]) == counts["fg"]
    assert not groups["fg-detail-shapes"]
    assert sum(counts.values()) < sum(flat["illustration_stats"]["shape_count"].values())
    alone = stage3.draw(scene, {"show_bg_shapes": False})["svg_text"]  # 藏起背景，剩下的就是主角
    assert re.search(r'<g id="bg-shapes" display="none"', alone)
    # 壶左亮右暗，上面还有那只眼睛
    fills = {tuple(int(value[k : k + 2], 16) for k in (1, 3, 5)) for value in groups["fg-base-silhouettes"]}
    assert len(fills) >= 3 and min(map(sum, fills)) < 160


def test_the_subject_is_cut_out_cleanly(scene, pot):
    base = {**scene["partition"], "hex": list(scene["partition"]["hex"])}
    out = cutout.build(scene, base, parse_params({"preset": "cutout"}))
    front = ~np.asarray(out["behind"])[out["labels"]]
    inner, outer = cv2.erode(pot.astype(np.uint8), np.ones((13, 13))) > 0, cv2.dilate(pot.astype(np.uint8), np.ones((13, 13))) > 0
    assert front[inner].mean() > 0.97 and front[~outer].mean() < 0.03
    thing, behind = np.asarray(out["thing"]), np.asarray(out["behind"])
    assert thing[behind].max() < thing[~behind].min()  # 背景整个排在后面
    assert len(out["hex"]) == out["labels"].max() + 1 == len(thing) == out["region_count"] and out["area"].sum() == out["labels"].size
    assert {item["type"] for item in out["extraction"]["boundaries"]} <= {"material", "shadow"}


def test_without_a_subject_nothing_is_told_apart(scene):
    plain = stage3.draw(scene, {"cut_calm": 0.0})
    assert plain["illustration_stats"]["shape_count"]["bg"] == 0 and plain["illustration_stats"]["shape_coverage"] > 0.999
    old = {key: value for key, value in scene.items() if key != "sharp"}  # 以前存的场景没有虚实层
    assert stage3.draw(old)["illustration_stats"]["shape_count"]["bg"] == 0


def test_outlines_are_left_alone_when_told_so(scene, monkeypatch):
    plain, bold = stage3.draw(scene, {"cut_bold": 0.0}), stage3.draw(scene, {"cut_bold": 2.0})
    assert plain["svg_text"] != bold["svg_text"]
    for name in ("redraw", "inner"):
        monkeypatch.setattr(silhouette, name, lambda *_more: pytest.fail("cut_bold=0 不该重画"))
    assert stage3.draw(scene, {"cut_bold": 0.0})["svg_text"] == plain["svg_text"]


def test_line_drawings_keep_every_stroke():
    paper = np.full((300, 300, 3), (246, 240, 226), np.uint8)
    for k in range(4):
        cv2.circle(paper, (150, 150), 24 + 30 * k, (20, 50, 120), 5, cv2.LINE_AA)
    scene = _extract(paper)
    flat, cut = stage3.draw(scene, {"cut_merge": 0.0, "scheme": 0.0}), stage3.draw(scene)
    assert sum(cut["illustration_stats"]["shape_count"].values()) >= sum(flat["illustration_stats"]["shape_count"].values()) - 1
    ink = [np.abs(out["previews"]["final"].astype(int) - paper).max(axis=2) for out in (flat, cut)]
    assert (ink[1] > 90).mean() < 0.03  # 每一圈线都还在原处


# ---------- 颜色 ----------


def test_colours_are_designed_from_the_photo_or_a_reference(scene, drawn):
    plain = stage3.draw(scene, {"scheme": 0.0})
    light = [np.ptp([sum(int(item["hex"][k : k + 2], 16) for k in (1, 3, 5)) for item in out["palette"]]) for out in (plain, drawn)]
    assert light[1] > light[0] and len(drawn["palette"]) <= 23
    style = inks.pack(inks.read_style(np.array([[244, 239, 226], [209, 70, 47], [29, 43, 83], [240, 180, 60]], np.uint8)[np.arange(160 * 160).reshape(160, 160) // 40 % 4]))
    given = stage3.draw(scene, {"ink_ref": style})
    allowed = set(inks.parse(style)["inks"])
    assert {item["hex"] for item in given["palette"]} <= allowed and given["illustration_stats"]["shape_coverage"] > 0.999
    toward = stage3.draw(scene, {"grade_ref": "#f4efe2,#d1462f,#1d2b53"})
    assert toward["svg_text"] not in (drawn["svg_text"], plain["svg_text"])
    assert not scheme.active({"scheme": 1.0, "grade_ref": "#ffffff"}) and not scheme.active({"scheme": 1.0, "ink_ref": style}) and scheme.active({"scheme": 1.0})


def test_outlines_can_be_drawn_along_the_shapes(scene):
    lined = stage3.draw(scene, {"line_mode": "outline", "line_color_mode": "black"})
    assert lined["illustration_stats"]["stroke_paths"] > 0 and lined["illustration_stats"]["shape_coverage"] > 0.999


# ---------- 流程 ----------


def test_drawing_changes_nothing_and_repeats_itself(scene, drawn, tmp_path):
    before = copy.deepcopy({key: scene["partition"][key] for key in ("labels", "fill", "hex")})
    again = stage3.draw(scene)
    assert again["svg_text"] == drawn["svg_text"] and again["palette_design"] is None
    assert np.array_equal(scene["partition"]["labels"], before["labels"]) and scene["partition"]["hex"] == before["hex"]
    stage3.save_scene(scene, tmp_path / "scene.npz")
    assert stage3.draw(stage3.load_scene(tmp_path / "scene.npz"))["svg_text"] == drawn["svg_text"]


def test_changing_colours_does_not_draw_the_shapes_again(monkeypatch):
    """工作台上拖配色的滑杆：分块和外形从缓存里拿。换了概括的程度、场景里少了虚实层，才重来。"""
    image, built, plain = _photo()[0], [], cutout.build
    scene = stage3.extract(srgb_to_oklab(image.astype(np.float32) / 255.0), [], {"preset": "cutout"}, display_size=(W, H), source_rgb=image, source_key="cutout-test", paths_key="none")
    monkeypatch.setattr(cutout, "build", lambda *given: built.append(1) or plain(*given))
    first = stage3.draw(scene)
    for amount in (0.4, 0.0, 1.0):
        last = stage3.draw(scene, {"scheme": amount})
    assert len(built) == 1 and last["svg_text"] == first["svg_text"]
    stage3.draw(scene, {"cut_calm": 0.5})
    stage3.draw({key: value for key, value in scene.items() if key != "sharp"})
    assert len(built) == 3


def test_key_areas_are_not_drawn(scene, drawn):
    """整张概括的画法不画局部放大：场景里带着窗口也一样。"""
    window = {"box": (0.3, 0.3, 0.6, 0.6), "window": (0.25, 0.25, 0.65, 0.65), "zoom": 2.0, "order": 0, "scene": _extract(_photo()[0][80:208, 105:273])}
    out = stage3.draw({**scene, "focus": [window], "focus_photo": scene["lab"]})
    assert out["svg_text"] == drawn["svg_text"] and "focus" not in out["illustration_stats"]


def test_names_follow_the_blocks_when_inks_merge_them():
    was = {"labels": np.array([[0, 0, 1], [2, 2, 1]]), "thing": np.array([0, 1, 2]), "behind": np.array([True, False, False])}
    out = cutout.follow({"labels": np.array([[0, 0, 0], [1, 1, 0]])}, was)
    assert out["thing"].tolist() in ([0, 2], [1, 2]) and len(out["behind"]) == 2
