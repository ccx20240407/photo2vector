"""分物体（可选）：物体标签图在分区、配色、描线、重点区域里的用法。全部用手画的标签图，不需要模型。"""

import numpy as np
import pytest

import closeup
import fetch_models
import segment_objects
import stage3
from color_space import srgb_to_oklab
from stage3 import objectmap

SKIN, GROUND, SKY, SHIRT = (222, 196, 176), (222, 197, 178), (70, 130, 200), (200, 60, 80)


def _scene_photo():
    """天空、地面、一条与地面几乎同色的手臂、一件红衣服。返回 (照片, 物体标签图)。"""
    height, width = 300, 400
    rgb = np.zeros((height, width, 3), np.uint8)
    rgb[:120], rgb[120:] = SKY, GROUND
    objects = np.zeros((height, width), np.int32)
    objects[120:] = 1
    yy, xx = np.mgrid[:height, :width]
    shirt = ((xx - 200) / 70.0) ** 2 + ((yy - 110) / 60.0) ** 2 <= 1
    arm = (np.abs(yy - 210) < 26) & (xx > 130) & (xx < 330)
    rgb[shirt], objects[shirt] = SHIRT, 2
    rgb[arm], objects[arm] = SKIN, 3
    noise = np.random.default_rng(1).normal(0, 1.2, rgb.shape)
    return np.clip(rgb + noise, 0, 255).astype(np.uint8), objects


def _extract(params, objects=None):
    rgb, _ = _scene_photo()
    lab = srgb_to_oklab(rgb.astype(np.float32) / 255.0)
    return stage3.extract(lab, [], params, source_rgb=rgb, **({} if objects is None else {"objects": objects}))


def _hex_at(out, x, y):
    return tuple(int(v) for v in out["previews"]["shapes"][y, x])


def test_default_is_off_and_the_map_is_ignored():
    for preset in stage3.PRESETS:
        params = stage3.parse_params({"preset": preset})
        assert params["objects"] == 0 and params["ob_walls"] == 0 and params["ob_lines"] == 0 and params["ob_contrast"] == 0.0
    _rgb, objects = _scene_photo()
    for preset in ("illustration", "faithful"):
        plain = stage3.draw(_extract({"preset": preset}))
        given = stage3.draw(_extract({"preset": preset}, objects))
        assert plain["svg_text"] == given["svg_text"]
        # 开了开关但没有标签图（没装模型）：也与没开一样
        without = stage3.draw(_extract({"preset": preset, "objects": 1}))
        assert plain["svg_text"] == without["svg_text"]
        assert "objects" not in (plain["extraction"] or {})


def test_switch_only_works_for_tone_partition_presets():
    assert stage3.parse_params({"preset": "faithful", "objects": 1})["objects"] == 0
    assert stage3.parse_params({"preset": "flat", "objects": 1, "photo_detail": 1})["ob_walls"] == 0
    on = stage3.parse_params({"preset": "flat", "objects": 1, "ob_contrast": 0.1})
    assert on["objects"] == 1 and on["ob_walls"] == 1 and on["ob_contrast"] == 0.1  # 单项可以另给


def test_walls_keep_the_arm_apart_from_the_ground():
    _rgb, objects = _scene_photo()
    plain = stage3.draw(_extract({"preset": "flat"}))
    assert _hex_at(plain, 230, 210) == _hex_at(plain, 230, 280)  # 没有物体图：手臂和地面是同一块颜色
    scene = _extract({"preset": "flat", "objects": 1}, objects)
    out = stage3.draw(scene, {key: scene["params"][key] for key in stage3.DRAW_KEYS})
    assert _hex_at(out, 230, 210) != _hex_at(out, 230, 280)
    labels = scene["partition"]["labels"]
    arm = objects == 3
    for region in np.unique(labels[arm]):
        inside = np.mean(arm[labels == region])
        assert inside < 0.05 or inside > 0.95  # 没有一块横跨手臂和别的东西


def test_outline_draws_the_whole_arm_border():
    _rgb, objects = _scene_photo()
    scene = _extract({"preset": "illustration", "objects": 1}, objects)
    out = stage3.draw(scene)
    # 手臂上边缘（y=184）沿线取样：处处有黑线
    line = out["previews"]["final"][178:192, 150:310].min(axis=2).min(axis=0)
    assert np.mean(line < 90) > 0.95
    off = stage3.draw(scene, {"ob_lines": 0})
    assert off["outline_stats"]["line_length_diag"] < out["outline_stats"]["line_length_diag"]


def test_assign_does_not_leave_slivers():
    cells = np.zeros((200, 300), np.int64)
    cells[:, 150:] = 1  # 真正的颜色边在 150
    objects = np.zeros((200, 300), np.int32)
    objects[:, 152:] = 1  # 物体边界偏了两个像素
    pieces, owner = objectmap.assign(cells, objects)
    assert len(np.unique(pieces)) == 2 and np.array_equal(owner[pieces] == 1, cells == 1)
    same = np.zeros_like(cells)  # 颜色分不开：沿物体边界切
    pieces, owner = objectmap.assign(same, objects)
    assert np.array_equal(owner[pieces], objects)
    # 越界的一片颜色与那个物体差得远（叶缝里的天空）：不切
    leaf = np.zeros((200, 300), np.int64)
    leaf[20:180, 180:] = 1
    colors = np.where((leaf == 1)[..., None], [0.3, -0.05, 0.05], [0.8, 0.0, -0.1]).astype(np.float32)
    pieces, owner = objectmap.assign(leaf, objects, colors)
    assert np.all(owner[pieces][leaf == 0] == 0) and np.all(owner[pieces][leaf == 1] == 1)


def test_fit_keeps_the_tree_and_enlarges_smoothly():
    labels = np.zeros((40, 60), np.int32)
    labels[10:30, 20:40] = 5
    labels[15:25, 25:35] = 7
    parent = [-1, -1, -1, -1, -1, 9, -1, 5, -1, -1]  # 7 在 5 里；5 属于看不见的整体 9
    fitted = objectmap.fit({"labels": labels, "parent": parent}, (40, 60))
    assert set(np.unique(fitted["labels"])) == {0, 1, 2}
    assert fitted["parent"][2] == 1 and fitted["parent"][1] == 3 and len(fitted["parent"]) == 4
    big = objectmap.fit(labels, (160, 240))["labels"]
    assert big.shape == (160, 240) and big[80, 120] == 2 and big[0, 0] == 0
    part = objectmap.crop({"labels": labels, "parent": parent}, (0.25, 0.2, 0.75, 0.8))
    assert part["labels"].shape == (24, 30)
    with pytest.raises(ValueError):
        objectmap.fit(np.zeros((3, 4, 5)), (10, 10))


def test_dull_part_of_a_salient_whole_counts_as_subject():
    labels = np.zeros((100, 100), np.int32)
    labels[20:40, 40:60], labels[40:80, 30:70] = 1, 2  # 脸、黑衣服
    saliency = np.where(labels == 1, 1.0, 0.05).astype(np.float32)
    alone = objectmap.standing(labels, saliency)
    kin = objectmap.standing(labels, saliency, [-1, 3, 3, -1])
    assert alone[1] > 0.9 and kin[2] > alone[2] and kin[2] >= 0.6
    assert kin[0] < 0.2


def _partition(fills, means, owner, subject):
    labels = np.repeat(np.arange(len(fills)), 20)[None, :].repeat(60, axis=0).astype(np.int32)
    return {
        "labels": labels, "fill": np.asarray(fills, np.float32), "mean": np.asarray(means, np.float32),
        "area": np.full(len(fills), 1200.0), "hex": [f"#{k:06x}" for k in range(len(fills))], "palette": [],
        "extraction": {"regions": [{"id": k, "object": owner[k], "subject": subject[k], "tex": 0.0} for k in range(len(fills))],
                       "boundaries": [{"a": k, "b": k + 1, "length": 60.0, "type": "material"} for k in range(len(fills) - 1)]},
    }


def test_touch_up_separates_neighbours_without_changing_hue():
    skin, sand, pink = (0.85, 0.03, 0.05), (0.85, 0.03, 0.05), (0.82, 0.09, 0.0)
    part = _partition([skin, sand, pink], [skin, (0.88, 0.02, 0.05), pink], [0, 1, 2], [0.9, 0.1, 0.9])
    out = objectmap.contrast(part, 0.04)
    gap = np.linalg.norm(out["fill"][0] - out["fill"][1])
    assert gap >= 0.039 and np.array_equal(part["fill"][0], np.float32(skin))  # 不改传入的分区
    assert np.allclose(out["fill"][:2, 1:], [skin[1:], sand[1:]], atol=0.02)  # 没有换成旁边的粉色
    # 夹在两个邻居之间：躲开一个不许撞上另一个
    low, mid, high = (0.30, 0.0, 0.0), (0.325, 0.0, 0.0), (0.345, 0.0, 0.0)
    tight = objectmap.contrast(_partition([low, mid, high], [low, mid, high], [0, 1, 2], [0.1, 0.9, 0.1]), 0.04)
    before = min(mid[0] - low[0], high[0] - mid[0])
    assert min(np.linalg.norm(tight["fill"][1] - tight["fill"][k]) for k in (0, 2)) > before
    # 两边都是背景：不管
    quiet = _partition([skin, sand], [skin, sand], [0, 1], [0.1, 0.1])
    assert objectmap.contrast(quiet, 0.04) is quiet


def test_true_colors_gives_a_wrongly_matched_part_its_own_colour():
    orange, face = (0.70, 0.12, 0.10), (0.72, 0.04, 0.05)
    part = _partition([orange, orange], [orange, face], [0, 1], [0.9, 0.9])
    out = objectmap.true_colors(part, 4)
    assert np.allclose(out["fill"][1], face, atol=0.01) and np.allclose(out["fill"][0], orange, atol=1e-6)
    assert objectmap.true_colors(part, 0) is part


def test_focus_windows_get_their_part_of_the_map(monkeypatch):
    rgb, objects = _scene_photo()
    seen = []
    monkeypatch.setattr(closeup, "_scene", lambda image, params, stage2, local=None: seen.append(local))
    scene = _extract({"preset": "flat", "objects": 1}, objects)
    closeup.add_focus(scene, rgb, [(0.4, 0.5, 0.7, 0.9)], {"preset": "flat", "objects": 1}, objects={"labels": objects, "parent": None})
    assert len(seen) == 1 and 3 in np.unique(seen[0]["labels"]) and seen[0]["labels"].shape != objects.shape
    closeup.add_focus(scene, rgb, [(0.4, 0.5, 0.7, 0.9)], {"preset": "flat"})
    assert seen[1] is None


def test_missing_model_is_reported_and_harmless(monkeypatch, tmp_path):
    monkeypatch.setenv("P2V_MODEL_DIR", str(tmp_path / "none"))
    monkeypatch.setattr(segment_objects, "_MAPS", {})
    state = segment_objects.status()
    assert state["ready"] is False and state["reason"]
    rgb, _ = _scene_photo()
    assert segment_objects.for_params(rgb, {"preset": "flat"}) == (None, {"status": "off"})
    found, note = segment_objects.for_params(rgb, {"preset": "flat", "objects": 1})
    assert found is None and note["status"] == "unavailable" and note["reason"] in segment_objects.describe(note)
    with pytest.raises(segment_objects.Unavailable):
        segment_objects.segment(rgb)


def test_download_with_a_wrong_hash_is_refused(tmp_path):
    name = next(iter(fetch_models.SHA256))
    with pytest.raises(ValueError):
        fetch_models._store(tmp_path, name, b"not a model")
    assert not (tmp_path / name).exists() and name in fetch_models.missing(tmp_path)


def test_masks_become_a_clean_nested_map():
    def disk(cx, cy, r):
        yy, xx = np.mgrid[:128, :160]
        return (r - np.hypot(xx - cx, yy - cy)).clip(-8, 8).astype(np.float32)

    person, face, eye, clash = disk(80, 64, 50), disk(80, 45, 22), disk(75, 42, 5), disk(125, 64, 30)
    logits = np.stack([person, person + 0.2, face, eye, clash])
    chosen = segment_objects.select(logits, np.array([0.95, 0.94, 0.93, 0.92, 0.5]))
    assert len(chosen) == 3  # 重复的并掉，与已收的咬一半的不收
    labels, parent = segment_objects.paint(chosen, (640, 512))
    body, inner, dot = labels[400, 320], labels[230, 340], labels[168, 300]
    assert len({int(body), int(inner), int(dot), int(labels[0, 0])}) == 4
    assert parent[inner] == body and parent[dot] == inner and parent[body] == -1


def test_whole_covered_by_its_parts_stays_in_the_tree():
    left = np.full((128, 160), -8.0, np.float32)
    left[30:100, 30:80] = 8.0
    right = np.full((128, 160), -8.0, np.float32)
    right[30:100, 80:130] = 8.0
    whole = np.maximum(left, right)
    labels, parent = segment_objects.paint(segment_objects.select(np.stack([whole, left, right]), np.array([0.9, 0.9, 0.9])), (640, 512))
    a, b = int(labels[250, 200]), int(labels[250, 450])
    assert a != b and parent[a] == parent[b] >= int(labels.max()) + 1


def test_model_switch_accepts_only_known_names():
    assert stage3.DEFAULTS["objects_model"] == "mobilesam"
    assert stage3.parse_params({"preset": "poster", "objects": 1, "objects_model": "FastSAM-X"})["objects_model"] == "fastsam-x"
    assert stage3.parse_params({"preset": "flat", "objects_model": "yolo"})["objects_model"] == "mobilesam"
    assert set(objectmap.OB_MODELS) == set(segment_objects.FILES) and "objects_model" in stage3.EXTRACT_KEYS


def test_redraw_keeps_objects_apart_and_groups_their_parts():
    _rgb, objects = _scene_photo()
    plain = stage3.draw(_extract({"preset": "poster"}))
    scene = _extract({"preset": "poster", "objects": 1}, objects)
    out = stage3.draw(scene)
    assert _hex_at(plain, 230, 210) == _hex_at(plain, 230, 280)
    assert _hex_at(out, 230, 210) != _hex_at(out, 230, 280)
    sides = {(item["a"], item["b"]): item["apart"] for item in scene["partition"]["extraction"]["boundaries"]}
    owner = objectmap.of_regions(scene["partition"]["extraction"], len(scene["partition"]["area"]))
    assert sides and all(value == 1.0 for (a, b), value in sides.items() if owner[a] != owner[b])
    assert objectmap.certainty(2, 3, 0.1) > 0.9 and objectmap.certainty(2, 2, 0.9) <= 0.3 and objectmap.certainty(-1, -1, 0.6) == 0.6


def _fast_output(boxes, side=32):
    """造一份 FastSAM 的网络输出：boxes 是 (中心格子 x, y, 半宽格数)，只用步长 8 的那一层；每个框对应一个圆形原型。"""
    grid = side * 2  # 输入 256 像素：步长 8 的网格是 32，原型是 64
    named = {}
    for k, cells in enumerate((side, side // 2, side // 4)):
        named[f"score{k}"] = np.full((1, cells, cells), -9.0, np.float32)
        named[f"box{k}"] = np.zeros((64, cells, cells), np.float32)
        named[f"coef{k}"] = np.zeros((32, cells, cells), np.float32)
    named["proto"] = np.zeros((32, grid, grid), np.float32)
    yy, xx = np.mgrid[:grid, :grid]
    for number, (x, y, half) in enumerate(boxes):
        named["score0"][0, y, x] = 3.0 - number
        for edge in range(4):
            named["box0"][edge * 16 + half, y, x] = 30.0
        named["coef0"][number, y, x] = 1.0
        named["proto"][number] = (half * 2 - np.hypot(xx - (2 * x + 1), yy - (2 * y + 1))).clip(-8, 8)
    return named


class _FakeSession:
    def __init__(self, named):
        self.named = named

    def get_outputs(self):
        return [type("Item", (), {"name": name}) for name in self.named]

    def run(self, _names, _inputs):
        return [value[None] for value in self.named.values()]


def test_fastsam_output_is_decoded_into_masks():
    named = _fast_output([(8, 8, 5), (8, 9, 5), (22, 20, 4)])
    boxes, scores, coefs = segment_objects._decode(named)
    assert np.allclose(boxes[0], [28.0, 28.0, 108.0, 108.0], atol=0.1) and len(scores) == 3 and coefs.shape == (3, 32)
    assert np.all(np.diff(scores[segment_objects._suppress(boxes, scores)]) <= 0)
    rgb = np.full((256, 256, 3), 200, np.uint8)
    logits, values, _stats = segment_objects._ask_fastsam(np.kron(rgb, np.ones((4, 4, 1), np.uint8)), _FakeSession(_fast_output([(8, 8, 5)])))
    assert len(logits) == 1 and values[0] > 0.5
    ys, xs = np.nonzero(logits[0] > 0)
    assert abs(xs.mean() - 16.5) < 1.5 and abs(ys.mean() - 16.5) < 1.5


def test_masks_cut_off_by_their_own_box_are_spotted():
    solid = np.zeros((60, 60), bool)
    solid[10:50, 10:50] = True
    whole, half = np.zeros((60, 60), bool), np.zeros((60, 60), bool)
    whole[8:52, 8:52], half[8:52, 8:30] = True, True
    assert segment_objects._beyond(solid, whole) == 0.0
    assert segment_objects._beyond(solid, half) == pytest.approx(1.0, abs=0.01)


def test_thin_leftover_frame_is_not_an_object():
    full = np.full((128, 160), -8.0, np.float32)
    full[2:126, 2:158] = 8.0
    labels, _parent = segment_objects.paint([{"logit": full, "area": 0.96, "score": 0.9}], (640, 512))
    assert labels.max() == 0


def test_reading_weights_never_runs_code_from_the_file(tmp_path):
    import os
    import pickle
    import zipfile

    import convert_fastsam

    mark = tmp_path / "ran"

    class Trap:
        def __reduce__(self):
            return os.system, (f"touch {mark}",)

    path = tmp_path / "weights.pt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", pickle.dumps({"model": Trap()}, protocol=2))
    found = convert_fastsam.read(path)
    assert not mark.exists() and found.kind() == "system"
