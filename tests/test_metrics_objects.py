"""粘连指标的单元测试：小合成图，不跑管线。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

BACKEND = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import metrics  # noqa: E402
from metrics import objects  # noqa: E402
from presets import load_manifest  # noqa: E402


def _reference() -> np.ndarray:
    """左右两样东西，右边中间还有一小块第三样。"""
    ref = np.ones((60, 120), np.int32)
    ref[:, 60:] = 2
    ref[22:38, 82:98] = 3
    return ref


def _paint(ref: np.ndarray, colors: dict) -> np.ndarray:
    out = np.zeros(ref.shape + (3,), np.uint8)
    for key, value in colors.items():
        out[ref == key] = value
    return out


def test_separate_colours_do_not_stick():
    ref = _reference()
    got = objects.stick(objects.blocks(_paint(ref, {1: (200, 40, 40), 2: (40, 40, 200), 3: (240, 240, 60)})), ref)
    assert got == {"stuck": 0.0, "lost": 0.0, "whole": 1.0, "things": 3}


def test_one_colour_across_two_things_sticks():
    ref = _reference()
    got = objects.stick(objects.blocks(_paint(ref, {1: (200, 40, 40), 2: (200, 40, 40), 3: (240, 240, 60)})), ref)
    assert 0.35 < got["stuck"] < 0.55  # 左右涂成了一块，较小的一边整个算粘连
    assert got["lost"] == pytest.approx(1 / 3, abs=1e-4)  # 三样东西里有一样没有自己的色块


def test_swallowed_detail_is_lost_and_chopping_is_visible():
    ref = _reference()
    swallowed = objects.stick(objects.blocks(_paint(ref, {1: (200, 40, 40), 2: (40, 40, 200), 3: (40, 40, 200)})), ref)
    assert swallowed["stuck"] < 0.05 and swallowed["lost"] == pytest.approx(1 / 3, abs=1e-4)
    chopped = _paint(ref, {1: (200, 40, 40), 2: (40, 40, 200), 3: (240, 240, 60)})
    chopped[:, 20:40] = (120, 20, 20)
    got = objects.stick(objects.blocks(chopped), ref)
    assert got["stuck"] == 0.0 and got["whole"] < 0.9  # 只切碎不会粘连，但整块变低


def test_blocks_join_gradual_change_and_split_steps():
    ramp = np.repeat(np.linspace(60, 200, 141).astype(np.uint8)[None, :, None], 20, axis=0).repeat(3, axis=2)
    assert objects.blocks(ramp).max() == 0  # 相邻像素几乎同色：看上去是一片
    ramp[:, 70:] = np.minimum(ramp[:, 70:].astype(int) + 40, 255).astype(np.uint8)
    assert objects.blocks(ramp).max() == 1


def test_shared_measures_overlap_of_two_places():
    labels = np.zeros((40, 80), int)
    labels[:, 40:] = 1
    left = objects.polygon_mask(labels.shape, [[(0.05, 0.1), (0.4, 0.1), (0.4, 0.9), (0.05, 0.9)]])
    right = objects.polygon_mask(labels.shape, [[(0.6, 0.1), (0.95, 0.1), (0.95, 0.9), (0.6, 0.9)]])
    assert objects.shared(labels, left, right) == 0.0
    assert objects.shared(np.zeros_like(labels), left, right) == pytest.approx(1.0)


def test_mismatched_size_is_rejected():
    with pytest.raises(ValueError):
        objects.stick(np.zeros((10, 10), int), _reference())


def test_score_reports_objects_only_when_a_reference_is_given():
    ref = _reference()
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 60" width="120" height="60">'
           '<rect width="120" height="60" fill="#c82828"/><rect x="60" width="60" height="60" fill="#c82828"/>'
           '<g id="strokes-primary"><path d="M 60 0 L 60 60" fill="none" stroke="#000000" stroke-width="4"/></g></svg>')
    image = _paint(ref, {1: (200, 40, 40), 2: (40, 40, 200), 3: (240, 240, 60)})
    assert "objects" not in metrics.score(image, svg)[0]
    pair = {"name": "左—右", "a": [(0.05, 0.1), (0.4, 0.1), (0.4, 0.9)], "b": [[(0.6, 0.1), (0.95, 0.1), (0.95, 0.9)]]}
    got = metrics.score(image, svg, things={"map": ref, "pairs": [pair]})[0]["objects"]
    assert got["pairs"] == {"左—右": 1.0} and got["pairs_mean"] == 1.0  # 手标对只看色块：两边同色
    assert got["shapes"]["stuck"] > 0.4 and got["full"]["stuck"] < 0.1  # 中间隔着一条线，含线时算分开


def test_reference_data_matches_the_samples():
    """入库的物体图、手标对都要对得上样张：名字存在、长宽比一致、至少两样东西、多边形在画面内。"""
    samples = {s["id"]: s for s in load_manifest()}
    maps = sorted(objects.OBJECTS_DIR.glob("*.png"))
    assert len(maps) >= 25
    for path in maps:
        ref = objects.load(path.stem)["map"]
        with Image.open(samples[path.stem]["abs_path"]) as photo:
            width, height = photo.size
        assert abs(ref.shape[1] / ref.shape[0] - width / height) < 0.01, path.stem
        assert max(ref.shape) == 512 and ref.max() >= 2, path.stem
        assert objects.interior(ref).mean() > 0.3, path.stem
    data = json.loads((objects.OBJECTS_DIR / "pairs.json").read_text(encoding="utf-8"))["pairs"]
    for item in data:
        assert item["sample"] in samples
        shape = objects.load(item["sample"])["map"].shape
        a, b = objects.polygon_mask(shape, [item["a"]]), objects.polygon_mask(shape, item["b"])
        assert a.sum() > 50 and b.sum() > 50 and not np.any(a & b), item["name"]
        assert all(0 <= v <= 1 for point in item["a"] + sum(item["b"], []) for v in point)
    assert objects.load("不存在的樣張") is None
