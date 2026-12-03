"""阶段二合成线稿：闭合轮廓、拐角、交点、断口和毛刺的拓扑行为。"""

import cv2
import numpy as np
import pytest

from stage2 import vectorize

SIZE = 160


def _canvas() -> np.ndarray:
    return np.zeros((SIZE, SIZE), np.uint8)


def _run(mask: np.ndarray) -> list[dict]:
    ink = mask.astype(np.float32) / 255.0
    lab = np.zeros((SIZE, SIZE, 3), np.float32)
    lab[..., 0] = 1.0 - 0.8 * ink
    out = vectorize(ink, lab)
    for key in ("svg_text", "vector_data", "vector_stats"):
        assert key in out
    for group in ("strokes-primary", "strokes-secondary", "tapered-envelopes"):
        assert f'id="{group}"' in out["svg_text"]
    paths = out["vector_data"]["paths"]
    for path in paths:
        assert set(path) == {
            "id",
            "tier",
            "score",
            "stroke_width",
            "closed",
            "commands",
            "anchors",
            "welded_bridges",
            "width_profile",
        }
    return paths


def _length(path: dict) -> float:
    total = 0.0
    cursor = start = None
    for cmd in path["commands"]:
        if cmd["op"] == "M":
            cursor = start = np.asarray(cmd["p"], float)
        elif cmd["op"] in ("L", "C"):
            end = np.asarray(cmd["p"], float)
            total += float(np.linalg.norm(end - cursor))
            cursor = end
        elif cmd["op"] == "Z":
            total += float(np.linalg.norm(start - cursor))
    return total


def test_circle_is_one_closed_path():
    mask = _canvas()
    cv2.circle(mask, (80, 80), 45, 255, 3)
    paths = _run(mask)
    assert len(paths) == 1
    assert paths[0]["closed"]
    assert paths[0]["commands"][-1]["op"] == "Z"
    assert len(paths[0]["anchors"]) <= 6


def test_square_is_one_closed_path_with_four_corners():
    mask = _canvas()
    cv2.rectangle(mask, (35, 35), (125, 125), 255, 3)
    paths = _run(mask)
    assert len(paths) == 1
    path = paths[0]
    assert path["closed"]
    ops = [cmd["op"] for cmd in path["commands"]]
    assert ops.count("C") == 0
    corners = [anchor for anchor in path["anchors"] if anchor["kind"] == "cusp"]
    assert len(path["anchors"]) == 4
    assert len(corners) >= 3
    for anchor in path["anchors"]:
        x, y = anchor["p"]
        assert min(abs(x - 36), abs(x - 124)) < 3.5 and min(abs(y - 36), abs(y - 124)) < 3.5


def test_cross_traces_two_long_strokes():
    mask = _canvas()
    cv2.line(mask, (20, 80), (140, 80), 255, 3)
    cv2.line(mask, (80, 20), (80, 140), 255, 3)
    paths = _run(mask)
    assert len(paths) == 2
    for path in paths:
        assert _length(path) > 110
        assert [cmd["op"] for cmd in path["commands"]] == ["M", "L"]


def test_tee_keeps_the_through_line_whole():
    mask = _canvas()
    cv2.line(mask, (20, 50), (140, 50), 255, 3)
    cv2.line(mask, (80, 50), (80, 140), 255, 3)
    paths = _run(mask)
    lengths = sorted(_length(path) for path in paths)
    assert len(paths) <= 2
    assert lengths[-1] > 110


def test_small_gap_is_welded():
    mask = _canvas()
    cv2.line(mask, (15, 80), (74, 80), 255, 3)
    cv2.line(mask, (84, 80), (145, 80), 255, 3)
    paths = _run(mask)
    assert len(paths) == 1
    assert _length(paths[0]) > 120
    assert paths[0]["welded_bridges"]


def test_tiny_spur_is_pruned():
    mask = _canvas()
    cv2.line(mask, (20, 80), (140, 80), 255, 3)
    cv2.line(mask, (80, 80), (83, 75), 255, 2)
    paths = _run(mask)
    assert len(paths) == 1
    assert [cmd["op"] for cmd in paths[0]["commands"]] == ["M", "L"]


@pytest.mark.parametrize("end", [(140, 110), (130, 140), (140, 60)])
def test_diagonal_line_is_one_straight_segment(end):
    # Zhang-Suen 在斜线上留下台阶，不能被当成一串交点切碎。
    mask = _canvas()
    cv2.line(mask, (20, 20), end, 255, 3)
    paths = _run(mask)
    assert len(paths) == 1
    assert [cmd["op"] for cmd in paths[0]["commands"]] == ["M", "L"]


def test_two_lenses_with_bridge_close_both_rings():
    mask = _canvas()
    cv2.ellipse(mask, (50, 80), (28, 20), 0, 0, 360, 255, 3)
    cv2.ellipse(mask, (112, 80), (28, 20), 0, 0, 360, 255, 3)
    cv2.line(mask, (78, 74), (84, 74), 255, 3)
    paths = _run(mask)
    closed = [path for path in paths if path["closed"]]
    assert len(closed) == 2
