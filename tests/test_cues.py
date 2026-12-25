"""综合线索（stage3/cues.py）的单元测试：小合成图，几秒内跑完。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

BACKEND = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from color_space import srgb_to_oklab  # noqa: E402
from stage3 import cues, tonesplit  # noqa: E402


def _scene(seed: int = 0, shape=(90, 120)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """随机的拼块图：标签、颜色（带一点噪声）、一条竖线稿。"""
    rng = np.random.default_rng(seed)
    grid = rng.integers(0, 9, (6, 8))
    labels = np.kron(grid, np.ones((shape[0] // 6, shape[1] // 8), int))
    _, labels = np.unique(tonesplit.cc_label(labels, background=-1, connectivity=1), return_inverse=True)
    labels = labels.reshape(shape).astype(np.int32)
    base = rng.uniform(0.2, 0.8, (int(labels.max()) + 1, 3))
    rgb = np.clip(base[labels] + rng.normal(0, 0.02, shape + (3,)), 0, 1).astype(np.float32)
    ink = np.zeros(shape, bool)
    ink[:, 59:61] = True
    return labels, srgb_to_oklab(rgb), ink


def _graph(labels, lab, ink, **opts):
    clues = cues.fields(lab)
    zero = np.zeros(labels.shape, np.float32)
    return tonesplit._Graph(labels, lab, lab, zero, zero, ink, {**tonesplit.TS_DEFAULTS, **opts}, None, clues), clues


def test_table_counts_every_neighbour_once():
    labels = np.array([[0, 0, 1], [0, 0, 1], [2, 2, 1]])
    found = cues.table(labels, cues.fields(np.zeros((3, 3, 3), np.float32)))
    assert found.pairs.tolist() == [[0, 1], [0, 2], [1, 2]]
    assert found.edge[:, 0].tolist() == [2.0, 2.0, 1.0]
    assert found.node[:, 0].tolist() == [4.0, 3.0, 2.0]
    assert found.node[:, 7].tolist() == [4.0, 3.0, 3.0]  # 每块与别的块相邻的边界长度


def test_tracker_matches_a_fresh_table_after_merging():
    """合并若干次之后，增量维护的把握与在当前分区上重算的一致。"""
    labels, lab, ink = _scene()
    graph, clues = _graph(labels, lab, ink)
    rng = np.random.default_rng(1)
    for _ in range(12):
        alive = [r for r in range(graph.n) if graph.parent[r] == r and graph.adj[r]]
        r = int(rng.choice(alive))
        graph.unite(r, int(rng.choice(list(graph.adj[r]))))
    roots = graph.roots()
    ids, merged = np.unique(roots[labels], return_inverse=True)
    found = cues.table(merged.reshape(labels.shape), clues, ink)
    step = np.array([graph.step(int(ids[a]), int(ids[b])) for a, b in found.pairs])
    fresh = cues.odds(cues.features(found, step))
    kept = [graph.apart(int(ids[a]), int(ids[b])) for a, b in found.pairs]
    assert len(fresh) >= 10
    np.testing.assert_allclose(kept, fresh, atol=1e-9)


def test_same_lightness_different_hue_and_texture_reads_as_two_things():
    """明度相近、色相和纹理不同的两块比同色相、只差明暗的两块更像两样东西。"""
    rng = np.random.default_rng(3)
    lab = np.zeros((120, 180, 3), np.float32)
    lab[..., 0] = 0.7
    lab[:, 60:, 0] = 0.62  # 中间：同色相，只暗一点
    lab[:, :120, 1:] = (0.05, 0.05)
    lab[:, 120:, 1:] = (-0.02, -0.05)  # 右边：换了色相，还有粗糙的纹理
    lab[:, 120:, 0] += rng.normal(0, 0.05, (120, 60)).astype(np.float32)
    labels = np.zeros((120, 180), np.int32)
    labels[:, 60:120], labels[:, 120:] = 1, 2
    graph, _ = _graph(labels, lab, np.zeros(labels.shape, bool))
    assert graph.apart(1, 2) > graph.apart(0, 1) + 0.2


def test_cues_only_push_two_things_apart():
    labels, lab, ink = _scene(5)
    graph, _ = _graph(labels, lab, ink, ts_cue_apart=0.1)
    seen = {"alike": 0, "apart": 0}
    for r in range(graph.n):
        for s in graph.adj[r]:
            plain, p, key = graph.merge_de(r, s), graph.apart(r, s), graph._color_key(r, s)
            if p <= 0.45:
                assert key == plain  # 没把握或像同一样东西：与只看颜色时相同
                seen["alike"] += 1
            elif p >= 0.8:
                assert key == pytest.approx(plain + 0.1)
                seen["apart"] += 1
            else:
                assert plain < key < plain + 0.1
    assert seen["apart"] > 0 and seen["alike"] > 0


def test_off_by_default_and_plain_graph_has_no_opinion():
    labels, lab, ink = _scene(7)
    zero = np.zeros(labels.shape, np.float32)
    graph = tonesplit._Graph(labels, lab, lab, zero, zero, ink, dict(tonesplit.TS_DEFAULTS))
    assert tonesplit.TS_DEFAULTS["ts_cue_apart"] == 0.0
    r = 0
    s = next(iter(graph.adj[r]))
    assert graph.apart(r, s) == 0.0 and graph._color_key(r, s) == graph.merge_de(r, s)


def test_fit_recovers_known_weights():
    import fit_cues

    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (6000, 3)) * [1.0, 0.1, 5.0] + [0.0, 1.0, -2.0]
    truth, bias = np.array([1.5, -8.0, 0.2]), 8.4  # 两类各占一半左右
    y = (rng.uniform(size=len(x)) < 1 / (1 + np.exp(-(x @ truth + bias)))).astype(float)
    coef, got = fit_cues.fit(x, y, np.ones(len(x)), ridge=1e-3)
    np.testing.assert_allclose(coef, truth, rtol=0.15)
    assert abs(got - bias) < 1.0
    assert fit_cues.auc(np.array([0.0, 0.0, 1.0, 1.0]), np.array([0.1, 0.4, 0.4, 0.9]), np.ones(4)) == pytest.approx(0.875)
