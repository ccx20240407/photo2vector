"""按证据整理边界（D-3′）：无支持的毛糙边界被拉顺；同样的边界有真实边缘时不动；有支持的细结构留下；
平面划分仍然合法（无缝、不交叉、挪开上层露出下层）；关掉时输出逐位不变。"""

import cv2
import numpy as np

from stage3 import arcs as A
from stage3 import paperstack as ps
from stage3 import regularize as R
from stage3 import tidy as T

GROUND = (255, 0, 255)
SIZE = (160, 120)


def _partition(labels: np.ndarray) -> dict:
    count = int(labels.max()) + 1
    area = np.bincount(labels.ravel(), minlength=count).astype(np.float64)
    colors = [f"#{(70 * i + 30) % 256:02x}{(150 * i + 60) % 256:02x}{(40 * i + 200) % 256:02x}" for i in range(count)]
    return {
        "labels": labels.astype(np.int32),
        "area": area,
        "saliency": np.zeros(count, np.float32),
        "chroma": np.zeros(count, np.float32),
        "hex": colors,
        "previews": {},
    }


def _ragged_split(seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """左右两块，分界是一条在 x = 80 附近 ±5 像素乱拐的竖线。返回 (标签图, 每行的分界 x)。"""
    rng = np.random.default_rng(seed)
    width, height = SIZE
    wiggle = np.convolve(rng.normal(0.0, 4.0, height + 6), np.ones(3) / 3.0, mode="same")[3:-3]
    edge = np.clip(np.round(80 + wiggle), 70, 90).astype(int)
    labels = np.zeros((height, width), np.int32)
    for y in range(height):
        labels[y, edge[y]:] = 1
    return labels, edge


def _texture(seed: int = 7) -> np.ndarray:
    """两侧同一种纹理（同均值、处处有梯度）：分界在图上没有任何依据。"""
    rng = np.random.default_rng(seed)
    width, height = SIZE
    noise = cv2.GaussianBlur(rng.normal(0.0, 1.0, (height, width)).astype(np.float32), (0, 0), 1.2)
    lab = np.zeros((height, width, 3), np.float32)
    lab[..., 0] = 0.55 + 0.12 * noise / noise.std()
    lab[..., 1] = 0.02
    return lab


def _step_on(labels: np.ndarray) -> np.ndarray:
    """平坦的两块颜色，阶跃正好沿着标签分界：分界有清楚的边缘支持。"""
    lab = np.zeros((*labels.shape, 3), np.float32)
    lab[..., 0] = np.where(labels == 1, 0.35, 0.8)
    lab[..., 2] = np.where(labels == 1, -0.05, 0.03)
    return lab


def _roughness(labels: np.ndarray) -> float:
    """每行分界 x 的二阶差分绝对值之和：越毛糙越大。"""
    edge = np.argmax(labels == 1, axis=1).astype(np.float64)
    return float(np.abs(np.diff(edge, 2)).sum())


def _params(**extra) -> dict:
    return {**T.TIDY_DEFAULTS, "tidy_scale": 6.0, **extra}


def test_ragged_unsupported_boundary_is_straightened():
    labels, _edge = _ragged_split()
    out, stats = T.tidy(_partition(labels), _texture(), _params(), SIZE)
    new = out["labels"]
    assert stats["supported_share"] < 0.3
    assert stats["changed_px"] > 0
    assert _roughness(new) < 0.5 * _roughness(labels)
    # 仍然是两块，各自连通，面积大体不变
    for label in (0, 1):
        assert cv2.connectedComponents((new == label).astype(np.uint8), connectivity=4)[0] - 1 == 1
        assert abs(int((new == label).sum()) - int((labels == label).sum())) < 0.1 * (labels == label).sum()


def test_same_boundary_with_edge_support_stays():
    labels, _edge = _ragged_split()
    out, stats = T.tidy(_partition(labels), _step_on(labels), _params(), SIZE)
    assert stats["supported_share"] > 0.9
    assert np.array_equal(out["labels"], labels)


def test_thin_supported_structure_survives():
    width, height = SIZE
    labels = np.zeros((height, width), np.int32)
    labels[:, 80:] = 1
    labels[20:100, 40:44] = 2  # 4 像素宽的竖条（吸管、镜腿）
    lab = _texture()
    lab[labels == 2, 0] = 0.1  # 竖条是清楚的暗线，四周是纹理
    out, _stats = T.tidy(_partition(labels), lab, _params(), SIZE)
    new = out["labels"]
    assert np.array_equal(new == 2, labels == 2)


def test_tidied_partition_stays_valid():
    rng = np.random.default_rng(11)
    width, height = SIZE
    # 几块大区域（最近种子），再用平滑的随机位移场把分界弄毛糙
    seeds = rng.uniform((0, 0), (width, height), (6, 2))
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    dx = cv2.GaussianBlur(rng.normal(0.0, 1.0, (height, width)).astype(np.float32), (0, 0), 2.0)
    dy = cv2.GaussianBlur(rng.normal(0.0, 1.0, (height, width)).astype(np.float32), (0, 0), 2.0)
    px = xs + 4.0 * dx / dx.std()
    py = ys + 4.0 * dy / dy.std()
    dist = (px[..., None] - seeds[:, 0]) ** 2 + (py[..., None] - seeds[:, 1]) ** 2
    labels = np.argmin(dist, axis=2).astype(np.int32)
    _, labels = np.unique(labels, return_inverse=True)
    labels = labels.reshape(height, width).astype(np.int32)
    count = int(labels.max()) + 1
    out, stats = T.tidy(_partition(labels), _texture(), _params(), SIZE)
    new = out["labels"]
    assert stats["changed_px"] > 0 and stats["vanished"] == 0
    # 区域一个不少，块数不多于原来
    before = T._component_counts(labels, count, 1)
    after = T._component_counts(new, count, 1)
    assert (after >= 1).sum() == (before >= 1).sum()
    assert (after <= before).all()
    def build(lab):
        part = _partition(lab)
        part["saliency"] = np.linspace(0.0, 0.9, count).astype(np.float32)
        shapes, _g, _st, arcs = A.build_shapes(part, 2.8, SIZE, {"geo_scale": 6.0, "arc_tuck_simplify": True})
        pm = A.planar_map(lab)
        fitted = [{"start": arc["commands"][0]["p"], "segs": [c for c in arc["commands"][1:] if c["op"] != "Z"]} for arc in arcs["arcs"]]
        return shapes, R.crossing_arcs(pm, fitted)

    # 交叉的弧不比整理前多（剩下的只是对角相接处 1 像素长的重合弧，整理前就有）
    _shapes, crossed_before = build(labels)
    shapes, crossed = build(new)
    assert len(crossed) <= len(crossed_before)

    def render(skip=None):
        canvas = np.zeros((height, width, 3), np.uint8)
        canvas[:] = GROUND
        for shape in sorted(shapes, key=lambda item: item["z"]):
            if shape["id"] == skip:
                continue
            cnts = [np.round(poly * 8).astype(np.int32).reshape(-1, 1, 2) for poly in ps._polygons(shape["commands"], 0.25)]
            cv2.fillPoly(canvas, cnts, ps._hex_rgb(shape["fill"]).tolist(), lineType=cv2.LINE_8, shift=3)
        return canvas

    assert not np.all(render() == GROUND, axis=2).any()
    for shape in shapes[1:]:
        assert not np.all(render(shape["id"]) == GROUND, axis=2).any()


def test_evidence_boost_relaxes_only_unsupported_arcs():
    labels, _edge = _ragged_split()
    for lab, expect_smooth in ((_texture(), True), (_step_on(labels), False)):
        support = T.support_for(labels, lab, T.TIDY_DEFAULTS)
        base = A.build_shapes(_partition(labels), 2.8, SIZE, {"geo_scale": 5.0})[3]
        boosted = A.build_shapes(_partition(labels), 2.8, SIZE, {"geo_scale": 5.0, "tidy_boost": 2.0, "arc_support": support})[3]
        inner = [arc for arc in boosted["arcs"] if arc["left"] >= 0 and arc["right"] >= 0]
        inner_base = [arc for arc in base["arcs"] if arc["left"] >= 0 and arc["right"] >= 0]
        n_boost = sum(len(arc["commands"]) for arc in inner)
        n_base = sum(len(arc["commands"]) for arc in inner_base)
        if expect_smooth:
            assert n_boost < n_base
        else:
            assert [a["commands"] for a in inner] == [a["commands"] for a in inner_base]


def test_off_by_default_and_draw_parameters():
    import stage3

    assert stage3.DEFAULTS["tidy_scale"] == 0.0 and stage3.DEFAULTS["tidy_boost"] == 0.0 and stage3.DEFAULTS["tidy_hidden"] == 0
    assert {"tidy_scale", "tidy_boost", "tidy_hidden"} <= stage3.DRAW_KEYS
    ill = stage3.parse_params({"preset": "illustration"})
    assert ill["tidy_boost"] > 0 and ill["tidy_hidden"] == 1
    assert stage3.parse_params({"preset": "faithful"})["tidy_scale"] == 0.0
    labels, _edge = _ragged_split()
    part = _partition(labels)
    same, stats = T.tidy(part, _texture(), T.TIDY_DEFAULTS, SIZE)
    assert same is part and stats is None
