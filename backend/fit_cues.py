"""离线拟合综合线索的权重（stage3/cues.py 的 WEIGHTS、BIAS），以及剪影平涂用的两组（zones.py、figure.py）。只在开发时用，产品不调用。

做法：样张跑一遍色调分离的合并，在三个时刻（刚切好格子、去色带之后、合并完）取全部相邻的两块，量出线索；
两块各自主要落在物体图（samples/objects）的哪样东西上，相同记 0、不同记 1；用逻辑回归拟合。每一对的权重取较小一块面积的平方根，
每张图、每个时刻的总权重相同。权重只用调参集（split=tune）定，留出集只报告准确度。

  python backend/fit_cues.py                 # 打印新权重和 AUC（0.5 = 瞎猜，1 = 全对），与现在写在代码里的对比
  python backend/fit_cues.py --workers 4
  python backend/fit_cues.py --sharp          # 十条线索加虚实层五条（zones.py 的 WEIGHTS、BIAS），黑白照片不参与
  python backend/fit_cues.py --figure         # 每块像不像主角（figure.py 的 WEIGHTS、BIAS），参照是 samples/figures 的剪影
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from metrics import objects  # noqa: E402
from presets import select_samples  # noqa: E402

PURE = 0.7  # 一块至少这么大比例落在同一样东西上，才知道它属于哪样
SEEN = 0.3  # 一块至少这么大比例落在物体图可用的像素上
CAP = 1200  # 每张图每个时刻最多取这么多对，免得碎的图占满
FIGURES = Path(__file__).resolve().parents[1] / "samples" / "figures"  # 主角的剪影，来历见该目录的 README


def pairs_of(labels: np.ndarray, graph_inputs: dict, reference: np.ndarray, deep: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """一张标签图上的 (线索, 是不是两样东西, 权重)。deep：虚实层（zones.sharp），给了就在后面加上它的五条。"""
    import cv2
    from stage3 import cues, zones

    count = int(labels.max()) + 1
    found = cues.table(labels, graph_inputs["base"], graph_inputs["ink"])
    step = cues.steps(found, labels, graph_inputs["paint"])
    ref = cv2.resize(reference.astype(np.float32), labels.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(np.int64)
    ok = objects.interior(ref, objects.MARGIN + 1)
    things = int(ref.max()) + 1
    table = np.bincount(labels[ok].astype(np.int64) * things + ref[ok], minlength=count * things).reshape(count, things)
    seen, owner = table.sum(axis=1), table.argmax(axis=1)
    area = np.maximum(found.node[:, 0], 1.0)
    known = (seen >= np.maximum(4, SEEN * area)) & (table.max(axis=1) >= PURE * np.maximum(seen, 1))
    r, s = found.pairs[:, 0], found.pairs[:, 1]
    good = known[r] & known[s]
    clues = cues.features(found, step)
    if deep is not None:
        layers = cv2.resize(deep.astype(np.float32), labels.shape[::-1], interpolation=cv2.INTER_LINEAR)[..., : zones.SHARP]
        mean = zones.means(labels, layers)[1].tolist()
        clues = np.column_stack([clues, np.array([zones.contrast(mean[a], mean[b]) for a, b in zip(r.tolist(), s.tolist())])])
    return clues[good], (owner[r] != owner[s])[good].astype(np.float64), np.sqrt(np.minimum(area[r], area[s]))[good]


def collect(sample_id: str, sharp: bool = False) -> tuple[str, list]:
    from pipeline import load_rgb
    from run_metrics import run_pipeline
    from stage3 import cues, tonesplit, zones

    reference = objects.load(sample_id)["map"]
    path = next(s["abs_path"] for s in select_samples("all") if s["id"] == sample_id)
    seen: dict = {}
    rows: list = []
    plain = tonesplit._Graph

    class Watched(plain):
        """只旁观：不改合并的结果。"""

        def __init__(self, cells, paint, col, sal, tex, ink, opts, weak_edges=None, clues=None):
            seen.update(cells=cells, paint=paint, ink=ink, base=cues.fields(col) if clues is None else clues)
            seen["deep"] = zones.sharp(load_rgb(path), cells.shape[::-1]) if sharp and not zones.grey(np.asarray(col)) else None
            super().__init__(cells, paint, col, sal, tex, ink, opts, weak_edges, clues)
            self.note()

        def note(self):
            _, labels = np.unique(self.roots()[seen["cells"]], return_inverse=True)
            if not sharp or seen["deep"] is not None:
                rows.append(pairs_of(labels.reshape(seen["cells"].shape), seen, reference, seen["deep"]))

        def merge_bands(self):
            super().merge_bands()
            self.note()

        def merge_cap(self, target):
            super().merge_cap(target)
            self.note()

    tonesplit._Graph = Watched
    try:
        # 采样时关掉综合线索：合并的过程不随现在的权重变，重跑得到同样的结果
        run_pipeline(path, sample_id, None, {"preset": "flat", "ts_cue_apart": 0.0})
    finally:
        tonesplit._Graph = plain
    return sample_id, rows


def fit(x: np.ndarray, y: np.ndarray, w: np.ndarray, ridge: float = 1.0) -> tuple[np.ndarray, float]:
    """加权逻辑回归（牛顿法），线索先标准化，ridge 是标准化后权重的平方惩罚。返回 (原尺度的权重, 常数)。"""
    w = w / w.mean()
    mean = np.average(x, axis=0, weights=w)
    spread = x.std(axis=0) + 1e-9
    z = np.column_stack([(x - mean) / spread, np.ones(len(x))])
    beta = np.zeros(z.shape[1])
    penalty = np.append(np.full(x.shape[1], ridge), 0.0)
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-np.clip(z @ beta, -60, 60)))
        grad = z.T @ (w * (y - p)) - penalty * beta
        hess = (z * (w * p * (1 - p))[:, None]).T @ z + np.diag(penalty + 1e-9)
        delta = np.linalg.solve(hess, grad)
        beta += delta
        if np.abs(delta).max() < 1e-8:
            break
    coef = beta[:-1] / spread
    return coef, float(beta[-1] - (coef * mean).sum())


def auc(y: np.ndarray, score: np.ndarray, w: np.ndarray) -> float:
    """加权 AUC：随机取一对「不同」和一对「相同」，前者得分更高的概率。"""
    order = np.argsort(score, kind="mergesort")
    y, w, score = y[order], w[order], score[order]
    neg = np.cumsum(w * (1 - y))
    # 同分的算一半
    start = np.searchsorted(score, score, side="left")
    end = np.searchsorted(score, score, side="right") - 1
    before = np.where(start > 0, neg[np.maximum(start - 1, 0)], 0.0)
    return float((w * y * (before + neg[end]) / 2).sum() / max((w * y).sum() * neg[-1], 1e-12))


def collect_figure(sample_id: str) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """一张样张上中等的块：(名字, 十样量, 每块有几成是主角, 面积)。"""
    import cv2
    import stage3
    from PIL import Image
    from run_metrics import run_pipeline
    from stage3 import figure, zones

    path = next(s["abs_path"] for s in select_samples("all") if s["id"] == sample_id)
    seen: dict = {}
    plain_draw, plain_nodes = stage3.draw, figure._nodes
    stage3.draw = lambda scene, *_more: seen.update(scene=scene) or {"illustration_stats": {}, "timings_ms": {}}
    figure._nodes = lambda labels, links, maps: seen.update(labels=labels, found=plain_nodes(labels, links, maps)) or seen["found"]
    try:
        run_pipeline(path, sample_id, None, {"preset": "flat"})
        figure.outline(zones.maps(seen["scene"]))
    finally:
        stage3.draw, figure._nodes = plain_draw, plain_nodes
    labels, (found, area) = seen["labels"], seen["found"]
    mask = np.asarray(Image.open(FIGURES / f"{sample_id}.png").convert("L"))
    mask = cv2.resize(mask, labels.shape[::-1], interpolation=cv2.INTER_NEAREST) > 127
    return sample_id, found, np.bincount(labels.ravel(), mask.ravel().astype(float), len(area)) / area, area


def fit_figure(workers: int) -> int:
    """每块按面积分两份算：里面是主角的那份记 1，是背景的那份记 0。每张图的总权重相同。"""
    from stage3 import figure

    samples = [s for s in select_samples("all") if (FIGURES / f"{s['id']}.png").is_file()]
    with ProcessPoolExecutor(workers) as pool:
        rows = {name: rest for name, *rest in pool.map(collect_figure, [s["id"] for s in samples])}
    groups = {label: [s["id"] for s in samples if (s["split"] == "tune") == tune] for label, tune in (("调参集", True), ("留出集", False))}

    def halves(name: str):
        found, share, area = rows[name]
        ones, zeros = np.ones(len(share)), np.zeros(len(share))
        return np.vstack([found, found]), np.r_[ones, zeros], np.r_[area * share, area * (1.0 - share)] / area.sum()

    coef, bias = fit(*(np.concatenate(part) for part in zip(*map(halves, groups["调参集"]))))
    for label, names in groups.items():
        for kind, w, b in (("代码里的权重", np.array(figure.WEIGHTS), figure.BIAS), ("新拟合", coef, bias)):
            scores = {name: rows[name][0] @ w + b for name in names}
            right = [float((area * np.where(scores[name] > 0, share, 1.0 - share)).sum() / area.sum()) for name in names for _f, share, area in [rows[name]]]
            print(f"{label} {len(names)} 张，{kind}：每张单独算再平均的 AUC {np.mean([auc(y, x @ w + b, v) for x, y, v in map(halves, names)]):.3f}，分对的面积 {np.mean(right):.3f}")
    print(f"WEIGHTS = ({', '.join(f'{v:.3f}' for v in coef)})\nBIAS = {bias:.3f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="离线拟合综合线索的权重")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--sharp", action="store_true", help="十条线索加虚实层五条（zones.py）")
    parser.add_argument("--figure", action="store_true", help="每块像不像主角（figure.py）")
    args = parser.parse_args()
    if args.figure:
        return fit_figure(args.workers)
    from stage3 import cues, zones

    samples = [s for s in select_samples("all") if objects.load(s["id"]) is not None]
    rng = np.random.default_rng(0)
    data, single = {True: [], False: []}, {True: [], False: []}
    with ProcessPoolExecutor(args.workers) as pool:
        for (_name, rows), sample in zip(pool.map(collect, [s["id"] for s in samples], [args.sharp] * len(samples)), samples):
            single[sample["split"] == "tune"] += [rows] if rows else []
            for x, y, w in rows:
                pick = np.arange(len(y)) if len(y) <= CAP else rng.choice(len(y), CAP, replace=False)
                data[sample["split"] == "tune"].append((x[pick], y[pick], w[pick] / max(w[pick].sum(), 1e-9)))
    tune, held = ([np.concatenate(part) for part in zip(*data[key])] for key in (True, False))
    coef, bias = fit(*tune)
    print(f"相邻对：调参集 {len(tune[1])}，留出集 {len(held[1])}")
    if args.sharp:
        plain = fit(tune[0][:, : len(cues.NAMES)], *tune[1:])
        for label, key in (("调参集", True), ("留出集", False)):  # 每张、每个时刻单独算再平均：照片之间不互相比
            means = [np.mean([np.mean([auc(y, x[:, : len(w)] @ w + b, v) for x, y, v in rows if 0 < y.mean() < 1]) for rows in single[key]])
                     for w, b in (plain, (np.array(zones.WEIGHTS), zones.BIAS), (coef, bias))]
            print(f"{label} {len(single[key])} 张，AUC：十条线索重新拟合 {means[0]:.3f}，代码里的十五条 {means[1]:.3f}，十五条新拟合 {means[2]:.3f}")
        print(f"WEIGHTS = ({', '.join(f'{v:.3f}' for v in coef)})\nBIAS = {bias:.3f}")
        return 0
    for label, (x, y, w) in (("调参集", tune), ("留出集", held)):
        color = np.hypot(x[:, 1], 1.5 * x[:, 0])
        print(f"{label} AUC：只看平均颜色差 {auc(y, color, w):.3f}，代码里的权重 {auc(y, cues.odds(x), w):.3f}，新拟合 {auc(y, x @ coef + bias, w):.3f}")
    for name, old, new in zip(cues.NAMES, cues.WEIGHTS, coef):
        print(f"  {name:8} {old:8.2f} -> {new:8.2f}")
    print(f"WEIGHTS = ({', '.join(f'{v:.2f}' for v in coef)})\nBIAS = {bias:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
