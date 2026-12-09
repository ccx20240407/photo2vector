r"""用独立 resvg 渲染衡量人工标注轮廓在 SVG 中的覆盖率。

用法：
  python backend/run_contour_probes.py probes.json --run base=outputs/base \
      --run variant=outputs/variant --out /tmp/contour-probes.json

标注格式：{"probes": [{"sample_id": "toy", "name": "左肩", "points": [[0.1, 0.2], [0.2, 0.3]]}]}。
每个结果目录内读取 <sample_id>.svg。points 以原图左上为原点，沿整张画布的宽高
分别归一化到 [0, 1]，包含画布边沿。曲线按折线解释，以实际 SVG 画布取样，
无需内容包围盒。每个样本代表一段等弧长的中点，默认相邻间隔至多 1 px。

shapes_only 取去线渲染的相邻色差边界。full 取完整渲染的相邻色差边界，
以及完整渲染和去线渲染之间有可见色差的笔画区域骨架。画布外侧不补边。
报告覆盖率为指定半径内存在任意候选像素的采样点比例，不评估边缘方向或身份。
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from metrics import boundary, render

SAMPLE_SPACING_PX = 1.0


@dataclass
class Probe:
    sample_id: str
    name: str
    points: np.ndarray
    note: str | None


def load_probes(path: Path) -> list[Probe]:
    data = json.loads(path.read_text(encoding="utf-8"))
    records = data.get("probes") if isinstance(data, dict) else None
    if not isinstance(records, list) or not records:
        raise ValueError("probes 必须是非空数组")
    probes = []
    names = set()
    for index, record in enumerate(records, 1):
        if not isinstance(record, dict):
            raise ValueError(f"标注 {index} 必须是对象")
        sample_id, name = record.get("sample_id"), record.get("name")
        if (not isinstance(sample_id, str) or not sample_id.strip()
                or any(char in sample_id for char in "/\\")
                or not isinstance(name, str) or not name.strip()):
            raise ValueError(f"标注 {index} 需有有效的 sample_id 和 name")
        points = np.asarray(record.get("points"), dtype=float)
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
                or not np.all(np.isfinite(points) & (points >= 0) & (points <= 1))):
            raise ValueError(f"标注 {index} 的 points 需有至少两个 [0, 1] 内的 (x, y) 坐标")
        key = (sample_id, name)
        if key in names:
            raise ValueError(f"标注 {index} 与已有轮廓重名：{sample_id} / {name}")
        names.add(key)
        note = record.get("note")
        if note is not None and not isinstance(note, str):
            raise ValueError(f"标注 {index} 的 note 必须是字符串")
        probes.append(Probe(sample_id, name, points, note))
    return probes


def sample_curve(points: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float]:
    # 以像素中心为整数坐标，归一化的 0 和 1 则落在画布边沿。
    pixels = points * size - 0.5
    keep = np.r_[True, np.any(np.diff(pixels, axis=0) != 0, axis=1)]
    pixels = pixels[keep]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pixels, axis=0), axis=1))]
    length = float(arc[-1])
    count = math.ceil(length / SAMPLE_SPACING_PX)
    if not count:
        return np.empty((0, 2)), length
    centers = (np.arange(count) + 0.5) * length / count
    return np.column_stack([np.interp(centers, arc, axis) for axis in pixels.T]), length


def candidate_trees(svg: str, size: tuple[int, int]) -> dict[str, cKDTree]:
    shapes = render.render(render.shapes_only(svg), size, crisp=True)
    full = render.render(svg, size, crisp=True)
    masks = {
        "shapes_only": boundary.fill_boundaries(shapes),
        "full": boundary.fill_boundaries(full) | boundary.stroke_pixels(full, shapes),
    }
    return {mode: cKDTree(np.column_stack(np.nonzero(mask)[::-1])) for mode, mask in masks.items()}


def score_svg(svg: str, probes: list[Probe], *, radius_fraction: float = 0.003,
              min_radius_px: float = 2.0) -> list[dict]:
    size = render.svg_size(svg)
    if min(size) <= 0:
        raise ValueError(f"SVG 画布尺寸无效：{size}")
    radius = max(min_radius_px, radius_fraction * max(size))
    trees = candidate_trees(svg, size)
    rows = []
    for probe in probes:
        samples, length = sample_curve(probe.points, size)
        count = len(samples)
        scores = {}
        for mode, tree in trees.items():
            distances, _ = tree.query(samples)
            hits = int(np.count_nonzero(distances <= radius))
            scores[mode] = {"coverage": hits / count if count else None, "hits": hits}
        rows.append({
            "sample_id": probe.sample_id,
            "name": probe.name,
            "note": probe.note,
            "status": "ok" if count else "zero_length",
            "canvas": list(size),
            "radius_px": radius,
            "length_px": length,
            "samples": count,
            **scores,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("probes", type=Path)
    parser.add_argument("--run", action="append", required=True, metavar="LABEL=DIRECTORY")
    parser.add_argument("--radius-fraction", type=float, default=0.003, help="半径占画布长边的比例")
    parser.add_argument("--min-radius-px", type=float, default=2, help="最小半径（像素）")
    parser.add_argument("--out", type=Path, help="JSON 输出路径，默认输出到 stdout")
    args = parser.parse_args()
    radii = [args.radius_fraction, args.min_radius_px]
    if not all(math.isfinite(radius) and radius >= 0 for radius in radii) or max(radii) == 0:
        parser.error("半径参数必须是有限非负数，且至少一项大于零")
    try:
        probes_by_id = defaultdict(list)
        for probe in load_probes(args.probes):
            probes_by_id[probe.sample_id].append(probe)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(f"{args.probes}: {exc}")

    runs = {}
    for run in args.run:
        label, sep, directory = run.partition("=")
        if not sep or not label or not directory or label in runs:
            parser.error("--run 需使用不重复的 LABEL=DIRECTORY")
        folder = Path(directory)
        if not folder.is_dir():
            parser.error(f"结果目录不存在：{folder}")
        results = []
        for sample_id, probes in probes_by_id.items():
            path = folder / f"{sample_id}.svg"
            if not path.is_file():
                results.extend({
                    "sample_id": sample_id,
                    "name": probe.name,
                    "note": probe.note,
                    "status": "missing_svg",
                    "samples": None,
                    "shapes_only": None,
                    "full": None,
                } for probe in probes)
                continue
            results.extend(score_svg(path.read_text(encoding="utf-8"), probes,
                                     radius_fraction=args.radius_fraction, min_radius_px=args.min_radius_px))
        runs[label] = {"directory": str(folder), "results": results}

    report = {
        "annotations": str(args.probes),
        "renderer": render.renderer_version(),
        "radius": {"reference": "canvas_long_side", "fraction": args.radius_fraction, "min_px": args.min_radius_px},
        "sample_spacing_max_px": SAMPLE_SPACING_PX,
        "fill_edge_delta_e_oklab": boundary.FILL_EDGE_DE,
        "runs": runs,
    }
    body = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(body, encoding="utf-8")
    else:
        print(body, end="")


if __name__ == "__main__":
    main()
