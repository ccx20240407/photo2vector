"""保真度指标运行脚本。

默认（--set builtin）：四张内置样张按 run_stage3_benchmark.py 的同一调用顺序跑完整管线，
打分并写 outputs/metrics/latest.json、latest.md 和 ΔE 热图。样张清单见 samples/manifest.json，
记录按清单 id 作键。

  python backend/run_metrics.py
  python backend/run_metrics.py --set all --overview             # 15 张 + 总览联系表
  python backend/run_metrics.py --set tune --stage3 palette_k=12   # 参数覆盖
  python backend/run_metrics.py --images a.jpg b.png
  python backend/run_metrics.py --svg other.svg --image photo.jpg      # 给任意外部 SVG 打分
  python backend/run_metrics.py --save-baseline docs/metrics/baseline.json
  python backend/run_metrics.py --compare docs/metrics/baseline-2026-12-03-all.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import metrics  # noqa: E402
from metrics import render  # noqa: E402
from presets import ROOT, select_samples  # noqa: E402

OUT_DIR = ROOT / "outputs" / "metrics"
MAX_SIDE = 1024  # 与阶段一默认 max_side 一致，外部 SVG 也在同一画布尺寸上比

# 回归门槛：(方向, 绝对容差, 相对容差, 是否致命)。方向 -1 = 越低越好，+1 = 越高越好，0 = 只报告。
# 劣化幅度超过 max(绝对容差, 相对容差 × |基线值|) 才算回归。
SPECS: list[tuple[str, int, float, float, bool]] = [
    ("color.*.mean", -1, 0.005, 0.0, True),
    ("color.*.p90", -1, 0.010, 0.0, True),
    ("color.*.bad_frac", -1, 0.020, 0.0, True),
    ("color.*.largest_blob", -1, 0.020, 0.0, True),
    ("boundary.*.recall", +1, 0.020, 0.0, True),
    ("boundary.*.precision", +1, 0.020, 0.0, True),
    ("boundary.*.f1", +1, 0.020, 0.0, True),
    ("strokes.closed_ratio", +1, 0.020, 0.0, True),
    ("strokes.dangling_endpoints", -1, 5.0, 0.10, True),
    ("strokes.long_length_share", +1, 0.020, 0.0, True),
    ("strokes.ink_recall", +1, 0.020, 0.0, True),
    ("strokes.ink_precision", +1, 0.020, 0.0, True),
    ("consistency.*.mean", -1, 0.005, 0.0, True),
    ("consistency.*.frac_gt_005", -1, 0.010, 0.0, True),
    ("complexity.shape_count", -1, 5.0, 0.50, False),
    ("complexity.shape_anchors", -1, 50.0, 0.50, False),
    ("complexity.stroke_anchors", -1, 50.0, 0.50, False),
    ("complexity.svg_bytes", -1, 5000.0, 0.50, False),
]

HEADLINE = [
    ("ΔE均值", "color.full.mean"),
    ("ΔE p90", "color.full.p90"),
    (">0.10", "color.full.bad_frac"),
    ("最大壞塊", "color.full.largest_blob"),
    ("邊界召回", "boundary.all.recall"),
    ("邊界精確", "boundary.all.precision"),
    ("色塊召回", "boundary.shapes.recall"),
    ("路徑", "strokes.path_count"),
    ("閉合率", "strokes.closed_ratio"),
    ("懸空端點", "strokes.dangling_endpoints"),
    ("墨線召回", "strokes.ink_recall"),
    ("色塊", "complexity.shape_count"),
    ("錨點", "complexity.shape_anchors"),
    ("SVG KB", "complexity.svg_bytes"),
    ("一致性", "consistency.final.mean"),
]


def canvas_for(image_rgb: np.ndarray, max_side: int = MAX_SIDE) -> tuple[int, int]:
    """与 pipeline.resize_max 相同的取整规则。"""
    height, width = image_rgb.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return width, height
    scale = max_side / float(longest)
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def run_pipeline(path: Path, sample_id: str, stage2: dict | None = None, stage3: dict | None = None) -> dict:
    """与 run_stage3_benchmark.py 相同的自动管线调用顺序。"""
    from pipeline import get_diagnosis, load_rgb, run_phase1
    from stage2 import vectorize
    from stage3 import illustrate

    rgb = load_rgb(path)
    token = "stage3:" + sample_id
    diag = get_diagnosis(rgb, token)
    result = run_phase1(rgb, diag["recommended_params"], token=token, diagnosis=diag)
    if result.ink is None or result.oklab is None:
        raise RuntimeError(f"{path} 阶段一没有墨线或 OKLab")
    size = (result.stats["width"], result.stats["height"])
    vector = vectorize(result.ink, result.oklab, stage2 or None, source_key="bench:" + sample_id, display_size=size)
    out = illustrate(
        result.oklab,
        vector["vector_data"]["paths"],
        stage3 or None,
        display_size=size,
        source_key="bench:" + sample_id,
        paths_key="default",
        w_tex=diag.get("w_tex_256"),
        energy_norm=result.energy_norm,
    )
    return {"rgb": rgb, "size": size, "ink": result.ink, "paths": vector["vector_data"]["paths"], "illustration": out}


def stage1_ink(rgb: np.ndarray, token: str) -> np.ndarray:
    from pipeline import get_diagnosis, run_phase1

    diag = get_diagnosis(rgb, token)
    return run_phase1(rgb, diag["recommended_params"], token=token, diagnosis=diag).ink


def score_pipeline(name: str, path: Path, sample_id: str, out_dir: Path, stage2: dict | None = None,
                   stage3: dict | None = None, panels: list | None = None) -> dict:
    run = run_pipeline(path, sample_id, stage2, stage3)
    out = run["illustration"]
    record, art = metrics.score(
        run["rgb"],
        out["svg_text"],
        canvas=run["size"],
        ink=run["ink"],
        paths=run["paths"],
        previews={"final": out["previews"]["final"], "shapes": out["previews"]["shapes"]},
    )
    stats = out["illustration_stats"]
    record["pipeline_stats"] = {
        "shape_count": stats["shape_count"],
        "shape_anchors": stats["shape_anchors"],
        "stroke_paths": stats["stroke_paths"],
        "stage3_ms": stats["stage3_ms"],
    }
    _write_images(name, art, out_dir)
    (out_dir / f"{_safe(name)}.svg").write_text(out["svg_text"], encoding="utf-8")
    if panels is not None:  # 总览联系表：原图缩到画布尺寸 | 独立渲染
        ref = np.asarray(Image.fromarray(run["rgb"]).resize(run["size"], Image.BOX))
        panels.append((name, ref, art["full"]))
    return record


def score_external(name: str, svg_path: Path, image_path: Path, out_dir: Path, use_ink: bool) -> dict:
    from pipeline import load_rgb

    rgb = load_rgb(image_path)
    svg_text = svg_path.read_text(encoding="utf-8")
    canvas = canvas_for(rgb)
    native = render.svg_size(svg_text)
    if abs(native[0] / native[1] - canvas[0] / canvas[1]) > 0.01:
        print(f"  警告：{svg_path.name} 宽高比 {native} 与原图 {canvas} 不一致，按画布尺寸拉伸渲染", flush=True)
    ink = stage1_ink(rgb, "metrics:" + image_path.name) if use_ink else None
    record, art = metrics.score(rgb, svg_text, canvas=canvas, ink=ink)
    record["svg_native_size"] = list(native)
    _write_images(name, art, out_dir)
    return record


def _write_images(name: str, art: dict, out_dir: Path) -> None:
    Image.fromarray(art["heatmap"]).save(out_dir / f"heat_{_safe(name)}.png", optimize=True)


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name)


# ---------- 汇总、对比 ----------


def flatten(record: dict, prefix: str = "") -> dict:
    flat = {}
    for key, value in record.items():
        if key in {"timings_ms", "pipeline_stats", "canvas", "svg_native_size"}:
            continue
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, name + "."))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            flat[name] = float(value)
    return flat


def _spec(key: str):
    for pattern, direction, abs_tol, rel_tol, fatal in SPECS:
        parts, keys = pattern.split("."), key.split(".")
        if len(parts) == len(keys) and all(p == "*" or p == k for p, k in zip(parts, keys)):
            return direction, abs_tol, rel_tol, fatal
    return 0, 0.0, 0.0, False


def compare(current: dict, baseline: dict, scale: float = 1.0) -> tuple[list[str], list[str], list[str]]:
    """只比两边共有的样张键，并说明两边各跳过了哪些。"""
    lines, fails, warns = [], [], []
    base_samples = baseline.get("samples", {})
    common = [name for name in current["samples"] if name in base_samples]
    only_cur = [name for name in current["samples"] if name not in base_samples]
    only_base = [name for name in base_samples if name not in current["samples"]]
    lines.append(f"共同樣張 {len(common)} 個：{', '.join(common) or '（無）'}")
    if only_cur:
        lines.append(f"基線里沒有，跳過：{', '.join(only_cur)}")
    if only_base:
        lines.append(f"本次沒跑，跳過：{', '.join(only_base)}")
    if not common:
        fails.append("沒有共同樣張可比（鍵名不同？）")
    for name in common:
        record, base = current["samples"][name], base_samples[name]
        cur_flat, base_flat = flatten(record), flatten(base)
        lines.append(f"[{name}]")
        for key in sorted(cur_flat):
            if key not in base_flat:
                continue
            cur, old = cur_flat[key], base_flat[key]
            delta = cur - old
            direction, abs_tol, rel_tol, fatal = _spec(key)
            mark = ""
            if direction != 0:
                worse = -delta * direction
                limit = max(abs_tol, rel_tol * abs(old)) * scale
                if worse > limit:
                    mark = "  <-- 回歸" if fatal else "  <-- 注意"
                    (fails if fatal else warns).append(f"{name} {key}: {old:g} -> {cur:g}")
                elif worse < -limit:
                    mark = "  (改善)"
            if abs(delta) > 0 or mark:
                lines.append(f"  {key:40s} {old:12.5g} -> {cur:12.5g}  Δ {delta:+.5g}{mark}")
    return lines, fails, warns


def _get(record: dict, dotted: str):
    node = record
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _fmt(label: str, value) -> str:
    if value is None:
        return "-"
    if label == "SVG KB":
        return f"{value / 1024:.1f}"
    if isinstance(value, float):
        return f"{value:.3f}" if abs(value) < 10 else f"{value:.0f}"
    return str(value)


def aggregate(report: dict) -> dict:
    """按 split 求头部指标均值：tune / holdout / all（只含本次出现的样张）。"""
    meta = report.get("meta") or {}
    groups: dict[str, list[str]] = {"tune": [], "holdout": [], "all": []}
    for name in report["samples"]:
        split = (meta.get(name) or {}).get("split")
        if split in groups:
            groups[split].append(name)
        if split:
            groups["all"].append(name)
    out = {}
    for group, names in groups.items():
        if not names:
            continue
        row = {"n": len(names)}
        for _label, key in HEADLINE:
            vals = [_get(report["samples"][n], key) for n in names]
            vals = [v for v in vals if isinstance(v, (int, float))]
            if vals:
                row[key] = float(np.mean(vals))
        out[group] = row
    return out


AGG_LABEL = {"tune": "均值·調參集", "holdout": "均值·留出集", "all": "均值·全部"}


def _rows(report: dict) -> list[list[str]]:
    meta = report.get("meta") or {}
    rows = []
    for name, record in report["samples"].items():
        info = meta.get(name) or {}
        rows.append([info.get("short", name), info.get("split", "-")] + [_fmt(lab, _get(record, key)) for lab, key in HEADLINE])
    agg = report.get("aggregate") or {}
    for group in ("tune", "holdout", "all"):
        if group in agg:
            rows.append([f"{AGG_LABEL[group]}（{agg[group]['n']}）", ""] + [_fmt(lab, agg[group].get(key)) for lab, key in HEADLINE])
    return rows


def table(report: dict, markdown: bool = False) -> str:
    header = ["樣張", "集"] + [label for label, _ in HEADLINE]
    rows = _rows(report)
    if markdown:
        out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        out += ["| " + " | ".join(row) + " |" for row in rows]
        return "\n".join(out)
    widths = [max(_w(row[i]) for row in [header] + rows) for i in range(len(header))]
    return "\n".join("  ".join(cell + " " * (widths[i] - _w(cell)) for i, cell in enumerate(row)) for row in [header] + rows)


def _w(text: str) -> int:
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in text)


def markdown(report: dict) -> str:
    lines = [
        f"# 保真度指標 {report['date']}",
        "",
        f"渲染器：{report['renderer']}；模式：{report['mode']}。指標說明見 `docs/metrics/README.md`。",
        "",
    ]
    if report.get("overrides"):
        lines += [f"參數覆蓋：`{json.dumps(report['overrides'], ensure_ascii=False)}`", ""]
    lines += [
        "## 摘要",
        "",
        table(report, markdown=True),
        "",
        "## 全部數值",
        "",
    ]
    meta = report.get("meta") or {}
    for name, record in report["samples"].items():
        info = meta.get(name)
        lines.append(f"### {name}" + (f"（{info['short']}，{info['split']}）" if info else ""))
        lines.append("")
        lines.append("| 指標 | 值 |")
        lines.append("|---|---|")
        for key, value in flatten(record).items():
            lines.append(f"| `{key}` | {value:g} |")
        lines.append("")
    return "\n".join(lines)


def parse_kv(items: list[str] | None) -> dict:
    """KEY=VALUE 列表 → dict；值优先按 JSON 解析（数字、true、[..]），否则当字符串。"""
    out: dict = {}
    for item in items or []:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"参数要写成 KEY=VALUE：{item!r}")
        try:
            out[key.strip()] = json.loads(raw)
        except json.JSONDecodeError:
            out[key.strip()] = raw
    return out


def check_overrides(stage2: dict, stage3: dict) -> None:
    """未知键会被两个阶段静默忽略，这里提前报错。"""
    from stage2 import DEFAULTS as D2
    from stage3 import DEFAULTS as D3

    for label, params, known in (("--stage2", stage2, D2), ("--stage3", stage3, D3)):
        bad = [k for k in params if k not in known]
        if bad:
            raise ValueError(f"{label} 没有这些参数：{', '.join(bad)}（可用：{', '.join(sorted(known))}）")


def write_overview(panels: list, meta: dict, path: Path, per_row: int = 3, height: int = 300) -> None:
    """每张样张一对「原图 | 独立渲染」，每行 per_row 张，标注短名和集。"""
    from bench_common import display_title, load_font
    from PIL import ImageDraw

    def fit(arr):
        im = Image.fromarray(arr)
        return im.resize((max(1, round(im.width * height / im.height)), height), Image.LANCZOS)

    font = load_font(18)
    pad, head = 8, 28
    cells = []
    for name, ref, rend in panels:
        info = meta.get(name) or {}
        cells.append((f"{info.get('short', name)} · {info.get('split', '')}".strip(" ·"), fit(ref), fit(rend)))
    cell_w = max(a.width + b.width + 4 for _, a, b in cells)
    rows_n = -(-len(cells) // per_row)
    sheet = Image.new("RGB", (per_row * (cell_w + pad) + pad, rows_n * (height + head + pad) + pad), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    for i, (title, a, b) in enumerate(cells):
        x = pad + (i % per_row) * (cell_w + pad)
        y = pad + (i // per_row) * (height + head + pad)
        draw.text((x, y + 4), display_title(title), fill=(20, 20, 20), font=font)
        sheet.paste(a, (x, y + head))
        sheet.paste(b, (x + a.width + 4, y + head))
    sheet.save(path, optimize=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Photo2Vector 保真度指标")
    parser.add_argument("--images", nargs="+", type=Path, help="对任意图片跑完整管线并打分")
    parser.add_argument("--svg", nargs="+", type=Path, help="给外部 SVG 打分（与 --image 一一对应）")
    parser.add_argument("--image", nargs="+", type=Path, help="--svg 对应的原图")
    parser.add_argument("--no-ink", action="store_true", help="--svg 模式下不跑阶段一，跳过边界覆盖")
    parser.add_argument("--set", dest="sample_set", choices=["builtin", "tune", "holdout", "all"], default=None,
                        help="按 samples/manifest.json 选样张（默认 builtin，即四张内置）")
    parser.add_argument("--stage2", nargs="+", metavar="KEY=VALUE", help="覆盖阶段二参数（值按 JSON 解析，否则当字符串）")
    parser.add_argument("--stage3", nargs="+", metavar="KEY=VALUE", help="覆盖阶段三参数")
    parser.add_argument("--overview", action="store_true", help="另写总览联系表（原图 | 独立渲染）")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="输出目录（默认 outputs/metrics）")
    parser.add_argument("--tag", default="latest", help="输出文件名前缀（默认 latest）")
    parser.add_argument("--save-baseline", type=Path, help="把本次结果另存为基线 JSON（同名 .md 一并写出）")
    parser.add_argument("--compare", type=Path, help="与基线 JSON 对比；有指标回归超过容差时退出码为 1")
    parser.add_argument("--tolerance-scale", type=float, default=1.0, help="所有回归容差乘以此系数")
    args = parser.parse_args(argv)

    try:
        stage2, stage3 = parse_kv(args.stage2), parse_kv(args.stage3)
        check_overrides(stage2, stage3)
    except ValueError as exc:
        parser.error(str(exc))
    if args.sample_set and (args.svg or args.images):
        parser.error("--set 不能和 --svg / --images 同时用")
    args.out.mkdir(parents=True, exist_ok=True)
    samples: dict[str, dict] = {}
    meta: dict[str, dict] = {}
    panels: list = []
    overrides = {k: v for k, v in (("stage2", stage2), ("stage3", stage3)) if v}
    if args.svg:
        if not args.image or len(args.image) != len(args.svg):
            parser.error("--svg 需要同样数量的 --image")
        mode = "svg"
        for svg_path, image_path in zip(args.svg, args.image):
            name = svg_path.stem
            print(f"[{name}] {svg_path} vs {image_path}", flush=True)
            samples[name] = score_external(name, svg_path, image_path, args.out, not args.no_ink)
    elif args.images:
        mode = "images"
        for path in args.images:
            name = path.stem
            print(f"[{name}] {path}", flush=True)
            samples[name] = score_pipeline(name, path, path.name, args.out, stage2, stage3, panels)
    else:
        which = args.sample_set or "builtin"
        mode = "set:" + which
        for sample in select_samples(which):
            name = sample["id"]
            print(f"[{name}] {sample['short']} ({sample['split']})", flush=True)
            samples[name] = score_pipeline(name, sample["abs_path"], name, args.out, stage2, stage3, panels)
            meta[name] = {"short": sample["short"], "split": sample["split"], "kind": sample["kind"], "file": sample["file"]}

    report = {
        "date": _dt.date.today().isoformat(),
        "mode": mode,
        "renderer": render.renderer_version(),
        "samples": samples,
    }
    if meta:
        report["meta"] = meta
        report["aggregate"] = aggregate(report)
    if overrides:
        report["overrides"] = overrides
    if args.overview and panels:
        overview = args.out / f"overview_{args.tag}.png"
        write_overview(panels, meta, overview)
        print(f"總覽 {overview}", flush=True)
    print("\n" + table(report), flush=True)
    json_text = json.dumps(report, ensure_ascii=False, indent=2)
    (args.out / f"{args.tag}.json").write_text(json_text, encoding="utf-8")
    (args.out / f"{args.tag}.md").write_text(markdown(report), encoding="utf-8")
    print(f"\n写出 {args.out / (args.tag + '.json')}", flush=True)
    if args.save_baseline:
        args.save_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.save_baseline.write_text(json_text, encoding="utf-8")
        args.save_baseline.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
        print(f"基线写到 {args.save_baseline}", flush=True)
    if args.compare:
        baseline = json.loads(args.compare.read_text(encoding="utf-8"))
        lines, fails, warns = compare(report, baseline, args.tolerance_scale)
        print("\n与基线对比：" + str(args.compare), flush=True)
        print("\n".join(lines), flush=True)
        for item in warns:
            print(f"注意（不致命）：{item}", flush=True)
        if fails:
            print("\n指标回归：", flush=True)
            for item in fails:
                print(f"  - {item}", flush=True)
            return 1
        print("\n没有超过容差的回归", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
