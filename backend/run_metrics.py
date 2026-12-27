"""保真度指标运行脚本。

默认（--set builtin）：四张内置样张按 run_stage3_benchmark.py 的同一调用顺序跑完整管线，
打分并写 outputs/metrics/latest.json、latest.md 和 ΔE 热图。样张清单见 samples/manifest.json，
记录按清单 id 作键。

  python backend/run_metrics.py
  python backend/run_metrics.py --set all --overview             # 清单全部样张 + 总览联系表
  python backend/run_metrics.py --set tune --stage3 palette_k=12   # 参数覆盖
  python backend/run_metrics.py --images a.jpg b.png
  python backend/run_metrics.py --svg other.svg --image photo.jpg      # 给任意外部 SVG 打分
  python backend/run_metrics.py --save-baseline docs/metrics/baseline.json
  python backend/run_metrics.py --compare docs/metrics/baseline-2026-12-03-all.json
  python backend/run_metrics.py --style-of ref.png out.svg       # 只用位图能量的风格性质（参考插画、任意渲染）

风格指标（style.*）只供参考：--compare 列出它们的变化，但不判回归。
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
    ("objects.*.stuck", -1, 0.020, 0.0, True),
    ("objects.*.lost", -1, 0.050, 0.0, True),
    ("objects.*.whole", +1, 0.050, 0.0, False),
    ("objects.pairs_mean", -1, 0.100, 0.0, True),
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
    ("粘連", "objects.shapes.stuck"),
    ("丟失", "objects.shapes.lost"),
    ("手標粘連", "objects.pairs_mean"),
    ("路徑", "strokes.path_count"),
    ("閉合率", "strokes.closed_ratio"),
    ("懸空端點", "strokes.dangling_endpoints"),
    ("墨線召回", "strokes.ink_recall"),
    ("色塊", "complexity.shape_count"),
    ("錨點", "complexity.shape_anchors"),
    ("SVG KB", "complexity.svg_bytes"),
    ("一致性", "consistency.final.mean"),
]

# 风格指标（绘制层）摘要表；--compare 只报告变化，不判回归。
STYLE_HEADLINE = [
    ("填色", "style.palette.fills"),
    ("色·90%", "style.palette.colors_90"),
    ("色·95%", "style.palette.colors_95"),
    ("色系·95%", "style.palette.families_95"),
    ("明度檔", "style.palette.steps_mean"),
    ("假輪廓", "style.false_contour.unsupported_share"),
    ("假輪廓長", "style.false_contour.unsupported_per_diag"),
    ("碎斑", "style.patches.area"),
    ("直線", "style.geometry.shapes.straight_share"),
    ("圓弧", "style.geometry.shapes.arc_share"),
    ("拐點/100px", "style.geometry.shapes.inflections_per_100px"),
    ("多餘轉角", "style.geometry.shapes.excess_turn_deg_per_100px"),
    ("錨點/塊", "style.geometry.shapes.anchors_per_shape"),
    ("線寬眾數", "style.lines.width_modal_share"),
    ("有線邊界", "style.lines.boundary_stroked_share"),
    ("線在邊界", "style.lines.stroke_on_boundary_share"),
    ("平塗", "style.raster.flat_share"),
]

# --style-of 位图模式的表头
RASTER_HEADLINE = [
    ("平塗", "flat_share"),
    ("色·90%", "palette.colors_90"),
    ("色·95%", "palette.colors_95"),
    ("色系", "palette.families"),
    ("色系·95%", "palette.families_95"),
    ("中性", "palette.neutral_share"),
    ("明度檔", "palette.steps_mean"),
    ("明度檔max", "palette.steps_max"),
    ("細暗線", "lines.thin_dark_share"),
    ("細暗線長", "lines.thin_dark_length_diag"),
    ("線寬px", "lines.thin_dark_width_px"),
]


def canvas_for(image_rgb: np.ndarray, max_side: int = MAX_SIDE) -> tuple[int, int]:
    """与 pipeline.resize_max 相同的取整规则。"""
    height, width = image_rgb.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return width, height
    scale = max_side / float(longest)
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def run_pipeline(path: Path, sample_id: str, stage2: dict | None = None, stage3: dict | None = None, focus: list | None = None,
                 sketches: Path | None = None) -> dict:
    """与 run_stage3_benchmark.py 相同的自动管线调用顺序。focus：重点区域的框（相对坐标），见 backend/closeup.py。"""
    import auto_focus
    import closeup
    import find_faces
    import segment_objects
    from pipeline import get_diagnosis, load_rgb, run_phase1
    from stage2 import vectorize
    from stage3 import draw, extract, illustrate

    rgb = load_rgb(path)
    token = "stage3:" + sample_id
    diag = get_diagnosis(rgb, token)
    result = run_phase1(rgb, diag["recommended_params"], token=token, diagnosis=diag)
    if result.ink is None or result.oklab is None:
        raise RuntimeError(f"{path} 阶段一没有墨线或 OKLab")
    size = (result.stats["width"], result.stats["height"])
    vector = vectorize(result.ink, result.oklab, stage2 or None, source_key="bench:" + sample_id, display_size=size)
    inputs = (result.oklab, vector["vector_data"]["paths"], stage3 or None)
    options = {
        "display_size": size,
        "source_key": "bench:" + sample_id,
        "paths_key": "default",
        "w_tex": diag.get("w_tex_256"),
        "energy_norm": result.energy_norm,
        "source_rgb": rgb,
    }
    # 分物体（可选，--stage3 objects=1）：没装模型时说明原因，按不分物体继续
    objects, note = segment_objects.for_params(rgb, stage3)
    if note["status"] != "off":
        print("  " + segment_objects.describe(note), flush=True)
    if objects is not None:
        options["objects"] = objects
    # 先认东西再画（可选，--stage3 sketch=1）：给了 --sketches 就用那个文件夹里现成的草稿，否则用小模型在本地写；再找出要放大细画的脸和字
    plan, sketch_note = _sketch(rgb, sample_id, stage3, sketches)
    if sketch_note:
        print("  " + sketch_note, flush=True)
    spots, zoomed = auto_focus.for_params(rgb, stage3, size, plan) if plan else (None, {"status": "off"})
    # 自动画脸（可选，--stage3 faces=1）：同上
    faces, note = find_faces.for_params(rgb, stage3) if not plan else (None, {"status": "off"})
    scene = {}
    if focus or faces or plan:
        scene = extract(*inputs, **options)
        if focus or faces or spots:
            scene = closeup.add_focus(scene, rgb, focus, stage3 or None, stage2=stage2, objects=objects, faces=faces, spots=spots)
        if zoomed["status"] != "off":
            print("  " + auto_focus.describe(auto_focus.report(zoomed, scene)), flush=True)
        out = draw({**scene, "sketch": plan} if plan else scene)
    else:
        out = illustrate(*inputs, **options)
    if note["status"] != "off":
        print("  " + closeup.describe_faces(closeup.report_faces(note, scene)), flush=True)
    return {"rgb": rgb, "size": size, "ink": result.ink, "paths": vector["vector_data"]["paths"], "illustration": out}


def _sketch(rgb: np.ndarray, sample_id: str, stage3: dict | None, folder: Path | None) -> tuple[dict | None, str]:
    """这张图的草稿和一句话说明；没开时为 (None, "")。"""
    import local_sketch

    path = None if folder is None else Path(folder) / f"{sample_id}.json"
    given = path.read_text(encoding="utf-8") if path is not None and path.is_file() else None
    plan, note = local_sketch.for_params(rgb, stage3, given)
    return plan, local_sketch.describe(note)


def stage1_ink(rgb: np.ndarray, token: str) -> np.ndarray:
    from pipeline import get_diagnosis, run_phase1

    diag = get_diagnosis(rgb, token)
    return run_phase1(rgb, diag["recommended_params"], token=token, diagnosis=diag).ink


def score_pipeline(name: str, path: Path, sample_id: str, out_dir: Path, stage2: dict | None = None,
                   stage3: dict | None = None, panels: list | None = None, focus: list | None = None, sketches: Path | None = None) -> dict:
    extra = {name: value for name, value in (("focus", focus), ("sketches", sketches)) if value}
    run = run_pipeline(path, sample_id, stage2, stage3, **extra)
    out = run["illustration"]
    record, art = metrics.score(
        run["rgb"],
        out["svg_text"],
        canvas=run["size"],
        ink=run["ink"],
        paths=run["paths"],
        previews={"final": out["previews"]["final"], "shapes": out["previews"]["shapes"]},
        things=metrics.objects.load(sample_id),
    )
    stats = out["illustration_stats"]
    record["pipeline_stats"] = {
        "shape_count": stats["shape_count"],
        "shape_anchors": stats["shape_anchors"],
        "stroke_paths": stats["stroke_paths"],
        "stage3_ms": stats["stage3_ms"],
    }
    if stats.get("focus") is not None:
        record["pipeline_stats"]["focus"] = stats["focus"]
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
    if art.get("false_contour") is not None:  # 假轮廓：绿 = 原图有边缘，蓝 = 只有墨线支持，红 = 无支持
        Image.fromarray(art["false_contour"]).save(out_dir / f"fc_{_safe(name)}.png", optimize=True)


def style_of(paths: list[Path]) -> dict:
    """位图模式：图片直接读；.svg 按自身尺寸（长边不超过 MAX_SIDE）用 resvg 渲染后再量。"""
    from metrics import style

    out = {}
    for path in paths:
        if path.suffix.lower() == ".svg":
            svg_text = path.read_text(encoding="utf-8")
            native = render.svg_size(svg_text)
            scale = min(1.0, MAX_SIDE / float(max(native)))
            rgb = render.render(svg_text, (max(1, round(native[0] * scale)), max(1, round(native[1] * scale))))
        else:
            rgb = np.asarray(Image.open(path).convert("RGB"))
        out[path.name] = style.raster_style(rgb)
        out[path.name]["size"] = [int(rgb.shape[1]), int(rgb.shape[0])]
    return out


def style_of_table(results: dict, markdown: bool = False) -> str:
    header = ["圖"] + [label for label, _ in RASTER_HEADLINE]
    rows = [[name] + [_fmt(lab, _get(rec, key)) for lab, key in RASTER_HEADLINE] for name, rec in results.items()]
    return _render_table(header, rows, markdown)


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name)


# ---------- 汇总、对比 ----------


def flatten(record: dict, prefix: str = "") -> dict:
    flat = {}
    for key, value in record.items():
        if key in {"timings_ms", "pipeline_stats", "canvas", "svg_native_size", "families_detail"}:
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
            if key not in base_flat or key.startswith("style."):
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
    lines += style_delta_lines(current, baseline, common)
    return lines, fails, warns


def style_delta_lines(current: dict, baseline: dict, common: list[str]) -> list[str]:
    """风格指标的变化：只供参考，不判回归（门槛要等 M-1 量出现状后再定）。"""
    keys = [key for _label, key in STYLE_HEADLINE]
    has = [n for n in common if _get(baseline["samples"][n], "style") is not None]
    if not has:
        return ["風格指標：基線里沒有 style 塊，跳過"] if common else []
    out = ["風格指標變化（只供參考，不判回歸）："]
    for name in has:
        cur, old = current["samples"][name], baseline["samples"][name]
        diffs = []
        for label, key in STYLE_HEADLINE:
            a, b = _get(old, key), _get(cur, key)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a != b:
                diffs.append(f"{label} {_fmt(label, a)}→{_fmt(label, b)}")
        out.append(f"  [{name}] " + ("；".join(diffs) if diffs else "無變化"))
    for label, key in STYLE_HEADLINE:
        a = [_get(baseline["samples"][n], key) for n in has]
        b = [_get(current["samples"][n], key) for n in has]
        if all(isinstance(v, (int, float)) for v in a + b) and a != b:
            out.append(f"  均值 {label:10s} {np.mean(a):10.4g} -> {np.mean(b):10.4g}")
    return out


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
        for _label, key in HEADLINE + STYLE_HEADLINE:
            vals = [_get(report["samples"][n], key) for n in names]
            vals = [v for v in vals if isinstance(v, (int, float))]
            if vals:
                row[key] = float(np.mean(vals))
        out[group] = row
    return out


AGG_LABEL = {"tune": "均值·調參集", "holdout": "均值·留出集", "all": "均值·全部"}


def _rows(report: dict, columns: list) -> list[list[str]]:
    meta = report.get("meta") or {}
    rows = []
    for name, record in report["samples"].items():
        info = meta.get(name) or {}
        rows.append([info.get("short", name), info.get("split", "-")] + [_fmt(lab, _get(record, key)) for lab, key in columns])
    agg = report.get("aggregate") or {}
    for group in ("tune", "holdout", "all"):
        if group in agg:
            rows.append([f"{AGG_LABEL[group]}（{agg[group]['n']}）", ""] + [_fmt(lab, agg[group].get(key)) for lab, key in columns])
    return rows


def table(report: dict, markdown: bool = False, columns: list | None = None) -> str:
    columns = columns or HEADLINE
    header = ["樣張", "集"] + [label for label, _ in columns]
    return _render_table(header, _rows(report, columns), markdown)


def style_table(report: dict, markdown: bool = False) -> str:
    return table(report, markdown, STYLE_HEADLINE)


def _render_table(header: list[str], rows: list[list[str]], markdown: bool) -> str:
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
        "## 風格指標（繪制層，只供參考）",
        "",
        style_table(report, markdown=True),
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
    parser.add_argument("--focus", action="store_true", help="用样张清单里手标的重点框（focus 字段）做重点区域；只对 --set 起作用")
    parser.add_argument("--sketches", type=Path, metavar="文件夹", help="--stage3 sketch=1 时用这里现成的草稿（如 samples/sketches），没有的才用小模型写")
    parser.add_argument("--overview", action="store_true", help="另写总览联系表（原图 | 独立渲染）")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="输出目录（默认 outputs/metrics）")
    parser.add_argument("--tag", default="latest", help="输出文件名前缀（默认 latest）")
    parser.add_argument("--save-baseline", type=Path, help="把本次结果另存为基线 JSON（同名 .md 一并写出）")
    parser.add_argument("--compare", type=Path, help="与基线 JSON 对比；有指标回归超过容差时退出码为 1")
    parser.add_argument("--tolerance-scale", type=float, default=1.0, help="所有回归容差乘以此系数")
    parser.add_argument("--style-of", nargs="+", type=Path, metavar="IMAGE",
                        help="位图模式：只量能从位图得到的风格性质（参考插画、任意图片或 SVG 渲染），不跑管线")
    args = parser.parse_args(argv)
    if args.style_of:
        results = style_of(args.style_of)
        print(style_of_table(results), flush=True)
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / f"{args.tag}_style_of.json"
        path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n写出 {path}", flush=True)
        return 0

    try:
        stage2, stage3 = parse_kv(args.stage2), parse_kv(args.stage3)
        check_overrides(stage2, stage3)
    except ValueError as exc:
        parser.error(str(exc))
    if args.sample_set and (args.svg or args.images):
        parser.error("--set 不能和 --svg / --images 同时用")
    if args.focus and (args.svg or args.images):
        parser.error("--focus 用的是样张清单里的框，不能和 --svg / --images 同时用")
    args.out.mkdir(parents=True, exist_ok=True)
    samples: dict[str, dict] = {}
    meta: dict[str, dict] = {}
    panels: list = []
    overrides = {k: v for k, v in (("stage2", stage2), ("stage3", stage3), ("focus", bool(args.focus))) if v}
    # 指标量的是「像不像原图」，调色（stage3/grade.py）、重新配色（stage3/scheme.py）是故意不像：没有明说时一律在换颜色之前量
    stage3 = {"grade_vivid": 0, "sk_color": 0, **stage3}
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
            samples[name] = score_pipeline(name, path, path.name, args.out, stage2, stage3, panels, sketches=args.sketches)
    else:
        which = args.sample_set or "builtin"
        mode = "set:" + which
        for sample in select_samples(which):
            name = sample["id"]
            print(f"[{name}] {sample['short']} ({sample['split']})", flush=True)
            samples[name] = score_pipeline(name, sample["abs_path"], name, args.out, stage2, stage3, panels,
                                           sample.get("focus") if args.focus else None, args.sketches)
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
    print("\n風格指標（只供參考）\n" + style_table(report), flush=True)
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
