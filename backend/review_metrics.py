"""用 run_metrics 的 SVG 和 JSON 生成分页审阅图和逐图指标对照。

例如：
  python backend/review_metrics.py --baseline /tmp/baseline \
    --round-1 /tmp/round1 --round-2 /tmp/round2 --out /tmp/illustration-review

每轮输入是含 latest.json 或 report.json 的目录，或自定义 --tag 对应的 JSON 路径。
SVG 与同轮 JSON 在同一目录，文件名与 run_metrics 一致。
添加 --sheets 另存静态 JPEG 联系图（sheets/page-01.jpg 等）。
"""

from __future__ import annotations

import argparse
from html import escape
from itertools import pairwise
import json
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageDraw, ImageOps

from bench_common import display_title, load_font
from metrics import render
from presets import load_manifest
from run_metrics import MAX_SIDE, _get, _safe

COLUMNS = (
    ("ΔE 均值", "color.full.mean", 1, 4),
    ("ΔE p90", "color.full.p90", 1, 4),
    ("边界召回", "boundary.all.recall", 100, 1),
    ("边界精确", "boundary.all.precision", 100, 1),
    ("无支持边界", "style.false_contour.unsupported_share", 100, 1),
    ("色块", "complexity.shape_count", 1, 0),
    ("色块锚点", "complexity.shape_anchors", 1, 0),
    ("勾线路径", "complexity.stroke_paths", 1, 0),
    ("勾线锚点", "complexity.stroke_anchors", 1, 0),
    ("SVG KiB", "complexity.svg_bytes", 1 / 1024, 1),
)

CSS = """
body {font: 15px system-ui, sans-serif; margin: 12px; background: #f5f5f5; color: #212121}
nav {display: flex; gap: 6px 14px; flex-wrap: wrap; margin-block: 10px}
a {color: #004e9f} h1 {font-size: 21px; margin: 8px 0} h2 {font-size: 16px; margin: 0 0 5px}
section {margin-block: 12px; padding: 9px; background: white; border: 1px solid #ddd}
.panels {display: grid; gap: 5px; grid-template-columns: repeat(var(--count), minmax(0, 1fr))}
figure {margin: 0; min-width: 0} figcaption {margin-bottom: 4px}
img {width: 100%; height: auto; display: block}
.missing {display: grid; place-content: center; background: #eee; color: #555; aspect-ratio: var(--ratio)}
table {border-collapse: collapse; background: white; font-variant-numeric: tabular-nums}
th, td {border: 1px solid #ddd; padding: 5px 8px; white-space: nowrap; text-align: right}
th:first-child {text-align: left} small {color: #555}
"""


def read_run(path: Path) -> tuple[Path, dict]:
    if path.is_dir():
        latest = path / "latest.json"
        fallback = path / "report.json"
        path = fallback if not latest.is_file() and fallback.is_file() else latest
    report = json.loads(path.read_text(encoding="utf-8"))
    return path.parent, report["samples"]


def display_size(width: int, height: int) -> tuple[int, int]:
    scale = min(1, MAX_SIDE / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def save_panels(sample: dict, runs: list, assets: Path, index: int) -> tuple[list, tuple[int, int]]:
    """渲染同一行到相同画布大小。缺旧 SVG 时保留位置，但仍可比较已有指标。"""
    sid = sample["id"]
    with Image.open(sample["abs_path"]) as raw:
        source = ImageOps.exif_transpose(raw).convert("RGB")
    svg_paths = [folder / f"{_safe(sid)}.svg" for _, folder, _ in runs]
    svgs = [path.read_text(encoding="utf-8") if path.is_file() else None for path in svg_paths]
    first_svg = next((svg for svg in svgs if svg is not None), None)
    canvas = render.svg_size(first_svg) if first_svg else source.size
    size = display_size(*canvas)
    original = f"{index}-original.jpg"
    source.resize(size, Image.Resampling.LANCZOS).save(assets / original, quality=95)
    panels = [("原图", original)]
    for col, ((label, _, _), svg) in enumerate(zip(runs, svgs), 1):
        if svg is None:
            panels.append((label, None))
            continue
        filename = f"{index}-{col}.png"
        Image.fromarray(render.render(svg, size)).save(assets / filename)
        panels.append((label, filename))
    return panels, size


def gallery_row(sample: dict, panels: list, size: tuple[int, int]) -> str:
    width, height = size
    short, sid = escape(sample["short"]), escape(sample["id"])
    rows = [f'<section id="{sid}"><h2>{short} <small>{sid} · {escape(sample["split"])}</small></h2>',
            f'<div class="panels" style="--count:{len(panels)};--ratio:{width}/{height};'
            f'max-width: min(100%, {len(panels) * width}px, {len(panels) * 62 * width / height:.2f}vh)">']
    for label, filename in panels:
        if filename is None:
            panel = '<div class="missing">缺 SVG</div>'
        else:
            url = f"assets/{filename}"
            panel = (f'<a href="{url}" target="_blank" title="打开大图">'
                     f'<img src="{url}" width="{width}" height="{height}" alt="{short} · {label}"></a>')
        rows.append(f"<figure><figcaption>{label}</figcaption>{panel}</figure>")
    rows.append("</div></section>")
    return "\n".join(rows)


def write_sheet(path: Path, assets: Path, rows: list) -> None:
    """复用已渲染面板，逐行按比例缩放并对齐各轮列中心。"""
    pad, gap, title_height = 12, 8, 28
    sizes = []
    for _, _, (width, height) in rows:
        scale = min(1, 448 / width, 510 / height)
        sizes.append((max(1, round(width * scale)), max(1, round(height * scale))))
    labels = [label for label, _ in rows[0][1]]
    font = load_font(18)
    cjk = bool(display_title("基线"))
    if not cjk:
        labels = ["Original", "Baseline", "Round 1", "Round 2"][:len(labels)]
    col_width = max(96, max(width for width, _ in sizes))
    sheet_width = 2 * pad + len(labels) * col_width + (len(labels) - 1) * gap
    sheet_height = 2 * pad + title_height + sum(title_height + height + gap for _, height in sizes) - gap
    sheet = Image.new("RGB", (sheet_width, sheet_height), "#f5f5f5")
    draw = ImageDraw.Draw(sheet)
    for col, label in enumerate(labels):
        x = pad + col * (col_width + gap) + col_width // 2
        draw.text((x, pad), label, font=font, fill="#242424", anchor="mt")
    y = pad + title_height
    for (sample, panels, _), (width, height) in zip(rows, sizes):
        title = f'{sample["id"]} · {sample["split"]}'
        if cjk:
            title = f'{sample["short"]} · {title}'
        draw.text((pad, y), title, font=font, fill="#242424")
        y += title_height
        for col, (_, filename) in enumerate(panels):
            x = pad + col * (col_width + gap) + (col_width - width) // 2
            if filename is None:
                draw.rectangle((x, y, x + width - 1, y + height - 1), fill="#e9e9e9")
                draw.text((x + width // 2, y + height // 2), "缺 SVG" if cjk else "Missing SVG",
                          font=font, fill="#555555", anchor="mm")
            else:
                with Image.open(assets / filename) as panel:
                    sheet.paste(panel.resize((width, height), Image.Resampling.LANCZOS), (x, y))
        y += height + gap
    sheet.save(path, quality=89, subsampling=0, optimize=True, progressive=True)


def comparison_table(samples: list[dict], old: tuple, new: tuple, per_page: int) -> str:
    old_label, _, old_records = old
    new_label, _, new_records = new
    paired = sum(s["id"] in old_records and s["id"] in new_records for s in samples)
    lines = [f"<h2>{old_label} → {new_label} <small>共同样张 {paired} / {len(samples)}</small></h2>",
             "<table><thead><tr><th>样张</th><th>样本集</th>"]
    lines.extend(f"<th>{label}</th>" for label, *_ in COLUMNS)
    lines.append("</tr></thead><tbody>")
    for index, sample in enumerate(samples):
        sid = sample["id"]
        before, after = old_records.get(sid, {}), new_records.get(sid, {})
        page = index // per_page + 1
        lines.append(f'<tr><th scope="row"><a href="page-{page}.html#{quote(sid, safe="")}">'
                     f'{escape(sample["short"])}</a></th><td>{escape(sample["split"])}</td>')
        for _, key, scale, digits in COLUMNS:
            a, b = _get(before, key), _get(after, key)
            a_text = "—" if a is None else f"{a * scale:.{digits}f}"
            b_text = "—" if b is None else f"{b * scale:.{digits}f}"
            delta = "" if a is None or b is None else f" <small>({(b - a) * scale:+.{digits}f})</small>"
            lines.append(f"<td>{a_text} → {b_text}{delta}</td>")
        lines.append("</tr>")
    lines.append("</tbody></table>")
    return "\n".join(lines)


def write_page(path: Path, title: str, nav: str, body: str) -> None:
    path.write_text(
        f'<!doctype html><html lang="zh"><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{title}</title><style>{CSS}</style><h1>{title}</h1>{nav}{body}{nav}</html>\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, help="样张清单（相对图像路径以仓库根目录为基准）")
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--round-1", required=True, type=Path)
    parser.add_argument("--round-2", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--per-page", type=int, default=3, help="每页样张数（默认 3）")
    parser.add_argument("--sheets", action="store_true", help="在输出目录的 sheets/ 中另存 JPEG 联系图")
    args = parser.parse_args(argv)
    if args.per_page < 1:
        parser.error("--per-page 必须至少为 1")
    samples = load_manifest(args.manifest)
    if not samples:
        parser.error("样张清单为空")
    runs = [(label, *read_run(path)) for label, path in
            (("基线", args.baseline), ("第 1 轮", args.round_1), ("第 2 轮", args.round_2)) if path]
    assets = args.out / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    sheets = args.out / "sheets"
    if args.sheets:
        sheets.mkdir(exist_ok=True)
    page_count = -(-len(samples) // args.per_page)
    nav = '<nav><a href="index.html">指标对照</a>' + "".join(
        f'<a href="page-{i}.html">第 {i} 页</a>' for i in range(1, page_count + 1)
    ) + "</nav>"
    for start in range(0, len(samples), args.per_page):
        page = start // args.per_page + 1
        rows = []
        for index, sample in enumerate(samples[start:start + args.per_page], start):
            panels, size = save_panels(sample, runs, assets, index)
            rows.append((sample, panels, size))
        body = "\n".join(gallery_row(*row) for row in rows)
        if args.sheets:
            filename = f"page-{page:02d}.jpg"
            write_sheet(sheets / filename, assets, rows)
            body = f'<p><a href="sheets/{filename}">打开本页 JPEG 联系图</a></p>' + body
        write_page(args.out / f"page-{page}.html", f"图像审阅 · 第 {page} / {page_count} 页", nav, body)
    tables = "".join(
        "<section>" + comparison_table(samples, old, new, args.per_page) + "</section>"
        for old, new in pairwise(runs)
    )
    intro = "<p>括号为相邻两轮的差值。边界召回、边界精确和无支持边界按百分比显示，差值单位为百分点。— 表示缺指标。</p>"
    write_page(args.out / "index.html", "逐图指标对照", nav, intro + tables)
    print(args.out / "index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
