"""Read two finished snapshots and build a compact contact sheet per preset.

Run from the repository root. Use --gallery for a standalone local HTML gallery
with the unchanged source images and SVG exports linked from each preview.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from html import escape
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import NamedTemporaryFile

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))

from bench_common import display_title, load_font
from metrics import render
from presets import load_manifest

STYLES = {"illustration": "勾线平涂", "flat": "无线平涂"}
NAME = re.compile(r"[A-Za-z0-9_-]+")


def safe_name(name: str) -> str:
    if not NAME.fullmatch(name):
        raise ValueError(f"Invalid snapshot or sample name: {name!r}")
    return name


def digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def samples_from(manifest: Path) -> list[dict]:
    samples = load_manifest(manifest)
    if not samples:
        raise ValueError("The manifest has no samples")
    for sample in samples:
        safe_name(sample["id"])
    return samples


def read_snapshot(runs: Path, version: str, style: str, samples: list[dict]) -> tuple[Path, dict]:
    folder = runs / safe_name(version) / style
    path = folder / "report.json"
    report = read_json(path)
    if report["overrides"]["stage3"]["preset"] != style:
        raise ValueError(f"Wrong preset in {path}")
    wanted = {sample["id"] for sample in samples}
    for label, found in (("report", set(report["samples"])),
                         ("SVGs", {svg.stem for svg in folder.glob("*.svg")})):
        if wanted != found:
            raise ValueError(f"{folder} {label}: missing {sorted(wanted - found)}; extra {sorted(found - wanted)}")
    for sample in samples:
        meta = report["meta"][sample["id"]]
        for key in ("file", "split", "kind"):
            if meta[key] != sample[key]:
                raise ValueError(f"Manifest differs at {path}: {sample['id']} {key}")
    return folder, report


@dataclass(frozen=True)
class Panel:
    label: str
    preview: Path
    original: Path


@dataclass(frozen=True)
class Row:
    sample: dict
    panels: tuple[Panel, ...]
    size: tuple[int, int]


class PreviewCache:
    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.renderer_key = digest(render.renderer_version().encode())[:12]
        self.source_hashes = {}
        self.hits = 0
        self.writes = 0

    def save(self, image: Image.Image, path: Path, **options) -> None:
        # Other review processes may share this directory. Publish complete files only.
        with NamedTemporaryFile(dir=self.folder, suffix=path.suffix, delete=False) as stream:
            temp = Path(stream.name)
        try:
            image.save(temp, **options)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        self.writes += 1

    def source(self, path: Path, size: tuple[int, int]) -> Path:
        if path not in self.source_hashes:
            self.source_hashes[path] = digest(path.read_bytes())
        key = self.source_hashes[path]
        out = self.folder / f"source-{key}-{size[0]}x{size[1]}.jpg"
        if out.is_file():
            self.hits += 1
            return out
        with Image.open(path) as raw:
            preview = ImageOps.exif_transpose(raw).convert("RGB").resize(size, Image.Resampling.LANCZOS)
        self.save(preview, out, quality=95)
        return out

    def svg(self, blob: bytes, size: tuple[int, int]) -> Path:
        out = self.folder / f"svg-{self.renderer_key}-{digest(blob)}-{size[0]}x{size[1]}.png"
        if out.is_file():
            self.hits += 1
            return out
        self.save(Image.fromarray(render.render(blob.decode("utf-8"), size)), out)
        return out


def get_rows(cache: PreviewCache, samples: list[dict], reference_dir: Path, candidate_dir: Path,
             reference: str, candidate: str) -> list[Row]:
    rows = []
    for sample in samples:
        sid = sample["id"]
        reference_svg, candidate_svg = (folder / f"{sid}.svg" for folder in (reference_dir, candidate_dir))
        reference_blob, candidate_blob = (path.read_bytes() for path in (reference_svg, candidate_svg))
        size = render.svg_size(reference_blob.decode("utf-8"))
        if size != render.svg_size(candidate_blob.decode("utf-8")):
            raise ValueError(f"Canvas sizes changed for {sid}")
        source = sample["abs_path"]
        rows.append(Row(sample, (
            Panel("原图", cache.source(source, size), source),
            Panel(reference, cache.svg(reference_blob, size), reference_svg),
            Panel(candidate, cache.svg(candidate_blob, size), candidate_svg),
        ), size))
    return rows


def contact_sheet(path: Path, rows: list[Row], title: str, page: int, pages: int, *, compact: bool = False) -> None:
    pad, gap, group_gap, line_height = (8, 4, 8, 18) if compact else (12, 6, 12, 27)
    max_width, max_height = (118, 129) if compact else (360, 376)
    groups = [rows[i:i + 2] for i in range(0, len(rows), 2)]
    sizes = []
    for row in rows:
        width, height = row.size
        scale = min(1, max_width / width, max_height / height)
        sizes.append((max(1, round(width * scale)), max(1, round(height * scale))))
    col_count = len(rows[0].panels)
    col_width = max_width if compact else max(max(width for width, _ in sizes), 180)
    group_width = col_count * col_width + (col_count - 1) * gap
    row_heights = [max(height for _, height in sizes[i:i + 2]) for i in range(0, len(rows), 2)]
    group_count = max(map(len, groups))
    sheet_width = 2 * pad + group_count * group_width + (group_count - 1) * group_gap
    sheet_height = 2 * pad + 2 * line_height + sum(h + line_height + gap for h in row_heights) - gap
    sheet = Image.new("RGB", (sheet_width, sheet_height), "#f5f5f5")
    draw = ImageDraw.Draw(sheet)
    font = load_font(12 if compact else 17)
    cjk = bool(display_title("原图") == "原图")
    draw.text((pad, pad), f"{display_title(title)} · {page}/{pages}", font=font, fill="#202020")
    labels = [panel.label for panel in rows[0].panels]
    if not cjk:
        labels[0] = "Original"
    y = pad + line_height
    for slot in range(group_count):
        group_x = pad + slot * (group_width + group_gap)
        for column, label in enumerate(labels):
            x = group_x + column * (col_width + gap) + col_width // 2
            draw.text((x, y), label, font=font, fill="#202020", anchor="mt")
    y += line_height
    for index, group in enumerate(groups):
        height = row_heights[index]
        for slot, row in enumerate(group):
            width, side_height = sizes[2 * index + slot]
            group_x = pad + slot * (group_width + group_gap)
            sid, split = row.sample["id"], row.sample["split"]
            name = f"{sid} · {split}"
            if cjk:
                name = f'{row.sample["short"]} · {name}'
            draw.text((group_x, y), name, font=font, fill="#202020")
            for column, panel in enumerate(row.panels):
                x = group_x + column * (col_width + gap) + (col_width - width) // 2
                top = y + line_height + (height - side_height) // 2
                with Image.open(panel.preview) as preview:
                    sheet.paste(preview.resize((width, side_height), Image.Resampling.LANCZOS), (x, top))
        y += line_height + height + gap
    sheet.save(path, quality=89, subsampling=0, optimize=True, progressive=True)


HTML_STYLE = """
body{font:16px system-ui,sans-serif;margin:16px;background:#f6f6f6;color:#202020}
nav{margin:12px 0;display:flex;gap:10px;flex-wrap:wrap}
section{background:white;margin-bottom:12px;padding:10px}
h2{font-size:1.1rem;margin:0 0 8px}
.panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px}
figure{margin:0;min-width:0} img{display:block;width:100%;height:auto}
figcaption{display:flex;align-items:baseline;gap:6px;flex-wrap:wrap;margin-bottom:4px}
"""


def gallery_page(path: Path, style: str, rows: list[Row], page: int, pages: int) -> None:
    links = " ".join(f'<a href="page-{i:02}.html">{i}</a>' for i in range(1, pages + 1))
    other = next(preset for preset in STYLES if preset != style)
    nav = (f'<nav><a href="../{other}/page-{page:02}.html">{STYLES[other]}</a>'
           f'<a href="page-{page:02}.jpg">联系图 JPEG</a> {links}</nav>')
    parts = ['<!doctype html><html lang="zh"><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width,initial-scale=1">',
             f"<title>{STYLES[style]} · 第 {page} 页</title><style>{HTML_STYLE}</style>",
             f"<h1>{STYLES[style]} · 第 {page}/{pages} 页</h1>", nav]
    for row in rows:
        sid = row.sample["id"]
        title = escape(f'{row.sample["short"]} · {sid} · {row.sample["split"]}')
        max_width = round(192 * row.size[0] / row.size[1], 1)
        parts.append(f'<section id="{sid}"><h2>{title}</h2>'
                     f'<div class="panels" style="max-width:{max_width}vh">')
        for index, panel in enumerate(row.panels):
            preview = f"{sid}-{index}{panel.preview.suffix}"
            target = f"{sid}{panel.original.suffix}" if index == 0 else f"{sid}-{index}.svg"
            preview_dir = path.parent / "previews"
            source_dir = path.parent / "sources" if index else path.parent.parent / "originals"
            for directory, filename, asset in ((preview_dir, preview, panel.preview),
                                               (source_dir, target, panel.original)):
                directory.mkdir(exist_ok=True)
                destination = directory / filename
                if directory == preview_dir or index or style == next(iter(STYLES)):
                    shutil.copyfile(asset, destination)
            original_href = f"sources/{target}" if index else f"../originals/{target}"
            target_label = "原始 SVG" if index else "全尺寸原图"
            parts.append(f'<figure><figcaption>{escape(panel.label)} '
                         f'<a href="{original_href}">{target_label}</a></figcaption>'
                         f'<a href="previews/{preview}"><img src="previews/{preview}" '
                         f'width="{row.size[0]}" height="{row.size[1]}" alt="{title}"></a></figure>')
        parts.append("</div></section>")
    parts.append(nav + "</html>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def make_review(runs: Path, reference: str, candidate: str, samples: list[dict], out: Path,
                cache_dir: Path, per_page: int = 8, gallery: bool = False,
                compact_dir: Path | None = None, crops: Path | None = None) -> tuple[int, int]:
    cache = PreviewCache(cache_dir)
    pages = -(-len(samples) // per_page)
    style_rows = {}
    for style in STYLES:
        reference_dir, reference_report = read_snapshot(runs, reference, style, samples)
        candidate_dir, candidate_report = read_snapshot(runs, candidate, style, samples)
        for sample in samples:
            sid = sample["id"]
            for folder, report in ((reference_dir, reference_report), (candidate_dir, candidate_report)):
                if not (folder / f"{sid}.svg").stat().st_size or not report["samples"][sid].get("canvas"):
                    raise ValueError(f"Empty SVG or missing canvas: {folder}/{sid}")
        directory = out / style
        directory.mkdir(parents=True, exist_ok=True)
        rows = get_rows(cache, samples, reference_dir, candidate_dir, reference, candidate)
        style_rows[style] = rows
        for offset in range(0, len(rows), per_page):
            page = offset // per_page + 1
            page_rows = rows[offset:offset + per_page]
            contact_sheet(directory / f"page-{page:02}.jpg", page_rows, f"{STYLES[style]} ({style})", page, pages)
            if gallery:
                gallery_page(directory / f"page-{page:02}.html", style, page_rows, page, pages)
    if gallery:
        links = " ".join(f'<a href="{style}/page-01.html">{label}</a>' for style, label in STYLES.items())
        title = f"{escape(reference)} → {escape(candidate)} · {len(samples)} 张"
        (out / "index.html").write_text(
            f'<!doctype html><html lang="zh"><meta charset="utf-8"><title>{title}</title>'
            f'<style>{HTML_STYLE}</style><h1>{title}</h1><nav>{links}</nav></html>\n', encoding="utf-8")
    if compact_dir or crops:
        combined = combine_presets(style_rows, reference, candidate)
    if compact_dir:
        compact_dir.mkdir(parents=True, exist_ok=True)
        compact_pages = -(-len(combined) // 8)
        for offset in range(0, len(combined), 8):
            page = offset // 8 + 1
            path = compact_dir / f"intrinsic-check-{candidate}-{page}.jpg"
            contact_sheet(path, combined[offset:offset + 8], f"{reference} → {candidate}", page, compact_pages,
                          compact=True)
    if crops:
        write_crops(out, combined, read_json(crops))
    return cache.hits, cache.writes


def combine_presets(style_rows: dict, reference: str, candidate: str) -> list[Row]:
    rows = []
    labels = (f"{reference} ink", f"{candidate} ink", f"{reference} flat", f"{candidate} flat")
    for ink, flat in zip(style_rows["illustration"], style_rows["flat"], strict=True):
        if ink.size != flat.size:
            raise ValueError(f"Preset canvas sizes differ: {ink.sample['id']}")
        selected = ink.panels[1:] + flat.panels[1:]
        panels = (ink.panels[0],) + tuple(Panel(label, p.preview, p.original) for label, p in zip(labels, selected))
        rows.append(Row(ink.sample, panels, ink.size))
    return rows


def write_crops(out: Path, rows: list[Row], boxes: dict) -> None:
    directory = out / "crops"
    directory.mkdir(exist_ok=True)
    available = {row.sample["id"]: row for row in rows}
    for sid, box in boxes.items():
        row = available[sid]
        left, top, right, bottom = box
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError(f"Expected normalized [left, top, right, bottom]: {sid} {box}")
        width, height = row.size
        region = tuple(round(ratio * size) for ratio, size in zip(box, (width, height, width, height)))
        crop_width, crop_height = region[2] - region[0], region[3] - region[1]
        if not min(crop_width, crop_height):
            raise ValueError(f"Crop is smaller than a pixel: {sid}")
        max_width, max_height, gap, head = 320, 350, 5, 27
        scale = min(max_width / crop_width, max_height / crop_height)
        size = (max(1, round(scale * crop_width)), max(1, round(scale * crop_height)))
        sheet = Image.new("RGB", (5 * (size[0] + gap) + gap, size[1] + head + gap), "#f5f5f5")
        draw = ImageDraw.Draw(sheet)
        font = load_font(16)
        for index, panel in enumerate(row.panels):
            x = gap + index * (size[0] + gap)
            draw.text((x, gap), display_title(panel.label), font=font, fill="#202020")
            with Image.open(panel.preview) as image:
                sheet.paste(image.crop(region).resize(size, Image.Resampling.LANCZOS), (x, head))
        sheet.save(directory / f"{sid}.jpg", quality=92, subsampling=0, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default="base")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--runs", type=Path, default=ROOT / "outputs/intrinsic")
    parser.add_argument("--manifest", type=Path, default=ROOT / "samples/manifest.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--per-page", type=int, default=8)
    parser.add_argument("--gallery", action="store_true")
    parser.add_argument("--compact-dir", type=Path, help="Also write compact side-by-side dual-preset JPEGs here")
    parser.add_argument("--crops", type=Path, help="JSON mapping sample IDs to normalized [left, top, right, bottom]")
    args = parser.parse_args()
    if args.per_page < 1:
        parser.error("--per-page must be positive")
    out = args.out or args.runs / "review" / safe_name(args.candidate)
    cache = args.cache or args.runs / "review" / ".cache"
    hits, writes = make_review(args.runs, args.reference, args.candidate, samples_from(args.manifest),
                               out, cache, args.per_page, args.gallery, args.compact_dir, args.crops)
    print(f"{out}: {hits} cached previews, {writes} new previews")


if __name__ == "__main__":
    main()
