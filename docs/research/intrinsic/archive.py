"""Verify snapshots and official review/probe outputs, then build the offline archive."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from html import escape
from html.parser import HTMLParser
from io import BytesIO, StringIO
import math
from pathlib import Path
import re
from statistics import fmean
from tempfile import TemporaryDirectory
from urllib.parse import quote, unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from review import ROOT, STYLES, digest, make_review, read_json, read_snapshot, samples_from
from run_contour_probes import SAMPLE_SPACING_PX, boundary, load_probes, render, score_svg

VERSIONS = ("base", *(f"r{i:02}" for i in range(1, 10)))
STUDY = Path("docs/research/intrinsic")
RESULTS = STUDY / "results"
DIAGNOSTICS = Path("diagnostics")
ANNOTATIONS = STUDY / "diagnostic-curves.json"
REVIEW_CROPS = ("tile", "mj03_piano_portrait", "sci_astronaut", "nasa_williams",
                "commons_gambian_portrait", "commons_efremov_cat")
GRAYSCALE = {"sci_camera", "sci_eagle", "sci_gravel", "sci_grass"}
COHORTS = ("all", "main_color", "holdout", "added")
METRICS = {
    "shape_count": "complexity.shape_count",
    "shape_anchors": "complexity.shape_anchors",
    "stroke_paths": "complexity.stroke_paths",
    "stroke_anchors": "complexity.stroke_anchors",
    "svg_bytes": "complexity.svg_bytes",
    "full_delta_e_mean": "color.full.mean",
    "full_delta_e_p90": "color.full.p90",
    "full_bad_pct": "color.full.bad_frac",
    "full_largest_blob_pct": "color.full.largest_blob",
    "shape_boundary_recall_pct": "boundary.shapes.recall",
    "shape_boundary_precision_pct": "boundary.shapes.precision",
    "full_boundary_recall_pct": "boundary.all.recall",
    "full_boundary_precision_pct": "boundary.all.precision",
    "unsupported_boundary_pct": "style.false_contour.unsupported_share",
    "unsupported_boundary_per_diag": "style.false_contour.unsupported_per_diag",
}
VERSION_FIELDS = ("version", "style", "revision", "renderer")


def cohort_flags(sample: dict) -> dict:
    return {
        "all": True,
        "main_color": sample["kind"] != "illustration" and sample["id"] not in GRAYSCALE,
        "holdout": sample["split"] == "holdout",
        "added": sample["id"].startswith("commons_"),
    }


def values(record: dict) -> dict:
    metrics = {}
    for name, key in METRICS.items():
        value = record
        for part in key.split("."):
            value = value[part]
        if not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError(f"Non-finite metric: {key}")
        metrics[name] = round(100 * value, 6) if name.endswith("_pct") else value
    return metrics


def audit_runs(runs: Path, versions: list[str], samples: list[dict], manifest_sha: str) -> tuple[list[dict], dict]:
    rows, snapshots = [], {}
    hashes = {sample["id"]: digest(sample["abs_path"].read_bytes()) for sample in samples}
    for sample in samples:
        registered = sample.get("import_sha256")
        if registered and registered != hashes[sample["id"]]:
            raise ValueError(f"Source SHA-256 differs: {sample['id']}")
    renderer = None
    for version in versions:
        revision = None
        config_signature = None
        for style in STYLES:
            folder, report = read_snapshot(runs, version, style, samples)
            snapshots[version, style] = folder
            revision = revision or report["revision"]
            renderer = renderer or report["renderer"]
            if report["revision"] != revision or report["renderer"] != renderer:
                raise ValueError(f"Revision or renderer differs: {folder}")
            if report.get("manifest_sha256") != manifest_sha:
                raise ValueError(f"Report was scored with another manifest: {folder}")
            for sample in samples:
                sid = sample["id"]
                svg_sha = digest((folder / f"{sid}.svg").read_bytes())
                record = report["samples"][sid]
                signature = [revision, hashes[sid], renderer, style]
                checkpoint = read_json(folder / ".samples" / f"{sid}.json")
                suffix = checkpoint["signature"][4:]
                if len(suffix) > 1 or (suffix and not re.fullmatch(r"[0-9a-f]{64}", suffix[0])):
                    raise ValueError(f"Invalid checkpoint config fingerprint: {folder}/{sid}")
                if config_signature is None:
                    config_signature = suffix
                if (checkpoint["signature"][:4] != signature or suffix != config_signature
                        or checkpoint["svg_sha256"] != svg_sha
                        or checkpoint["metrics"] != record):
                    raise ValueError(f"Checkpoint disagrees with report, input or SVG: {folder}/{sid}")
                rows.append(dict(version=version, style=style, revision=revision, renderer=renderer,
                                 id=sid, split=sample["split"], kind=sample["kind"],
                                 **{name: int(flag) for name, flag in cohort_flags(sample).items() if name != "all"},
                                 input_sha256=hashes[sid], svg_sha256=svg_sha, **values(record)))
    return rows, snapshots


def official_diagnostics(runs: Path, versions: list[str], samples: list[dict], snapshots: dict) -> dict[Path, Path]:
    """Read the real review sheets and recompute the official contour measurements."""
    files = {}
    sample_ids = {sample["id"] for sample in samples}
    if not set(REVIEW_CROPS) <= sample_ids:
        raise ValueError("Official crop sample IDs are missing from the manifest")
    page_names = {f"page-{i:02}.jpg" for i in range(1, -(-len(samples) // 8) + 1)}
    crop_names = {f"{sid}.jpg" for sid in REVIEW_CROPS}
    probes = defaultdict(list)
    for probe in load_probes(ROOT / ANNOTATIONS):
        if probe.sample_id not in sample_ids:
            raise ValueError(f"Unexpected contour probe sample: {probe.sample_id}")
        probes[probe.sample_id].append(probe)

    for version in versions:
        path = runs / "probes" / f"{version}.json"
        report = read_json(path)
        if ((ROOT / report["annotations"]).resolve() != (ROOT / ANNOTATIONS).resolve()
                or report["renderer"] != render.renderer_version()
                or report["radius"] != {"reference": "canvas_long_side", "fraction": 0.003, "min_px": 2}
                or report["sample_spacing_max_px"] != SAMPLE_SPACING_PX
                or report["fill_edge_delta_e_oklab"] != boundary.FILL_EDGE_DE
                or set(report["runs"]) != STYLES.keys()):
            raise ValueError(f"Unexpected contour probe settings: {path}")
        for style in STYLES:
            snapshot = snapshots[version, style]
            recorded = report["runs"][style]
            if (ROOT / recorded["directory"]).resolve() != snapshot.resolve():
                raise ValueError(f"{path}: probe run does not match {snapshot}")
            actual = [
                row
                for sid, curves in probes.items()
                for row in score_svg((snapshot / f"{sid}.svg").read_text(encoding="utf-8"), curves)
            ]
            if recorded["results"] != actual or any(row["status"] != "ok" for row in actual):
                raise ValueError(f"{path}: contour results fail recomputation for {style}")
        files[DIAGNOSTICS / "probes" / path.name] = path
        if version == "base":
            continue
        for style in STYLES:
            record_review_files(runs, files, version, style, page_names)
        record_review_files(runs, files, version, "crops", crop_names)
    return files


def record_review_files(runs: Path, files: dict[Path, Path], version: str, group: str, expected: set[str]) -> None:
    folder = runs / "review" / version / group
    found = {image.name for image in folder.glob("*.jpg")}
    if found != expected:
        raise ValueError(f"{folder}: missing {sorted(expected-found)}; extra {sorted(found-expected)}")
    for name in sorted(expected):
        source = folder / name
        with Image.open(source) as image:
            if image.format != "JPEG":
                raise ValueError(f"Expected JPEG: {source}")
            image.verify()
        files[DIAGNOSTICS / "review" / version / group / name] = source


def summarize(rows: list[dict]) -> list[dict]:
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in VERSION_FIELDS)
        groups.setdefault(key, []).append(row)
    summary = []
    for key, members in groups.items():
        for cohort in COHORTS:
            included = members if cohort == "all" else [row for row in members if row[cohort]]
            metrics = {name: round(fmean(row[name] for row in included), 8) if included else ""
                       for name in METRICS}
            summary.append(dict(zip(VERSION_FIELDS, key), cohort=cohort, n=len(included), **metrics))
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


RESULTS_NOTE = """# 数值结果

[逐图指标](per-image.csv)每行是一版、一种风格、一张图。保留输入与 SVG 的 SHA-256，可与相应的原始 `report.json` 复核。[分组均值](summary.csv)对每组内的图片等权平均，并记录 `n`。各组可以重叠。

- `all` 是清单中全部样张。
- `main_color` 是彩色非平面主集，排除 `kind=illustration` 和四张灰度素材（`sci_camera`、`sci_eagle`、`sci_gravel`、`sci_grass`）。
- `holdout` 取 `split=holdout`。
- `added` 取本实验加入的 Wikimedia Commons 样张（`commons_` 开头）。

`_pct` 字段采用百分比数值，例如 `12.3` 表示 12.3%，版本之间的差值单位为百分点。色差采用 OKLab，`full_bad_pct` 统计完整 SVG 独立渲染中 ΔE 大于 0.10 的像素。最大误差块先对超标像素做圆盘开运算，再取最大 8 连通块，以全图面积为分母。形状边界使用去线渲染和像素线稿参照。无支持色块边界按原图边缘和邻近像素线稿评估，`unsupported_boundary_per_diag` 以画布对角线长度为单位。
"""


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs = []

    def handle_starttag(self, tag, attrs):
        self.refs.extend(value for key, value in attrs if key in {"href", "src"})


def write_diagnostics(archive: ZipFile, files: dict[Path, Path]) -> dict[str, str]:
    checksums = {}
    records = StringIO()
    writer = csv.writer(records, lineterminator="\n")
    writer.writerow(["member", "source", "sha256"])
    versions = defaultdict(list)
    for member, source in files.items():
        data = source.read_bytes()
        archive.writestr(member.as_posix(), data)
        sha256 = digest(data)
        checksums[member.as_posix()] = sha256
        source = source.resolve()
        display_path = source.relative_to(ROOT) if source.is_relative_to(ROOT) else source
        writer.writerow([member, display_path, sha256])
        if member.suffix == ".jpg":
            versions[member.parts[2]].append((member, source))

    parts = ['<!doctype html><html lang="zh"><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width, initial-scale=1">',
             '<title>逐轮审图与轮廓探针</title><style>'
             'body{font:16px system-ui,sans-serif;margin:16px;background:#f6f6f6}'
             'section{padding:12px;background:white;margin:16px 0}'
             '.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(148px,1fr));gap:8px}'
             '.tiles a{display:grid;grid-template-rows:118px auto;gap:4px}'
             'img{width:100%;height:100%;object-fit:contain}</style>',
             '<h1>逐轮审图与轮廓探针</h1>',
             '<p>点击缩略图打开正式审图原件。'
             f'<a href="../{ANNOTATIONS}">参考曲线坐标</a> · <a href="checksums.csv">文件来源与 SHA-256</a></p>',
             '<p><a href="../gallery/index.html">最终离线图集</a> · <a href="probes/base.json">起点轮廓探针</a></p>']
    parts.append("<nav>" + " · ".join(f'<a href="#{escape(version)}">{escape(version.upper())}</a>'
                                     for version in versions) + "</nav>")
    for version, members in versions.items():
        parts.append(f'<section id="{escape(version)}"><h2>{escape(version.upper())}</h2>'
                     f'<p><a href="probes/{escape(version)}.json">本轮双风格轮廓探针</a></p>')
        for group, label in (*STYLES.items(), ("crops", "局部对照")):
            parts.append(f'<h3>{label}</h3><div class="tiles">')
            for member, source in members:
                if member.parent.name != group:
                    continue
                relative = member.relative_to(DIAGNOSTICS)
                thumb = Path("thumbs") / relative
                with Image.open(source) as image:
                    image.thumbnail((320, 210), Image.Resampling.LANCZOS)
                    buffer = BytesIO()
                    image.save(buffer, format="JPEG", quality=82, optimize=True)
                    archive.writestr((DIAGNOSTICS / thumb).as_posix(), buffer.getvalue())
                title = escape(member.stem)
                parts.append(f'<a href="{quote(relative.as_posix())}"><img loading="lazy" '
                             f'src="{quote(thumb.as_posix())}" alt="{title}">{title}</a>')
            parts.append("</div>")
        parts.append("</section>")
    archive.writestr((DIAGNOSTICS / "index.html").as_posix(), "\n".join(parts) + "\n</html>\n")
    archive.writestr((DIAGNOSTICS / "checksums.csv").as_posix(), records.getvalue())
    return checksums


def validate_archive(path: Path, rows: list[dict], samples: list[dict], selected: str,
                     diagnostics: dict[str, str]) -> None:
    expected = {f"svg/{r['version']}/{r['style']}/{r['id']}.svg": r["svg_sha256"] for r in rows}
    with ZipFile(path) as archive, TemporaryDirectory(prefix="intrinsic-archive-check-") as temp:
        names = archive.namelist()
        if archive.testzip() is not None or len(set(names)) != len(names):
            raise ValueError("ZIP is corrupt or has duplicate names")
        if {name for name in names if name.startswith("svg/") and name.endswith(".svg")} != expected.keys():
            raise ValueError("Unexpected SVG file set in the ZIP")
        archive.extractall(temp)
        directory = Path(temp)
        for name, checksum in expected.items():
            if digest((directory / name).read_bytes()) != checksum:
                raise ValueError(f"Extracted SVG SHA-256 differs: {name}")
        for name, checksum in diagnostics.items():
            if digest((directory / name).read_bytes()) != checksum:
                raise ValueError(f"Extracted official diagnostic SHA-256 differs: {name}")
        with (directory / DIAGNOSTICS / "checksums.csv").open(encoding="utf-8", newline="") as file:
            records = {row["member"]: row["sha256"] for row in csv.DictReader(file)}
        if records != diagnostics:
            raise ValueError("Extracted diagnostic checksums do not match the official files")
        for sample in samples:
            name = sample["file"]
            if digest((directory / name).read_bytes()) != digest(sample["abs_path"].read_bytes()):
                raise ValueError(f"Extracted input image hash differs: {name}")
        with (directory / RESULTS / "per-image.csv").open(encoding="utf-8", newline="") as file:
            metrics = list(csv.DictReader(file))
        if len(metrics) != len(rows) or {
            f"svg/{row['version']}/{row['style']}/{row['id']}.svg": row["svg_sha256"] for row in metrics
        } != expected:
            raise ValueError("Extracted metrics CSV does not match the SVGs")
        gallery = directory / "gallery"
        pages = -(-len(samples) // 8)
        for style in STYLES:
            folder = gallery / style
            if len(list(folder.glob("page-*.html"))) != pages or len(list(folder.glob("page-*.jpg"))) != pages:
                raise ValueError(f"Wrong gallery page count: {style}")
        preview_count = sum(len(list((gallery / style / "previews").glob("*"))) for style in STYLES)
        if preview_count != len(samples) * len(STYLES) * 3:
            raise ValueError("Wrong number of gallery previews")
        for html in [*gallery.rglob("*.html"), directory / DIAGNOSTICS / "index.html"]:
            parser = Links()
            parser.feed(html.read_text(encoding="utf-8"))
            for ref in parser.refs:
                url = urlsplit(ref)
                dest = (html.parent / unquote(url.path)).resolve() if url.path else html.resolve()
                if url.scheme or url.netloc or directory not in dest.parents or not dest.is_file():
                    raise ValueError(f"Broken offline link: {html.relative_to(directory)} -> {ref}")
        records = {(row["version"], row["style"]) for row in rows}
        for version, style in records | {(selected, style) for style in STYLES}:
            report = read_json(directory / "reports" / version / style / "report.json")
            if set(report["samples"]) != {sample["id"] for sample in samples}:
                raise ValueError(f"Wrong extracted report sample IDs: {version}/{style}")


def bundle(path: Path, gallery: Path, selected: str, manifest: Path, metrics_dir: Path,
           samples: list[dict], rows: list[dict], snapshots: dict, diagnostics: dict[Path, Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    counts = {cohort: sum(cohort_flags(sample)[cohort] for sample in samples) for cohort in COHORTS}
    credits = Path(__file__).with_name("credits.md")
    credits_link = "[新增素材署名](docs/research/intrinsic/credits.md)" if credits.is_file() else "[素材署名](samples/PROVENANCE.md)"
    readme = f"""# Photo2Vector 彩色固有色研究附件

解压后打开[离线图集](gallery/index.html)。图集并排展示全尺寸原图入口、起点和最终入选版本 `{selected}`，可由预览直接打开原始 SVG。完整研究记录位于 `docs/research/intrinsic/`。

- 原始 SVG 共 {len(rows)} 个，见 `svg/<版本>/<画风>/`，同轮评分 JSON 位于 `reports/`。
- [逐轮正式整页、局部图和轮廓探针]({DIAGNOSTICS}/index.html)来自本次逐轮观察的正式产物。[来源与 SHA-256]({DIAGNOSTICS}/checksums.csv)记录每个文件。
- [逐图指标]({RESULTS}/per-image.csv)和[分组汇总]({RESULTS}/summary.csv)采用[字段说明]({RESULTS}/README.md)中的单位。
- 全量 {counts["all"]} 张，彩色主集 {counts["main_color"]} 张，留出 {counts["holdout"]} 张，本实验新增 {counts["added"]} 张。
- [清单](samples/manifest.json)、{credits_link}和[来源许可](samples/PROVENANCE.md)随原图归档。转换结果按 SVG 文件名的样张 ID 对应清单中的源图及适用许可。
"""
    sources = {sample["id"]: (sample["file"], sample["abs_path"].suffix) for sample in samples}
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("README.md", readme)
        checksums = write_diagnostics(archive, diagnostics)
        archive.write(manifest, "samples/manifest.json")
        for sample in samples:
            archive.write(sample["abs_path"], sample["file"])
        for source in (ROOT / "LICENSE", ROOT / "samples/PROVENANCE.md"):
            archive.write(source, source.relative_to(ROOT))
        for (version, style), folder in snapshots.items():
            archive.write(folder / "report.json", f"reports/{version}/{style}/report.json")
            for sample in samples:
                name = f'{sample["id"]}.svg'
                archive.write(folder / name, f"svg/{version}/{style}/{name}")
        for file in sorted(gallery.rglob("*")):
            relative = file.relative_to(gallery)
            if not file.is_file() or {"originals", "sources"}.intersection(relative.parts):
                continue
            name = Path("gallery") / relative
            if file.suffix == ".html" and len(relative.parts) == 2:
                html = file.read_text(encoding="utf-8")
                style = relative.parts[0]
                for sid, (file_path, suffix) in sources.items():
                    html = html.replace(f'../originals/{sid}{suffix}"', f'../../{quote(file_path)}"')
                    html = html.replace(f'sources/{sid}-1.svg"', f'../../svg/base/{style}/{sid}.svg"')
                    html = html.replace(f'sources/{sid}-2.svg"', f'../../svg/{selected}/{style}/{sid}.svg"')
                archive.writestr(name.as_posix(), html)
            else:
                archive.write(file, name)
        for file in sorted(metrics_dir.glob("*")):
            if file.is_file():
                archive.write(file, RESULTS / file.name)
        for file in sorted((ROOT / STUDY).rglob("*")):
            if file.is_file() and "__pycache__" not in file.parts and ROOT / RESULTS not in file.parents:
                archive.write(file, file.relative_to(ROOT))
    validate_archive(tmp, rows, samples, selected, checksums)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "outputs/intrinsic")
    parser.add_argument("--manifest", type=Path, default=ROOT / "samples/manifest.json")
    parser.add_argument("--versions", nargs="+", default=VERSIONS)
    parser.add_argument("--selected", required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--zip", type=Path)
    args = parser.parse_args()
    if "base" not in args.versions or args.selected not in args.versions:
        parser.error("--versions must include base and --selected")
    if len(set(args.versions)) != len(args.versions):
        parser.error("Snapshot versions must be unique")
    samples = samples_from(args.manifest)
    rows, snapshots = audit_runs(args.runs, args.versions, samples, digest(args.manifest.read_bytes()))
    args.results.mkdir(parents=True, exist_ok=True)
    write_csv(args.results / "per-image.csv", rows)
    write_csv(args.results / "summary.csv", summarize(rows))
    (args.results / "README.md").write_text(RESULTS_NOTE, encoding="utf-8")
    if args.zip:
        diagnostics = official_diagnostics(args.runs, args.versions, samples, snapshots)
        with TemporaryDirectory(prefix="intrinsic-offline-") as temp:
            gallery = Path(temp)
            cache = args.cache or args.runs / "review" / ".cache"
            make_review(args.runs, "base", args.selected, samples, gallery, cache, gallery=True)
            bundle(args.zip, gallery, args.selected, args.manifest, args.results, samples, rows, snapshots, diagnostics)
        print(f"{args.zip} · {args.zip.stat().st_size:,} bytes · verified extraction")
        print(f"{len(diagnostics)} official diagnostic files from {args.runs / 'review'} and {args.runs / 'probes'}")
    print(f"{len(rows)} SVG and image results across {len(snapshots)} checked reports")


if __name__ == "__main__":
    main()
