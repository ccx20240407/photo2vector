"""外部矢量化工具基线：rustorizer、VTracer 在样张上扫一组复杂度设置，用同一套指标打分。

  python backend/run_baselines.py                                  # 默认 --set builtin，结果写 outputs/baselines/
  python backend/run_baselines.py --set all --write-docs           # 15 张全跑并写文档
  python backend/run_baselines.py --write-docs                     # 另写 docs/metrics/external-baselines-<日期>.{json,md}
  python backend/run_baselines.py --rustorizer-bin /path/to/vector-cli

rustorizer 二进制：--rustorizer-bin > 环境变量 RUSTORIZER_BIN > PATH 里的 vector-cli / rustorizer。
VTracer：pip install vtracer；未安装时跳过。输入图先缩到我们管线的画布（长边 ≤ 1024）。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))

import metrics  # noqa: E402
from bench_common import display_title, load_font  # noqa: E402
from metrics import render  # noqa: E402
from presets import ROOT, select_samples  # noqa: E402
from run_metrics import canvas_for, stage1_ink  # noqa: E402

OUT_DIR = ROOT / "outputs" / "baselines"
DOCS_DIR = ROOT / "docs" / "metrics"
BASELINE = DOCS_DIR / "baseline-2026-12-03-all.json"
DATE = "2026-12-03"

# rustorizer：photo 预设，用 --min-area 从默认一路加大；None = 不传
RUST_SWEEP = [
    ("默認", None),
    ("min-area 100", 100),
    ("min-area 400", 400),
    ("min-area 1500", 1500),
    ("min-area 3000", 3000),
    ("min-area 8000", 8000),
    ("min-area 20000", 20000),
]
# VTracer：photo 预设，加大 filter_speckle
VT_SWEEP = [
    ("默認", {}),
    ("speckle 30", {"filter_speckle": 30}),
    ("speckle 60", {"filter_speckle": 60}),
    ("speckle 100", {"filter_speckle": 100}),
    ("speckle 200", {"filter_speckle": 200}),
    ("speckle 400", {"filter_speckle": 400}),
]


def find_rustorizer(arg: str | None) -> Path | None:
    for cand in (arg, os.environ.get("RUSTORIZER_BIN"), shutil.which("vector-cli"), shutil.which("rustorizer")):
        if cand and Path(cand).exists():
            return Path(cand)
    return None


def rustorizer_version(binary: Path, src: str | None) -> str:
    """二进制通常在 <repo>/target/release/ 下，取仓库 commit 作版本。"""
    for cand in (src, os.environ.get("RUSTORIZER_SRC"), str(binary.resolve().parents[2])):
        if cand and (Path(cand) / ".git").exists():
            try:
                out = subprocess.run(["git", "-C", cand, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
                return "git " + out.stdout.strip()
            except (OSError, subprocess.CalledProcessError):
                pass
    return "版本未知"


def make_inputs(out_dir: Path, samples: list[dict]) -> dict[str, dict]:
    """原图缩到画布尺寸，写 inputs/<id>.png。"""
    from pipeline import load_rgb

    inputs = {}
    (out_dir / "inputs").mkdir(parents=True, exist_ok=True)
    for sample in samples:
        rgb = load_rgb(sample["abs_path"])
        size = canvas_for(rgb)
        path = out_dir / "inputs" / f"{sample['id']}.png"
        Image.fromarray(rgb).resize(size, Image.BOX).save(path)
        inputs[sample["id"]] = {"rgb": rgb, "size": size, "path": path, "id": sample["id"], "short": sample["short"]}
    return inputs


def run_rustorizer(binary: Path, src: Path, dst: Path, min_area: int | None) -> float:
    cmd = [str(binary), str(src), str(dst), "--preset", "photo"]
    if min_area is not None:
        cmd += ["--min-area", str(min_area)]
    started = time.perf_counter()
    subprocess.run(cmd, check=True, capture_output=True, timeout=600)
    return time.perf_counter() - started


def run_vtracer(src: Path, dst: Path, overrides: dict) -> float:
    import vtracer

    cfg = vtracer.Config.photo()
    for key, value in overrides.items():
        setattr(cfg, key, value)
    started = time.perf_counter()
    cfg.convert_file(str(src), str(dst))
    return time.perf_counter() - started


def score_svg(svg_path: Path, rgb: np.ndarray, size, ink) -> dict:
    text = svg_path.read_text(encoding="utf-8")
    started = time.perf_counter()
    record, _ = metrics.score(rgb, text, canvas=size, ink=ink)
    record["score_s"] = round(time.perf_counter() - started, 2)
    record["has_gradient"] = bool(re.search(r"<(linear|radial)Gradient", text))
    return record


_BASE_CACHE: dict = {}


def _baseline_samples() -> dict:
    if "s" not in _BASE_CACHE:
        _BASE_CACHE["s"] = json.loads(BASELINE.read_text(encoding="utf-8"))["samples"]
    return _BASE_CACHE["s"]


def our_row(name: str) -> dict | None:
    if not BASELINE.exists():
        return None
    rec = _baseline_samples().get(name)
    if rec is None:
        return None
    return {"tool": "我們（基線）", "setting": "階段三", "record": rec}


def sweep(tools: dict, inputs: dict, out_dir: Path, only: list[str] | None) -> dict:
    results: dict[str, list[dict]] = {}
    for name, item in inputs.items():
        if only and name not in only:
            continue
        print(f"[{name}] 階段一墨線…", flush=True)
        ink = stage1_ink(item["rgb"], "stage3:" + item["id"])
        rows = []
        svg_dir = out_dir / "svg" / name
        svg_dir.mkdir(parents=True, exist_ok=True)
        for tool, plan in tools.items():
            for label, arg in plan["sweep"]:
                safe = re.sub(r"[^0-9A-Za-z]+", "_", label).strip("_") or "default"
                dst = svg_dir / f"{tool}_{safe}.svg"
                try:
                    secs = plan["run"](item["path"], dst, arg)
                    rec = score_svg(dst, item["rgb"], item["size"], ink)
                except Exception as exc:  # 单个设置失败不拖垮整轮
                    print(f"  {tool} {label} 失敗：{exc}", flush=True)
                    continue
                rec["run_s"] = round(secs, 2)
                rows.append({"tool": tool, "setting": label, "svg": str(dst.relative_to(ROOT)), "record": rec})
                c = rec["complexity"]
                print(
                    f"  {tool:10s} {label:15s} 色塊 {c['shape_count']:6d}  >0.10 {rec['color']['full']['bad_frac']:.3f}  "
                    f"打分 {rec['score_s']}s",
                    flush=True,
                )
        results[name] = rows
    return results


# ---------- 联系表 ----------


def _fit(img: np.ndarray, height: int) -> Image.Image:
    im = Image.fromarray(img)
    w = max(1, round(im.width * height / im.height))
    return im.resize((w, height), Image.LANCZOS)


def _svg_img(path: Path, size) -> np.ndarray:
    return render.render(path.read_text(encoding="utf-8"), size)


def contact_sheet(name: str, item: dict, rows: list[dict], out_dir: Path, ours_svg: Path | None, matched: bool) -> Path | None:
    size = item["size"]

    def pick(tool: str, how: str):
        cand = [r for r in rows if r["tool"] == tool]
        if not cand:
            return None
        if how == "default":
            return cand[0]
        if how == "lowest":
            return min(cand, key=lambda r: r["record"]["complexity"]["shape_count"])
        target = _ours_count(name)
        return min(cand, key=lambda r: abs(math.log(max(1, r["record"]["complexity"]["shape_count"]) / target)))

    panels = [("原圖", item["rgb"] if item["rgb"].shape[:2][::-1] == size else np.asarray(Image.open(item["path"]).convert("RGB")))]
    if ours_svg is not None and ours_svg.exists():
        panels.append(("我們（階段三）", _svg_img(ours_svg, size)))
    plan = [("rustorizer", "matched"), ("vtracer", "matched")] if matched else [
        ("rustorizer", "default"), ("rustorizer", "lowest"), ("vtracer", "default"), ("vtracer", "lowest")]
    for tool, how in plan:
        row = pick(tool, how)
        if row is None:
            continue
        label = {"default": "默認", "lowest": "最低複雜度", "matched": "同複雜度"}[how]
        n = row["record"]["complexity"]["shape_count"]
        panels.append((f"{tool} {label} ({n})", _svg_img(ROOT / row["svg"], size)))
    if len(panels) < 3:
        return None

    height = 520
    font = load_font(18)
    ims = [(t, _fit(a, height)) for t, a in panels]
    cols = 3 if not matched else len(ims)
    pad, head = 8, 28
    rows_n = math.ceil(len(ims) / cols)
    cell_w = max(im.width for _, im in ims)
    sheet = Image.new("RGB", (cols * (cell_w + pad) + pad, rows_n * (height + head + pad) + pad), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    for i, (title, im) in enumerate(ims):
        x = pad + (i % cols) * (cell_w + pad)
        y = pad + (i // cols) * (height + head + pad)
        draw.text((x, y + 4), display_title(title), fill=(20, 20, 20), font=font)
        sheet.paste(im, (x, y + head))
    path = out_dir / f"sheet_{'matched_' if matched else ''}{name}.png"
    sheet.save(path, optimize=True)
    return path


def _ours_count(name: str) -> int:
    row = our_row(name)
    return row["record"]["complexity"]["shape_count"] if row else 40


# ---------- 汇总与文档 ----------

COLS = [
    ("色塊", lambda r: f"{r['complexity']['shape_count']}"),
    ("錨點", lambda r: f"{r['complexity']['shape_anchors']}"),
    ("SVG KB", lambda r: f"{r['complexity']['svg_bytes'] / 1024:.0f}"),
    ("ΔE均值", lambda r: f"{r['color']['full']['mean']:.3f}"),
    (">0.10", lambda r: f"{r['color']['full']['bad_frac'] * 100:.1f}%"),
    ("最大壞塊", lambda r: f"{r['color']['full']['largest_blob'] * 100:.1f}%"),
    ("召回(色塊)", lambda r: f"{r['boundary']['shapes']['recall']:.2f}"),
    ("精確(色塊)", lambda r: f"{r['boundary']['shapes']['precision']:.2f}"),
]


def matched_summary(results: dict) -> dict:
    """每张图每个工具里色块数最接近我们的一行，以及达到 <10% / <5% 所需的最少色块数。"""
    out = {}
    for name, rows in results.items():
        ours = our_row(name)
        target = ours["record"]["complexity"]["shape_count"] if ours else 40
        entry = {"ours_shape_count": target, "tools": {}}
        for tool in sorted({r["tool"] for r in rows if r["tool"] != "我們（基線）"}):
            cand = [r for r in rows if r["tool"] == tool]
            best = min(cand, key=lambda r: abs(math.log(max(1, r["record"]["complexity"]["shape_count"]) / target)))
            need = {}
            for thr in (0.10, 0.05):
                ok = [r["record"]["complexity"]["shape_count"] for r in cand if r["record"]["color"]["full"]["bad_frac"] < thr]
                need[f"{int(thr * 100)}%"] = min(ok) if ok else None
            entry["tools"][tool] = {"matched_setting": best["setting"], "matched": best["record"], "need_shapes": need}
        out[name] = entry
    return out


def settings_text(tool: str, label: str) -> str:
    if tool == "rustorizer":
        return "`--preset photo`" + ("" if label == "默認" else f" `--min-area {label.split()[-1]}`")
    return "`Config.photo()`" + ("" if label == "默認" else f" `filter_speckle={label.split()[-1]}`")


def _label(meta: dict, name: str) -> str:
    info = meta[name]
    return info["short"] + ("（留出）" if info["split"] == "holdout" else "")


def _groups(meta: dict, names) -> list[tuple[str, list[str]]]:
    """内置四张与新增样张分开列。"""
    builtin = [n for n in names if meta[n]["builtin"]]
    new = [n for n in names if not meta[n]["builtin"]]
    return [(t, g) for t, g in (("內置四張", builtin), ("新增樣張", new)) if g]


def _rng(vals, fmt) -> str:
    lo, hi = min(vals), max(vals)
    return fmt(lo) if fmt(lo) == fmt(hi) else f"{fmt(lo)}–{fmt(hi)}"


def anchors_section(results: dict, summary: dict, meta: dict) -> list[str]:
    """色块数对齐 vs 锚点数对齐：表和两条结论都由数据算出。"""
    lines = [
        "## 讀「同複雜度比較」時要注意錨點數",
        "",
        "上表按**色塊數**對齊，但色塊數相同不等於複雜度相同。描摹工具的每個色塊輪廓都很碎，錨點數遠高於我們：",
        "",
        "| 樣張 | 工具（設置） | 色塊 | 錨點 | 每塊錨點 | SVG KB |",
        "|---|---|---|---|---|---|",
    ]
    per_tool_ratio = {}
    for _title, names in _groups(meta, results):
        for name in names:
            ours = our_row(name)["record"]["complexity"]
            lines.append(f"| {_label(meta, name)} | 我們 | {ours['shape_count']} | {ours['shape_anchors']} | "
                         f"{round(ours['shape_anchors'] / max(1, ours['shape_count']))} | {ours['svg_bytes'] / 1024:.0f} |")
            entry = summary[name]
            for tool, t in entry["tools"].items():
                c = t["matched"]["complexity"]
                per_tool_ratio.setdefault(tool, []).append(c["shape_anchors"] / max(1, ours["shape_anchors"]))
                lines.append(f"| | {tool}（{t['matched_setting']}） | {c['shape_count']} | {c['shape_anchors']} | "
                             f"{round(c['shape_anchors'] / max(1, c['shape_count']))} | {c['svg_bytes'] / 1024:.0f} |")
    lines += ["", "所以結論要分兩半說："]
    # 第一条：色块数对齐
    vt = [(n, summary[n]["tools"].get("vtracer")) for n in results]
    vt = [(n, t) for n, t in vt if t]
    if vt:
        better_de = sum(t["matched"]["color"]["full"]["mean"] < our_row(n)["record"]["color"]["full"]["mean"] for n, t in vt)
        better_rc = sum(t["matched"]["boundary"]["shapes"]["recall"] > our_row(n)["record"]["boundary"]["shapes"]["recall"] for n, t in vt)
        lines += ["", f"- 按色塊數對齊，VTracer 在 {better_de}/{len(vt)} 張上色差比我們現在的階段三低、在 {better_rc}/{len(vt)} 張上邊界召回比我們高。"
                  "也就是說，我們目前的分塊在同樣多的色塊裡留住的內容比普通描摹器少，這是要改的。"]
        # 第二条：锚点数对齐，取 VTracer 最粗两档
        coarse = [label for label, _ in VT_SWEEP[-2:]][::-1]  # 最粗、次粗
        parts = []
        for label in coarse:
            rows = []
            for n in results:
                r = next((x for x in results[n] if x["tool"] == "vtracer" and x["setting"] == label), None)
                if r:
                    rows.append((n, r["record"]))
            if not rows:
                continue
            anchors = [r["complexity"]["shape_anchors"] for _, r in rows]
            shapes = [r["complexity"]["shape_count"] for _, r in rows]
            bad = [r["color"]["full"]["bad_frac"] for _, r in rows]
            ours_bad = [our_row(n)["record"]["color"]["full"]["bad_frac"] for n, _ in rows]
            ours_anch = [our_row(n)["record"]["complexity"]["shape_anchors"] for n, _ in rows]
            ratio = [a / max(1, o) for a, o in zip(anchors, ours_anch)]
            worse = "比我們差得多" if min(bad) > max(ours_bad) else "整體比我們差" if sum(bad) > sum(ours_bad) else "與我們相當或更好"
            parts.append(
                f"VTracer 掃到{'最粗' if label == coarse[0] else '次粗'}的一檔（{label}）時剩 {_rng(shapes, lambda v: f'{v:,}')} 個色塊、"
                f"{_rng(anchors, lambda v: f'{v:,}')} 個錨點（我們的 {_rng(ratio, lambda v: f'{v:.1f}')} 倍），"
                f"色差超 0.10 的像素佔 {_rng(bad, lambda v: f'{v * 100:.0f}%')}，我們是 {_rng(ours_bad, lambda v: f'{v * 100:.0f}%')}，{worse}")
        lines += ["- 按錨點數對齊，結論相反。" + "；".join(parts) + "。我們的輪廓概括程度遠高於描摹器，這是要保住的。"]
    lines += ["", "步驟 2 的目標因此是：**在色塊數相近、錨點數不超過現在兩倍的前提下，達到 VTracer 在同色塊數下的保真度。**", ""]
    return lines


def build_md(results: dict, summary: dict, versions: dict, meta: dict) -> str:
    names = list(results)
    n_hold = sum(meta[n]["split"] == "holdout" for n in names)
    lines = [
        f"# 外部基線：rustorizer 與 VTracer（{DATE}）",
        "",
        f"在同樣 {len(names)} 張樣張、同一套指標下，普通位圖描摹器能達到多少保真度。指標含義見 `README.md`；我們自己的一行取自 `baseline-2026-12-03-all.json`（凍結基線，幾何錯誤修正之前的結果）。",
        "",
        "樣張分兩組：內置四張（最早的四張）與新增樣張（`samples/` 下，見 `samples/manifest.json`）。"
        + (f"其中 {n_hold} 張是留出集（標「留出」），只用於驗收，不參與調參。" if n_hold else ""),
        "",
        "## 方法與版本",
        "",
        f"- rustorizer：{versions.get('rustorizer', '未安裝')}（`vector-cli`，經典算法，無神經網絡）。",
        f"- VTracer：{versions.get('vtracer', '未安裝')}（Python 綁定）。",
        "- 輸入：樣張縮到與我們管線相同的畫布（長邊 ≤ 1024，面積插值）後再餵給工具；打分時渲染到同一畫布。",
        "- 掃描：兩個工具都用 photo 預設，rustorizer 加大 `--min-area`，VTracer 加大 `filter_speckle`，從默認一路掃到色塊最少。",
        "- 色塊數：有填充的幾何元素數，與我們的算法一視同仁。兩個工具的外部 SVG 都是平塗，沒有漸變（表中標註的除外）。",
        "- 「>0.10」「ΔE均值」「最大壞塊」取完整渲染；外部工具沒有筆畫，所以與只看色塊相同。我們的一行含筆畫。",
        "- 邊界召回、精確取只看色塊的版本。**邊界參考是我們自己的階段一線稿，不是標準答案**；對外部工具的差異只看大趨勢，不要抠小數。",
        "- rustorizer 的 SVG 用放大 10 倍的 viewBox，渲染時縮到畫布；VTracer 採用堆疊（stacked）結構，每層覆蓋下層，色塊數按元素數計。",
        "",
    ]
    for title, group in _groups(meta, names):
        lines += [f"# {title}", ""]
        for name in group:
            rows = results[name]
            ours = our_row(name)
            all_rows = ([ours] if ours else []) + rows
            lines += [f"## {_label(meta, name)}（`{name}`）", "", "| 工具 | 設置 | " + " | ".join(c for c, _ in COLS) + " | 打分耗時 |", "|---|---|" + "---|" * (len(COLS) + 1)]
            for r in all_rows:
                rec = r["record"]
                grad = "（含漸變）" if rec.get("has_gradient") else ""
                tm = f"{rec['score_s']}s" if "score_s" in rec else "–"
                lines.append(f"| {r['tool']} | {r['setting']}{grad} | " + " | ".join(f(rec) for _, f in COLS) + f" | {tm} |")
            lines.append("")
    lines += ["# 彙總", "", "## 同複雜度比較", "", "每個工具取色塊數最接近我們的一行（我們的色塊數見括號）。差值 = 工具 − 我們；>0.10、ΔE 越低越好，召回精確越高越好。", ""]
    lines += ["| 樣張 | 工具（設置） | 色塊 | ΔE均值 | >0.10 | 最大壞塊 | 召回(色塊) | 精確(色塊) |", "|---|---|---|---|---|---|---|---|"]
    for _title, group in _groups(meta, names):
        for name in group:
            entry = summary[name]
            ours = our_row(name)["record"]
            lines.append(
                f"| {_label(meta, name)} | 我們 | {entry['ours_shape_count']} | {ours['color']['full']['mean']:.3f} | {ours['color']['full']['bad_frac'] * 100:.1f}% | "
                f"{ours['color']['full']['largest_blob'] * 100:.1f}% | {ours['boundary']['shapes']['recall']:.2f} | {ours['boundary']['shapes']['precision']:.2f} |"
            )
            for tool, t in entry["tools"].items():
                m = t["matched"]
                lines.append(
                    f"| | {tool}（{t['matched_setting']}） | {m['complexity']['shape_count']} | "
                    f"{m['color']['full']['mean']:.3f}（{m['color']['full']['mean'] - ours['color']['full']['mean']:+.3f}） | "
                    f"{m['color']['full']['bad_frac'] * 100:.1f}%（{(m['color']['full']['bad_frac'] - ours['color']['full']['bad_frac']) * 100:+.1f}） | "
                    f"{m['color']['full']['largest_blob'] * 100:.1f}%（{(m['color']['full']['largest_blob'] - ours['color']['full']['largest_blob']) * 100:+.1f}） | "
                    f"{m['boundary']['shapes']['recall']:.2f}（{m['boundary']['shapes']['recall'] - ours['boundary']['shapes']['recall']:+.2f}） | "
                    f"{m['boundary']['shapes']['precision']:.2f}（{m['boundary']['shapes']['precision'] - ours['boundary']['shapes']['precision']:+.2f}） |"
                )
    lines.append("")
    lines += anchors_section(results, summary, meta)
    lines += ["## 達到 >0.10 佔比低於 10% / 5% 所需的最少色塊數", "", "只在掃描到的設置裡找；「未達」表示掃描範圍內沒有一行低於門檻。", ""]
    lines += ["| 樣張 | 工具 | < 10% | < 5% |", "|---|---|---|---|"]
    for _title, group in _groups(meta, names):
        for name in group:
            for tool, t in summary[name]["tools"].items():
                n = t["need_shapes"]
                lines.append(f"| {_label(meta, name)} | {tool} | {n['10%'] if n['10%'] is not None else '未達'} | {n['5%'] if n['5%'] is not None else '未達'} |")
    lines += ["", "## 各行設置（復現用）", "", "| 工具 | 設置 | 命令 / 參數 |", "|---|---|---|"]
    for tool, plan in (("rustorizer", RUST_SWEEP), ("vtracer", VT_SWEEP)):
        for label, _ in plan:
            lines.append(f"| {tool} | {label} | {settings_text(tool, label)} |")
    lines += [
        "",
        "復現：`.venv/bin/python backend/run_baselines.py --set all --write-docs`（rustorizer 路徑用 `--rustorizer-bin` 或環境變量 `RUSTORIZER_BIN`）。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="外部矢量化工具基线")
    ap.add_argument("--rustorizer-bin", help="rustorizer 的 CLI 二进制（vector-cli）；缺省读 RUSTORIZER_BIN，再查 PATH")
    ap.add_argument("--rustorizer-src", help="rustorizer 源码目录，只用来取 git commit")
    ap.add_argument("--tools", nargs="+", default=["rustorizer", "vtracer"], choices=["rustorizer", "vtracer"])
    ap.add_argument("--set", dest="sample_set", choices=["builtin", "tune", "holdout", "all"], default="builtin",
                    help="按 samples/manifest.json 选样张（默认 builtin）")
    ap.add_argument("--samples", nargs="+", help="只跑这些样张（清单 id）")
    ap.add_argument("--out", default=str(OUT_DIR), help="输出目录（默认 outputs/baselines）")
    ap.add_argument("--ours-dir", default=str(ROOT / "outputs" / "metrics"), help="我们自己的 SVG（<id>.svg），联系表用")
    ap.add_argument("--write-docs", action="store_true", help="另写 docs/metrics/external-baselines-<日期>.{json,md}")
    args = ap.parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tools: dict = {}
    versions: dict = {}
    if "rustorizer" in args.tools:
        binary = find_rustorizer(args.rustorizer_bin)
        if binary is None:
            print("跳過 rustorizer：找不到二進制（用 --rustorizer-bin 或環境變量 RUSTORIZER_BIN 指定）", flush=True)
        else:
            versions["rustorizer"] = rustorizer_version(binary, args.rustorizer_src)
            tools["rustorizer"] = {"sweep": RUST_SWEEP, "run": lambda s, d, a, b=binary: run_rustorizer(b, s, d, a)}
    if "vtracer" in args.tools:
        try:
            import vtracer

            versions["vtracer"] = "vtracer " + getattr(vtracer, "__version__", "?")
            tools["vtracer"] = {"sweep": VT_SWEEP, "run": run_vtracer}
        except ImportError:
            print("跳過 VTracer：未安裝（pip install vtracer）", flush=True)
    if not tools:
        print("沒有可用的工具", flush=True)
        return 1

    chosen = select_samples(args.sample_set)
    meta = {x["id"]: {"short": x["short"], "split": x["split"], "builtin": bool(x["builtin"])} for x in chosen}
    inputs = make_inputs(out_dir, chosen)
    results = sweep(tools, inputs, out_dir, args.samples)
    summary = matched_summary(results)

    ours_dir = Path(args.ours_dir)
    for name, rows in results.items():
        for matched in (False, True):
            path = contact_sheet(name, inputs[name], rows, out_dir, ours_dir / f"{name}.svg", matched)
            if path:
                print("聯絡表", path, flush=True)

    payload = {"date": DATE, "versions": versions, "renderer": "resvg_py",
               "ours_baseline": str(BASELINE.relative_to(ROOT)), "set": args.sample_set, "meta": meta, "samples": results, "matched": summary}
    (out_dir / "external-baselines.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    md = build_md(results, summary, versions, meta)
    (out_dir / "external-baselines.md").write_text(md, encoding="utf-8")
    if args.write_docs:
        (DOCS_DIR / f"external-baselines-{DATE}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        (DOCS_DIR / f"external-baselines-{DATE}.md").write_text(md, encoding="utf-8")
        print("已寫入 docs/metrics/", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
