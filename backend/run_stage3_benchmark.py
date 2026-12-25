"""四张基准样张：阶段 1.5 → 阶段二 → 阶段三（faithful 与 illustration 两个预设），按真实指标设门槛。

门槛是固定阈值，不读 docs/metrics 的快照：快照会随合法改动更新，门槛只在画面真的坏掉时才该失败
（主体塌成大块、托底露出、边界丢光、复杂度爆炸、预览与 SVG 不一致、插画风格失控）。
阈值取自 2026-12 的快照（四张样张的最差值）并留出明显余量，每条在 GATES / ILLUSTRATION_GATES 里注明。
调试用：环境变量 P2V_BENCH_STAGE3='{"partition_mode":"legacy"}' 给两个预设叠加阶段三参数覆盖，
用来确认门槛确实会在坏输出上失败（正常运行不要设）。
"""

from __future__ import annotations

import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))

import metrics  # noqa: E402
from bench_common import display_title, load_font, timing_issue  # noqa: E402
from metrics import render  # noqa: E402
from pipeline import get_diagnosis, load_rgb, run_phase1  # noqa: E402
from presets import ROOT, SAMPLES  # noqa: E402
from stage2 import vectorize  # noqa: E402
from stage3 import illustrate  # noqa: E402

OUT_DIR = ROOT / "outputs" / "stage3_benchmark"
SVG_NS = "http://www.w3.org/2000/svg"
LAYERS = (
    "bg-shapes",
    "fg-base-silhouettes",
    "fg-detail-shapes",
    "strokes-secondary",
    "strokes-primary",
)
PRESET_NAMES = ("faithful", "illustration")

# (键, 门槛名, 方向, {预设: 阈值})。方向 "max" = 值必须 <= 阈值，"min" = 值必须 >= 阈值。
# 注释里"今天"指四张样张（骑士/蓝砖/海滩/潮玩）faithful / illustration 的最差值。
GATES: list[tuple[str, str, str, dict[str, float]]] = [
    # 托底露出：形状并集之外的画布比例（去掉 canvas-ground 后用 resvg 独立渲染）。防止色块之间漏出底色。
    # 今天 0 / 0（无抗锯齿渲染）；留 0.1% 容差。geo_scale=0 + stack 的缝约 0.25~0.4%。
    ("gap", "托底露出占比", "max", {"faithful": 0.001, "illustration": 0.001}),
    # 主体塌陷：ΔE>0.10 的最大连通坏块占画布比例。防止整个主体被抹成一块。
    # 今天 0.0026 / 0.055；阈值约为今天的 8 倍 / 2.2 倍（塌掉的骑士在 legacy 分区下远超此值）。
    ("color.full.largest_blob", "最大坏块", "max", {"faithful": 0.02, "illustration": 0.12}),
    # 总体色差：ΔE>0.10 的像素比例。防止整体颜色跑偏。今天 0.116 / 0.227；阈值留 +0.10 以上。
    ("color.full.bad_frac", "坏像素占比", "max", {"faithful": 0.25, "illustration": 0.40}),
    # 色块边界召回：原图墨线骨架被色块边界命中的比例。防止边界丢光（大块糊成一片）。
    # 今天 0.447 / 0.384；阈值取其约 0.7 倍。
    ("boundary.shapes.recall", "边界召回", "min", {"faithful": 0.30, "illustration": 0.25}),
    # 色块边界精确率：色块边界落在原图边缘上的比例。防止满屏假边界。今天 0.633 / 0.733；阈值留 0.18 左右余量。
    ("boundary.shapes.precision", "边界精确", "min", {"faithful": 0.45, "illustration": 0.55}),
    # 色块数上限（只设上界）。防止碎片爆炸。faithful 固定预算 58，上限 60；
    # illustration 的区域数随画面复杂度变化：基础色块代码内硬上限 100（今天 44–78），F-1 起再加至多 40 + 10 块细节
    # （今天 123–152），上限 160。综合线索（C-1）起，两样东西颜色再接近也不并，蓝砖、潮玩各多了十来块（151、149），原来的 140 随之放宽；
    # 要更少的块用「概括平涂」（poster）。
    ("complexity.shape_count", "色块数", "max", {"faithful": 60, "illustration": 160}),
    # 色块锚点上限。防止路径复杂度失控。今天 915 / 769；阈值约 1.5 倍。
    ("complexity.shape_anchors", "色块锚点", "max", {"faithful": 1400, "illustration": 1600}),
    # 内部预览与 SVG 一致：二者差 >0.05 的像素比例。防止预览和导出的 SVG 脱节。今天 0.065 / 0.029；阈值约 2 倍 / 2.8 倍。
    ("consistency.final.frac_gt_005", "预览不一致", "max", {"faithful": 0.12, "illustration": 0.08}),
]

# 插画预设的额外门槛。
ILLUSTRATION_GATES: list[tuple[str, str, str, float]] = [
    # 填色数上限。大色块的配色预算随画面里不同材质的多少变化，硬上限 18（pal_colors）；细节层的细节先复用已有颜色，
    # 复用不了时最多另开 5 种（pal_detail_colors）。总数低于 24（S-3）。
    ("style.palette.fills", "填色数", "max", 23),
    # 每个色系的明度档数均值：防止配色退回连续渐变式的细分。faithful 约 9。
    # 配色的硬上限跟着画面里的色相组数走（每组 7 种），暗调单色的画面不再因为只差明暗的区域多而用满 18 种颜色，
    # 调参集最多 6.0（毛毡狼），上限 6.5。
    ("style.palette.steps_mean", "明度档", "max", 6.5),
    # 无边缘支持的假轮廓长度（按画布对角线归一）。今天最高 1.65（蓝砖），上限 1.7（faithful 最高约 2.3）。
    ("style.false_contour.unsupported_per_diag", "假轮廓", "max", 1.7),
    # 线宽种类：轮廓线与内部线两种。今天 2，上限 2。
    ("style.lines.widths_distinct", "线宽种类", "max", 2),
    # 阴影边界上带线的长度占比：阴影边不描线。今天 0，上限 0.02。
    ("outline.shadow_lined_share", "阴影边带线", "max", 0.02),
]

STAGE3_MS_LIMIT = 15000


def _panel(rgb: np.ndarray, title: str, font: ImageFont.ImageFont) -> Image.Image:
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    bar = 36
    canvas = Image.new("RGB", (image.width, image.height + bar), (22, 24, 28))
    canvas.paste(image, (0, bar))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), display_title(title), fill=(236, 232, 223), font=font)
    return canvas


def _check_svg(text: str, filename: str, failures: list[str]) -> None:
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        failures.append(f"{filename} SVG 无法解析: {exc}")
        return
    if root.tag != f"{{{SVG_NS}}}svg":
        failures.append(f"{filename} 根节点不是 svg")
    ids = {node.attrib.get("id") for node in root.iter(f"{{{SVG_NS}}}g")}
    for required in LAYERS:
        if required not in ids:
            failures.append(f"{filename} 缺少图层 {required}")
    rects = [node.attrib.get("id") for node in root.iter(f"{{{SVG_NS}}}rect")]
    if "canvas-ground" not in rects:
        failures.append(f"{filename} 缺少 canvas-ground")


def ground_gap(svg_text: str, size: tuple[int, int]) -> float:
    """去掉描边后，把 canvas-ground 分别换成黑、白各渲一次（无抗锯齿）；两次不同的像素就是托底露出处。"""
    shapes_svg = render.shapes_only(svg_text)
    root = ET.fromstring(shapes_svg)
    ground = [node for node in root.iter(f"{{{SVG_NS}}}rect") if node.attrib.get("id") == "canvas-ground"]
    if not ground:
        return 1.0
    renders = []
    for fill in ("#000000", "#ffffff"):
        ground[0].set("fill", fill)
        renders.append(render.render(ET.tostring(root, encoding="unicode"), size, crisp=True))
    return float(np.any(renders[0] != renders[1], axis=2).mean())


def _get(record: dict, dotted: str):
    node = record
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _gate(label: str, tag: str, key: str, name: str, direction: str, limit: float, value, failures: list[str]) -> None:
    if not isinstance(value, (int, float)):
        failures.append(f"{label} {tag} {name}：没有取到 {key}")
        return
    bad = value > limit if direction == "max" else value < limit
    if bad:
        sign = ">" if direction == "max" else "<"
        failures.append(f"{label} {tag} {name} [{key}] = {value:.4g} {sign} 门槛 {limit:g}")


def _overrides() -> dict:
    raw = os.environ.get("P2V_BENCH_STAGE3", "").strip()
    return json.loads(raw) if raw else {}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    font = load_font(18)
    failures: list[str] = []
    extra = _overrides()
    if extra:
        print(f"[调试] 阶段三参数覆盖 {extra}", flush=True)
    for sample in SAMPLES:
        path = ROOT / sample["filename"]
        short = sample["short"]
        rgb = load_rgb(path)
        token = "stage3:" + sample["id"]
        diag = get_diagnosis(rgb, token)
        print(f"\n[{short}] {sample['scene']}", flush=True)
        result = run_phase1(rgb, diag["recommended_params"], token=token, diagnosis=diag)
        if result.ink is None or result.oklab is None:
            failures.append(f"{short} 阶段一没有墨线或 OKLab")
            continue
        size = (result.stats["width"], result.stats["height"])
        vector = vectorize(result.ink, result.oklab, source_key="bench:" + sample["id"], display_size=size)
        paths = vector["vector_data"]["paths"]
        renders: dict[str, np.ndarray] = {}
        heat = None
        for preset in PRESET_NAMES:
            label = f"{short}/{preset}"
            out = illustrate(
                result.oklab,
                paths,
                {"grade_vivid": 0, **extra, "preset": preset},  # 门槛按照片原来的颜色定，不算调色
                display_size=size,
                source_key="bench:" + sample["id"],
                paths_key="default",
                w_tex=diag.get("w_tex_256"),
                energy_norm=result.energy_norm,
                source_rgb=rgb,
            )
            stats = out["illustration_stats"]
            record, art = metrics.score(
                rgb,
                out["svg_text"],
                canvas=size,
                ink=result.ink,
                paths=paths,
                previews={"final": out["previews"]["final"], "shapes": out["previews"]["shapes"]},
            )
            record["gap"] = ground_gap(out["svg_text"], size)
            outline = out.get("outline_stats") or {}
            record["outline"] = {"shadow_lined_share": outline.get("shadow_lined_share", 0.0)}
            svg_name = f"{short}_{preset}.svg"
            (OUT_DIR / svg_name).write_text(out["svg_text"], encoding="utf-8")
            _check_svg(out["svg_text"], svg_name, failures)
            if stats["stage3_ms"] > STAGE3_MS_LIMIT:
                timing_issue(f"{label} stage3_ms={stats['stage3_ms']} 超过 {STAGE3_MS_LIMIT}ms", failures)
            gates = [(key, name, direction, limits[preset]) for key, name, direction, limits in GATES]
            if preset == "illustration":
                gates += ILLUSTRATION_GATES
            shown = []
            for key, name, direction, limit in gates:
                value = _get(record, key) if key != "gap" else record["gap"]
                _gate(short, preset, key, name, direction, limit, value, failures)
                if isinstance(value, (int, float)):
                    shown.append(f"{name} {value:.3g}")
            print(f"  {preset:12s} {stats['stage3_ms']:6.0f}ms  " + "  ".join(shown), flush=True)
            renders[preset] = art["full"]
            if preset == "illustration":
                heat = art["heatmap"]
        panels = [
            _panel(result.original, "原图", font),
            _panel(renders["faithful"], "忠实预设 (faithful)", font),
            _panel(renders["illustration"], "插画预设 (illustration)", font),
            _panel(heat, "插画预设 ΔE 热图", font),
        ]
        gap = 8
        sheet = Image.new("RGB", (sum(p.width for p in panels) + gap * (len(panels) - 1), max(p.height for p in panels)), (12, 13, 16))
        x = 0
        for panel in panels:
            sheet.paste(panel, (x, 0))
            x += panel.width + gap
        compare = OUT_DIR / f"{short}_stage3_compare.png"
        sheet.save(compare, format="PNG", optimize=True)
        print(f"  compare {compare}", flush=True)
    if failures:
        print("\n未通过：", flush=True)
        for item in failures:
            print(f"  - {item}", flush=True)
        raise SystemExit(1)
    print("\n阶段三基准通过", flush=True)


if __name__ == "__main__":
    main()
