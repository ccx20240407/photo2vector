"""图像体检表（P-1）运行脚本：给样张量 imagestats 的统计量，和现有质量指标、阶段一的体检放在一起。

  python backend/run_imagestats.py                       # 15 张，写 outputs/imagestats/image-stats.{json,md}
  python backend/run_imagestats.py --set tune --out DIR

只量不改流程。质量数字取自 docs/metrics/current-illustration.json（勾线平塗預設的當前結果）。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from discriminator import diagnose_image, public_diagnosis  # noqa: E402
from imagestats import STAT_KEYS, measure  # noqa: E402
from pipeline import load_rgb  # noqa: E402
from presets import ROOT, select_samples  # noqa: E402

OUT_DIR = ROOT / "outputs" / "imagestats"
QUALITY_FILE = ROOT / "docs" / "metrics" / "current-illustration.json"

# 统计量：键 -> (表头, 小数位)
STAT_COLS = {
    "l_median": ("明度中位", 2),
    "l_p05": ("p5", 2),
    "l_p95": ("p95", 2),
    "l_range": ("跨度", 2),
    "dark_share": ("暗佔", 2),
    "bright_share": ("亮佔", 2),
    "contrast_dark": ("暗對比", 3),
    "contrast_bright": ("亮對比", 3),
    "texture_level": ("紋理", 4),
    "texture_share": ("紋佔", 2),
    "grain_level": ("顆粒", 4),
    "edge_width": ("邊寬", 2),
    "edge_density": ("邊密", 3),
    "soft_share": ("軟焦", 2),
    "chromatic_share": ("有色", 2),
    "neutral_share": ("中性", 2),
    "hue_groups_90": ("色組", 0),
    "hue_spread": ("色散", 2),
    "flat_share": ("平坦", 2),
    "gradient_share": ("漸變", 2),
}

# 质量数字：键 -> (表头, 取值路径, 小数位, 越高越好吗)
QUALITY_COLS = {
    "recall": ("色塊召回", ("boundary", "shapes", "recall"), 2, True),
    "bad_frac": ("ΔE>0.10", ("color", "full", "bad_frac"), 3, False),
    "largest_blob": ("最大壞塊", ("color", "full", "largest_blob"), 3, False),
    "shape_count": ("色塊數", ("complexity", "shape_count"), 0, None),
    "unsupported": ("假輪廓", ("style", "false_contour", "unsupported_per_diag"), 2, False),
}

CORR_THRESHOLD = 0.6


def _dig(obj, path):
    for key in path:
        obj = obj[key]
    return obj


def load_quality(path: Path = QUALITY_FILE) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["samples"]


def spearman(x, y) -> float | None:
    """Spearman 秩相关（平均秩处理并列）；任一列为常数时返回 None。"""
    from scipy.stats import rankdata

    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    rx, ry = rankdata(x), rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def collect(samples: list[dict], quality: dict) -> dict:
    out = {"samples": {}, "meta": {}}
    for s in samples:
        rgb = load_rgb(s["abs_path"])
        stats = measure(rgb)
        diag = _without_timings(public_diagnosis(diagnose_image(rgb)))
        rec = {"stats": stats, "diagnosis": diag}
        q = quality.get(s["id"])
        if q is not None:
            rec["quality"] = {key: float(_dig(q, spec[1])) for key, spec in QUALITY_COLS.items()}
        out["samples"][s["id"]] = rec
        out["meta"][s["id"]] = {"short": s["short"], "split": s["split"]}
    ids = [i for i, r in out["samples"].items() if "quality" in r]
    corr = {}
    for sk in STAT_KEYS:
        corr[sk] = {}
        for qk in QUALITY_COLS:
            xs = [out["samples"][i]["stats"][sk] for i in ids]
            ys = [out["samples"][i]["quality"][qk] for i in ids]
            corr[sk][qk] = spearman(xs, ys)
    out["correlation"] = {"n": len(ids), "threshold": CORR_THRESHOLD, "rho": corr}
    return out


def _fmt(value, digits):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{value:.{digits}f}"


def render_markdown(data: dict) -> str:
    ids = list(data["samples"])
    meta = data["meta"]
    n = data["correlation"]["n"]
    lines = ["# 圖像體檢表（P-1）", ""]
    lines += [
        "每張圖在 OKLab 裡量一組連續的統計量（`backend/imagestats.py`，長邊統一縮到 512 再量），"
        "再和現有的質量數字放在一起，看失敗的圖是否沿這些量聚在一起。**只量，不改任何流程。**",
        "",
        "## 1. 體檢統計量",
        "",
    ]
    heads = ["樣張", "集"] + [STAT_COLS[k][0] for k in STAT_KEYS]
    lines.append("| " + " | ".join(heads) + " |")
    lines.append("|" + "---|" * len(heads))
    for i in ids:
        st = data["samples"][i]["stats"]
        cells = [meta[i]["short"], meta[i]["split"]] + [_fmt(st[k], STAT_COLS[k][1]) for k in STAT_KEYS]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "圖例（明度 L：0 黑、1 白；色度 C = sqrt(a² + b²)；長度單位是 512 長邊下的像素）：",
        "",
        "- **明度中位 / p5 / p95 / 跨度**：明度的中位數、5%、95% 分位，跨度 = p95 − p5。中位數低是暗調圖。",
        "- **暗佔 / 亮佔**：明度 < 0.35 / > 0.85 的像素佔比。",
        "- **暗對比 / 亮對比**：明度低於 / 不低於中位數的那一半像素裡，局部明度標準差（7 × 7 窗口）的中位數。暗對比很小，說明暗部的結構被壓在黑裡。",
        "- **紋理**：離開邊緣處、中尺度（σ = 2 像素）紋理能量的中位數；**紋佔**：紋理能量超過底噪門檻（0.01）的面積佔比；**顆粒**：細尺度（σ = 1 像素）紋理能量的中位數（噪點、網點）。",
        "- **邊寬**：強邊緣的典型寬度（邊緣兩側明度差 ÷ 峰值梯度，像素），小 = 銳利，大 = 柔和；**邊密**：強邊緣像素佔全圖比例。",
        "- **軟焦**：有明暗起伏、卻沒有銳利邊緣的面積佔比（景深虛化；渲染裡的柔和漸變也算在內）。",
        "- **有色**：C > 0.04 的像素佔比；**中性**：C < 0.02 的像素佔比；**色組**：覆蓋 90% 有色面積要幾個色相組（色相環分 24 格）；**色散**：色相的環形離散度（0 = 單一色相，越大越分散）。",
        "- **平坦**：沒有梯度也沒有紋理的面積佔比；**漸變**：紋理低但有穩定斜率的面積佔比（3D 渲染、柔和明暗）。",
        "",
        "## 2. 同一批樣張的現有質量數字",
        "",
        "取自 `docs/metrics/current-illustration.json`（勾線平塗預設）。",
        "",
    ]
    qheads = ["樣張", "集"] + [QUALITY_COLS[k][0] for k in QUALITY_COLS]
    lines.append("| " + " | ".join(qheads) + " |")
    lines.append("|" + "---|" * len(qheads))
    for i in ids:
        q = data["samples"][i].get("quality")
        cells = [meta[i]["short"], meta[i]["split"]]
        cells += [_fmt(q[k], QUALITY_COLS[k][2]) if q else "–" for k in QUALITY_COLS]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "- **色塊召回**（`boundary.shapes.recall`）越高越好；**ΔE>0.10**（`color.full.bad_frac`）、**最大壞塊**（`color.full.largest_blob`）、**假輪廓**（`style.false_contour.unsupported_per_diag`）越低越好；**色塊數**（`complexity.shape_count`）只是複雜度。",
        "",
        "## 3. 統計量與質量數字的 Spearman 秩相關",
        "",
        f"**樣本只有 n = {n}**，所以只有很強的相關才有意義；|ρ| ≥ {CORR_THRESHOLD} 的格子用粗體標出。相關不等於因果，一個統計量也可能只是替另一個說話（例如暗圖多半也軟、也少色）。常數列記為 –。",
        "",
    ]
    cheads = ["統計量"] + [QUALITY_COLS[k][0] for k in QUALITY_COLS]
    lines.append("| " + " | ".join(cheads) + " |")
    lines.append("|" + "---|" * len(cheads))
    rho = data["correlation"]["rho"]
    for sk in STAT_KEYS:
        cells = [STAT_COLS[sk][0]]
        for qk in QUALITY_COLS:
            v = rho[sk][qk]
            if v is None:
                cells.append("–")
            elif abs(v) >= CORR_THRESHOLD:
                cells.append(f"**{v:+.2f}**")
            else:
                cells.append(f"{v:+.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## 4. 階段一現有的體檢（`discriminator.diagnose_image`，256 px）",
        "",
        "這是工作台「智能自適應」用的診斷：選去紋理和提亮的策略，只服務階段一（提線稿）。這裡列它的策略標籤和幾個關鍵數字，看哪些我們新量的東西它已經量過。",
        "",
    ]
    dheads = ["樣張", "策略", "紋理方法", "明度中位", "暗佔", "跨度", "局部明度變異", "邊緣密度", "色度邊佔", "週期性", "粗糙度", "光照不均", "噪點σ"]
    lines.append("| " + " | ".join(dheads) + " |")
    lines.append("|" + "---|" * len(dheads))
    for i in ids:
        d = data["samples"][i]["diagnosis"]
        m, sc = d["metrics"], d["scores"]
        cells = [
            meta[i]["short"], d["strategy_label"], d["texture_method"],
            _fmt(m["median_L"], 2), _fmt(m["dark_ratio"], 2), _fmt(m["span"], 2), _fmt(m["loc_cv"], 2),
            _fmt(m["edge_density"], 3), _fmt(m["chroma_frac"], 4),
            _fmt(sc["periodicity"], 2), _fmt(sc["roughness"], 2), _fmt(sc["hdr_unevenness"], 2), _fmt(sc["noise_sigma"], 4),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "- 明度中位、跨度、邊緣密度、色度邊佔、噪點σ 和第 1 節的量大致對應；它是 256 px 的探針，閾值和單位與本表不同（它的「暗佔」只數接近純黑的像素，所以和第 1 節的暗佔差很多）。",
        "- 它把多個量揉成「週期性、粗糙度、光照不均」幾個分數再選策略；沒有單獨的「邊緣寬度」、「軟焦面積」、「平坦／漸變面積」、「色相組數」。",
        "",
    ]
    return "\n".join(lines)


def _without_timings(value):
    """去掉耗时字段（键名以 _ms 结尾）：它们每次运行都不同，留在快照里会让两次运行的结果对不上。"""
    if isinstance(value, dict):
        return {key: _without_timings(item) for key, item in value.items() if not str(key).endswith("_ms")}
    if isinstance(value, list):
        return [_without_timings(item) for item in value]
    return value


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="圖像體檢表（P-1）")
    ap.add_argument("--set", default="all", choices=["builtin", "tune", "holdout", "all"])
    ap.add_argument("--out", default=str(OUT_DIR), help="輸出目錄")
    args = ap.parse_args(argv)
    samples = select_samples(args.set)
    data = collect(samples, load_quality())
    data["set"] = args.set
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "image-stats.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "image-stats.md").write_text(render_markdown(data), encoding="utf-8")
    print(f"已寫入 {out / 'image-stats.json'} 和 {out / 'image-stats.md'}（{len(samples)} 張）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
