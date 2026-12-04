"""复现用户在 Photoshop 里的色调分离操作链（只供对照「完整的形状」，不进管线），见 stage3/tonesplit.reference_chain。

用法：.venv/bin/python backend/run_reference_chain.py --set tune --out outputs/reference_chain
每张样张写 <id>.png：原图（缩到画布尺寸）| 操作链结果。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from pipeline import load_rgb  # noqa: E402
from stage3.tonesplit import reference_chain  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default="tune", choices=["builtin", "tune", "holdout", "all"])
    parser.add_argument("--ids", nargs="*", default=None)
    parser.add_argument("--out", default=str(ROOT / "outputs" / "reference_chain"))
    parser.add_argument("--contrast", type=float, default=1.3)
    parser.add_argument("--brightness", type=float, default=0.05)
    parser.add_argument("--levels", type=int, default=2)
    args = parser.parse_args()
    manifest = json.loads((ROOT / "samples" / "manifest.json").read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for item in manifest["samples"]:
        if args.ids:
            if item["id"] not in args.ids:
                continue
        elif args.set == "builtin" and not item.get("builtin"):
            continue
        elif args.set in ("tune", "holdout") and item["split"] != args.set:
            continue
        rgb = load_rgb(ROOT / item["file"])
        h, w = rgb.shape[:2]
        scale = min(1.0, 1024.0 / max(h, w))
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        small = np.asarray(Image.fromarray(rgb).resize(size, Image.BOX))
        poster = reference_chain(small, args.contrast, args.brightness, args.levels)
        Image.fromarray(np.concatenate([small, poster], axis=1)).save(out / f"{item['id']}.png")
        print(item["id"], flush=True)


if __name__ == "__main__":
    main()
