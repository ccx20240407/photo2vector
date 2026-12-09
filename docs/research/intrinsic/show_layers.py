"""Export the illumination and reflectance estimate on the tone partition's working canvas."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "backend"))

from color_space import oklab_to_srgb
from pipeline import get_diagnosis, load_rgb, run_phase1
from stage3 import _work_size
from stage3.diffuse import decompose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rgb = load_rgb(args.image)
    token = str(args.image.resolve())
    diag = get_diagnosis(rgb, token)
    phase = run_phase1(rgb, diag["recommended_params"], token=token, diagnosis=diag)
    lab = phase.oklab
    height, width = lab.shape[:2]
    size = _work_size(width, height)
    if size != (width, height):
        lab = cv2.resize(lab, size, interpolation=cv2.INTER_AREA)
    reflectance, shading = decompose(lab)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, field in (("working", lab), ("diffuse", reflectance)):
        pixels = np.rint(255 * oklab_to_srgb(field)).astype(np.uint8)
        Image.fromarray(pixels).save(args.out / f"{name}.png")
    # Unit illumination is mid-grey; each factor of two spans half the range.
    preview = np.clip(0.5 + 0.5 * np.log2(shading), 0.0, 1.0)
    Image.fromarray(np.rint(255 * preview).astype(np.uint8)).save(args.out / "shading.png")
    np.savez_compressed(args.out / "layers.npz", diffuse_oklab=reflectance, shading_linear=shading)


if __name__ == "__main__":
    main()
