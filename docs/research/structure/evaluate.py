"""Resumable per-sample dual-preset evaluation using the project's run_metrics scorer."""

import argparse
import concurrent.futures
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

PRESETS = ("illustration", "flat")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, value):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def import_metrics(code):
    sys.path.insert(0, str(code / "backend"))
    import cv2
    import run_metrics

    cv2.setNumThreads(1)
    return run_metrics


def load_checkpoint(directory, sample_id, signature):
    svg = directory / f"{sample_id}.svg"
    checkpoint = directory / ".samples" / f"{sample_id}.json"
    if not (svg.is_file() and checkpoint.is_file()):
        return None
    try:
        data = json.loads(checkpoint.read_text(encoding="utf-8"))
        if data["signature"] == signature and data["svg_sha256"] == digest(svg):
            return data["metrics"]
    except (ValueError, KeyError):
        pass
    return None


def evaluate(args):
    rm = import_metrics(args.code)
    from pipeline import get_diagnosis, load_rgb, run_phase1
    from stage2 import vectorize
    from stage3 import PRESETS as stage3_presets, illustrate

    if any(preset not in stage3_presets for preset in args.styles):
        raise ValueError(f"Missing requested stage-three preset: {args.styles}")

    sample_id = args.sample_id
    rgb = load_rgb(args.image)
    token = f"stage3:{sample_id}"
    diag = get_diagnosis(rgb, token)
    phase1 = run_phase1(rgb, diag["recommended_params"], token=token, diagnosis=diag)
    if phase1.ink is None or phase1.oklab is None:
        raise RuntimeError(f"{args.image} has no phase-one ink or OKLab")
    size = (phase1.stats["width"], phase1.stats["height"])
    vector = vectorize(
        phase1.ink, phase1.oklab, None, source_key=f"bench:{sample_id}", display_size=size
    )
    paths = vector["vector_data"]["paths"]

    def run_prepared(path, name, stage2, stage3):
        style = stage3["preset"]
        out = illustrate(
            phase1.oklab,
            paths,
            stage3,
            display_size=size,
            source_key=f"bench:{sample_id}",
            paths_key=f"scoring:{style}",
            w_tex=diag.get("w_tex_256"),
            energy_norm=phase1.energy_norm,
            source_rgb=rgb,
        )
        if any(out.get("cache", {}).get(key) for key in ("routing", "regions", "geometry")):
            raise RuntimeError(f"Unexpected stage-three cache hit for {style}: {out['cache']}")
        return {"rgb": rgb, "size": size, "ink": phase1.ink, "paths": paths, "illustration": out}

    # Keep the official runner's score inputs, artifacts and per-sample metric schema.
    rm.run_pipeline = run_prepared
    for preset in args.styles:
        directory = args.out / preset
        record = rm.score_pipeline(
            sample_id, args.image, sample_id, directory, stage3={"preset": preset}
        )
        svg = directory / f"{sample_id}.svg"
        signature = [args.revision, args.image_sha256, rm.render.renderer_version(), preset]
        atomic_json(
            directory / ".samples" / f"{sample_id}.json",
            {"signature": signature, "svg_sha256": digest(svg), "metrics": record},
        )
        print(f"{sample_id} {preset} done", flush=True)


def run_batch(args):
    rm = import_metrics(args.code)
    root = args.corpus
    manifest = json.loads((root / "samples" / "manifest.json").read_text(encoding="utf-8"))
    samples = {}
    for sample in manifest["samples"]:
        sample_id = sample["id"]
        if sample_id != rm._safe(sample_id) or sample_id in samples:
            raise ValueError(f"Invalid or duplicate sample id: {sample_id}")
        image = root / sample["file"]
        samples[sample_id] = (sample, image, digest(image))

    for preset in PRESETS:
        (args.out / preset / ".samples").mkdir(parents=True, exist_ok=True)

    renderer = rm.render.renderer_version()

    def current(preset, sample_id):
        _, _, image_sha256 = samples[sample_id]
        return load_checkpoint(
            args.out / preset, sample_id, [args.revision, image_sha256, renderer, preset]
        )

    def write_reports():
        for preset in PRESETS:
            records = {}
            for sample_id in samples:
                record = current(preset, sample_id)
                if record is not None:
                    records[sample_id] = record
            report = {
                "date": datetime.date.today().isoformat(),
                "mode": "set:all",
                "renderer": renderer,
                "samples": records,
                "meta": {name: samples[name][0] for name in records},
                "overrides": {"stage3": {"preset": preset}},
                "revision": args.revision,
            }
            report["aggregate"] = rm.aggregate(report)
            atomic_json(args.out / preset / "report.json", report)
            print(f"{preset}: {len(records)}/{len(samples)} complete", flush=True)

    def run_sample(sample_id, presets):
        _, image, image_sha256 = samples[sample_id]
        logfile = args.out / f"{sample_id}.log"
        command = [
            sys.executable, __file__, "--code", str(args.code), "--out", str(args.out),
            "--revision", args.revision, "--sample-id", sample_id, "--image", str(image),
            "--image-sha256", image_sha256, "--styles", *presets,
        ]
        with logfile.open("w", encoding="utf-8") as log:
            print(f"starting {sample_id} {' '.join(presets)}", flush=True)
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        print(f"finished {sample_id} exit={result.returncode}", flush=True)
        return sample_id, result.returncode

    with (args.out / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_reports()
        failures = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as executor:
            pending = []
            for sample_id in samples:
                missing = [preset for preset in PRESETS if current(preset, sample_id) is None]
                if missing:
                    pending.append(executor.submit(run_sample, sample_id, missing))
            for future in concurrent.futures.as_completed(pending):
                sample_id, status = future.result()
                if status:
                    failures.append(sample_id)
                write_reports()
        print(f"failures: {', '.join(failures) or 'none'}", flush=True)
        return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--out", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--corpus", type=lambda path: Path(path).resolve())
    parser.add_argument("--revision", required=True)
    parser.add_argument("--jobs", default=1, type=int)
    parser.add_argument("--sample-id")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--image-sha256")
    parser.add_argument("--styles", nargs="+", choices=PRESETS)
    args = parser.parse_args()
    for variable in (
        "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS",
    ):
        os.environ[variable] = "1"
    if args.sample_id:
        evaluate(args)
        return 0
    if args.corpus is None or args.jobs < 1:
        parser.error("batch mode requires --corpus and positive --jobs")
    return run_batch(args)


if __name__ == "__main__":
    raise SystemExit(main())
