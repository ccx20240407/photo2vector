"""Resumable per-sample dual-preset evaluation using the project's run_metrics scorer."""

import argparse
import concurrent.futures
import datetime
import fcntl
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile

PRESETS = ("illustration", "flat")
PREPROCESS_MODULES = (
    "pipeline.py", "color_space.py", "discriminator.py", "line_extractors.py",
    "postprocess.py", "presets.py", "smoothing.py", "tensor_norm.py",
    "multiband.py", "stage2.py",
)


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def fingerprint(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def runtime_versions():
    packages = ("numpy", "scipy", "scikit-image", "opencv-contrib-python-headless", "Pillow")
    versions = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    platform = os.uname()
    return {"python": sys.version, "packages": versions, "platform": (platform.sysname, platform.machine)}


def preprocessing_signature(args):
    backend = args.code / "backend"
    modules = [backend / name for name in PREPROCESS_MODULES]
    modules.extend(sorted((backend / "vectorize").rglob("*.py")))
    return fingerprint({
        "cache_format": 1,
        "modules": {str(path.relative_to(backend)): digest(path) for path in modules},
        "runtime": runtime_versions(),
        "stage2_overrides": args.settings.get("stage2", {}),
        "phase1": "image diagnosis and its recommended parameters",
        "threads": 1,
    })


def stage_options(settings, preset):
    return {**settings.get("stage3", {}).get(preset, {}), "preset": preset}


def score_signature(args, image_sha256, renderer, preset):
    original = [args.revision, image_sha256, renderer, preset]
    if args.settings:
        original.append(fingerprint(args.settings))
    return original


def preprocess(args):
    import numpy as np
    from pipeline import get_diagnosis, load_rgb, run_phase1
    from stage2 import parse_params as stage2_params, vectorize

    sample_id = args.sample_id
    input_digest = digest(args.image)
    if input_digest != args.image_sha256:
        raise ValueError(f"Input changed since manifest load: {args.image}")
    stage2_overrides = args.settings.get("stage2", {})
    key = [args.preprocess_signature, input_digest, sample_id]
    cache_file = args.cache / f"{fingerprint(key)}.npz"
    try:
        with np.load(cache_file, allow_pickle=False) as cached:
            meta = json.loads(str(cached["metadata"]))
            if (meta["key"] != key or meta["stage2"] != stage2_params(stage2_overrides)
                    or meta.get("phase1_sha256", fingerprint(meta["phase1"])) != fingerprint(meta["phase1"])):
                raise ValueError("Preprocessing metadata mismatch")
            arrays = {name: cached[name] for name in ("rgb", "ink", "oklab", "w_tex", "energy_norm")}
            return {
                **{name: value if value.size else None for name, value in arrays.items()},
                "size": tuple(meta["size"]),
                "paths": meta["paths"],
            }
    except FileNotFoundError:
        pass
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        print(f"Rebuilding invalid preprocessing cache {cache_file}: {exc}", flush=True)

    rgb = load_rgb(args.image)
    token = f"stage3:{sample_id}"
    diag = get_diagnosis(rgb, token)
    phase1 = run_phase1(rgb, diag["recommended_params"], token=token, diagnosis=diag)
    if phase1.ink is None or phase1.oklab is None:
        raise RuntimeError(f"{args.image} has no phase-one ink or OKLab")
    size = (phase1.stats["width"], phase1.stats["height"])
    vector = vectorize(
        phase1.ink, phase1.oklab, stage2_overrides or None,
        source_key=f"bench:{sample_id}", display_size=size,
    )
    paths = vector["vector_data"]["paths"]
    arrays = {
        "rgb": rgb, "ink": phase1.ink, "oklab": phase1.oklab,
        "w_tex": diag.get("w_tex_256"), "energy_norm": phase1.energy_norm,
    }
    tmp = cache_file.with_name(f".{cache_file.stem}.{os.getpid()}.tmp")
    phase1_params = diag["recommended_params"]
    meta = {
        "key": key, "size": size, "paths": paths, "phase1": phase1_params,
        "phase1_sha256": fingerprint(phase1_params), "stage2": stage2_params(stage2_overrides),
    }
    with tmp.open("wb") as output:
        np.savez(output, metadata=canonical_json(meta),
                 **{name: value if value is not None else np.empty(0) for name, value in arrays.items()})
    tmp.replace(cache_file)
    return {**arrays, "size": size, "paths": paths}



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
    import stage3 as stage

    if any(preset not in stage.PRESETS for preset in args.styles):
        raise ValueError(f"Missing requested stage-three preset: {args.styles}")

    sample_id = args.sample_id
    prepared = preprocess(args)
    if args.prepare_only:
        return

    options = {preset: stage_options(args.settings, preset) for preset in args.styles}
    for params in options.values():
        rm.check_overrides(args.settings.get("stage2", {}), params)

    def structure_parameters(params):
        full = stage.parse_params(params)
        return {key: value for key, value in full.items() if key != "preset" and key not in stage.DRAW_KEYS}

    shareable = len(options) == 2 and structure_parameters(options[PRESETS[0]]) == structure_parameters(options[PRESETS[1]])

    def score_one(preset, directory, mode):
        def run_prepared(path, name, stage2, stage3):
            source_namespace = "shared" if mode == "shared" else preset
            out = stage.illustrate(
                prepared["oklab"],
                prepared["paths"],
                stage3,
                display_size=prepared["size"],
                source_key=f"bench:{sample_id}:{source_namespace}",
                paths_key="default",
                w_tex=prepared["w_tex"],
                energy_norm=prepared["energy_norm"],
                source_rgb=prepared["rgb"],
            )
            hits = out.get("cache", {})
            if mode == "shared" and preset == PRESETS[1]:
                if not all(hits.get(key) for key in ("saliency", "routing", "regions")):
                    raise RuntimeError(f"Compatible extraction was not shared: {hits}")
            elif any(hits.get(key) for key in ("saliency", "routing", "regions", "geometry")):
                raise RuntimeError(f"Unexpected stage-three cache hit for {preset}: {hits}")
            return {**prepared, "illustration": out}

        # Run the official scorer with its original preview/consistency inputs.
        rm.run_pipeline = run_prepared
        return rm.score_pipeline(sample_id, args.image, sample_id, directory, stage3=options[preset])

    if not args.images:
        rm._write_images = lambda *_: None

    if args.audit_shared:
        if not shareable:
            raise RuntimeError("The two presets use different extraction parameters")
        with tempfile.TemporaryDirectory(prefix="p2v-intrinsic-audit-") as temp:
            directory = Path(temp)
            results = {}
            for mode in ("independent", "shared"):
                start = time.perf_counter()
                for preset in args.styles:
                    record = score_one(preset, directory, mode)
                    record.pop("timings_ms", None)
                    record["pipeline_stats"].pop("stage3_ms", None)
                    svg_sha = digest(directory / f"{sample_id}.svg")
                    if preset in results and results[preset] != (svg_sha, record):
                        raise RuntimeError(f"Shared extraction changed {sample_id}/{preset} outputs")
                    results[preset] = (svg_sha, record)
                print(f"{sample_id} {mode}: {time.perf_counter() - start:.2f}s", flush=True)
            print(f"{sample_id}: SVG hashes and all non-timing metrics identical", flush=True)
        return

    mode = "shared" if args.reuse_extraction and shareable else "independent"
    for preset in args.styles:
        directory = args.out / preset
        record = score_one(preset, directory, mode)
        svg = directory / f"{sample_id}.svg"
        signature = score_signature(args, args.image_sha256, rm.render.renderer_version(), preset)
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
            args.out / preset, sample_id, score_signature(args, image_sha256, renderer, preset)
        )

    def write_reports():
        for preset in PRESETS:
            records = {}
            for sample_id in samples:
                record = current(preset, sample_id)
                if record is not None:
                    records[sample_id] = record
            path = args.out / preset / "report.json"
            prior = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            report = {
                "date": datetime.date.today().isoformat(),
                "mode": "set:all",
                "renderer": renderer,
                "samples": records,
                "meta": {name: samples[name][0] for name in records},
                "overrides": {"stage3": stage_options(args.settings, preset)},
                "revision": args.revision,
            }
            if args.settings.get("stage2"):
                report["overrides"]["stage2"] = args.settings["stage2"]
            report["preprocess_signature"] = args.preprocess_signature
            report["manifest_sha256"] = digest(root / "samples" / "manifest.json")
            report["reuse_extraction"] = args.reuse_extraction
            if prior.get("revision") == args.revision and "lineage" in prior:
                lineage = prior["lineage"]
                inherited = [name for name in lineage["samples"] if name in records]
                if inherited:
                    report["lineage"] = {**lineage, "samples": inherited}
            report["aggregate"] = rm.aggregate(report)
            atomic_json(path, report)
            print(f"{preset}: {len(records)}/{len(samples)} complete", flush=True)

    def run_sample(sample_id, presets):
        _, image, image_sha256 = samples[sample_id]
        logfile = args.out / f"{sample_id}.log"
        command = [
            sys.executable, __file__, "--code", str(args.code), "--out", str(args.out),
            "--revision", args.revision, "--sample-id", sample_id, "--image", str(image),
            "--image-sha256", image_sha256, "--cache", str(args.cache),
            "--preprocess-signature", args.preprocess_signature, "--styles", *presets,
        ]
        if args.config is not None:
            command.extend(("--config", str(args.config)))
        if args.images:
            command.append("--images")
        if args.reuse_extraction:
            command.append("--reuse-extraction")
        if args.prepare_only:
            command.append("--prepare-only")
        with logfile.open("w", encoding="utf-8") as log:
            print(f"starting {sample_id} {' '.join(presets)}", flush=True)
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        print(f"finished {sample_id} exit={result.returncode}", flush=True)
        return sample_id, result.returncode

    with (args.out / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.prepare_only:
            write_reports()
        failures = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as executor:
            pending = []
            for sample_id in samples:
                missing = [preset for preset in PRESETS if args.prepare_only or current(preset, sample_id) is None]
                if missing:
                    pending.append(executor.submit(run_sample, sample_id, missing))
            for future in concurrent.futures.as_completed(pending):
                sample_id, status = future.result()
                if status:
                    failures.append(sample_id)
                if not args.prepare_only:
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
    parser.add_argument("--cache", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--config", type=lambda path: Path(path).resolve(),
                        help="JSON with stage2 overrides and/or preset-keyed stage3 overrides")
    parser.add_argument("--prepare-only", action="store_true", help="Cache phase 1/2 without scoring SVGs")
    parser.add_argument("--images", action="store_true", help="Also save metric PNGs")
    parser.add_argument("--reuse-extraction", action="store_true",
                        help="Enable the normal stage-three extraction cache for compatible presets")
    parser.add_argument("--audit-shared", action="store_true",
                        help="Compare both presets with and without the shared extraction cache for one image")
    parser.add_argument("--preprocess-signature")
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
    args.settings = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    if set(args.settings) - {"stage2", "stage3"}:
        parser.error("config accepts only stage2 and stage3 keys")
    if set(args.settings.get("stage3", {})) - set(PRESETS):
        parser.error("stage3 overrides must group options by illustration and/or flat")
    computed_signature = preprocessing_signature(args)
    if args.preprocess_signature not in (None, computed_signature):
        parser.error("preprocessing inputs changed since batch startup")
    args.preprocess_signature = computed_signature
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.sample_id:
        evaluate(args)
        return 0
    if args.audit_shared:
        parser.error("--audit-shared requires --sample-id, --image, --image-sha256 and both --styles")
    if args.corpus is None or args.jobs < 1:
        parser.error("batch mode requires --corpus and positive --jobs")
    return run_batch(args)


if __name__ == "__main__":
    raise SystemExit(main())
