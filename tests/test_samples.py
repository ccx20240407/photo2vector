"""样张清单与 run_metrics 命令行辅助的单元测试（不跑管线）。"""

from __future__ import annotations

import json

import pytest
from PIL import Image

import presets
import run_metrics
from presets import SAMPLES, load_manifest, select_samples


def test_manifest_loads_unique_ids():
    manifest = load_manifest()
    assert manifest
    assert len({s["id"] for s in manifest}) == len(manifest)


def test_files_exist_and_open():
    for sample in load_manifest():
        assert sample["abs_path"].is_file(), sample["id"]
        with Image.open(sample["abs_path"]) as im:
            assert min(im.size) > 100


def test_sample_splits_cover_manifest_in_order():
    manifest = load_manifest()
    assert select_samples("all") == manifest
    for split in presets.SPLITS:
        selected = select_samples(split)
        assert selected
        assert selected == [s for s in manifest if s["split"] == split]


def test_builtin_match_presets_samples():
    builtin = select_samples("builtin")
    assert [s["file"] for s in builtin] == [s["filename"] for s in SAMPLES]
    assert [s["short"] for s in builtin] == [s["short"] for s in SAMPLES]


def test_select_unknown_set():
    with pytest.raises(ValueError):
        select_samples("nope")


def test_manifest_rejects_duplicates_and_missing(tmp_path):
    base = load_manifest()[0]
    entry = {k: v for k, v in base.items() if k != "abs_path"}
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"samples": [entry, entry]}), encoding="utf-8")
    with pytest.raises(ValueError, match="重复"):
        load_manifest(path)
    path.write_text(json.dumps({"samples": [dict(entry, file="no/such.jpg")]}), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        load_manifest(path)


def test_workbench_samples_order():
    ws = presets.workbench_samples()
    builtin = [s["id"] for s in SAMPLES]
    extended = [s["id"] for s in load_manifest() if not s["builtin"]]
    assert [s["id"] for s in ws] == builtin + extended
    assert all(s["path"].is_file() for s in ws)


def test_parse_kv():
    got = run_metrics.parse_kv(["palette_k=12", "fit_tol=1.5", "flag=true", "style=taper", "xs=[1,2]"])
    assert got == {"palette_k": 12, "fit_tol": 1.5, "flag": True, "style": "taper", "xs": [1, 2]}
    assert run_metrics.parse_kv(None) == {}
    with pytest.raises(ValueError):
        run_metrics.parse_kv(["oops"])


def test_check_overrides_rejects_unknown():
    run_metrics.check_overrides({"fit_tol": 2.0}, {"palette_k": 10})
    with pytest.raises(ValueError):
        run_metrics.check_overrides({"nope": 1}, {})


def test_compare_intersection():
    rec = {"color": {"full": {"mean": 0.1}}}
    cur = {"samples": {"a": rec, "b": rec}}
    base = {"samples": {"a": rec, "c": rec}}
    lines, fails, _ = run_metrics.compare(cur, base)
    text = "\n".join(lines)
    assert not fails and "跳過：b" in text and "跳過：c" in text
    _, fails, _ = run_metrics.compare({"samples": {"x": rec}}, base)
    assert fails
