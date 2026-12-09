import numpy as np

from stage3 import parse_params
from stage3.diffuse import decompose
from stage3.tonesplit import build


def test_relative_diffuse_reconstructs_source_and_flattens_smooth_light():
    height, width = 160, 240
    pigment = np.float32([0.55, 0.05, 0.02])
    illumination = np.linspace(0.78, 1.22, width, dtype=np.float32)[None, :, None]
    source = np.broadcast_to(pigment * illumination, (height, width, 3)).copy()
    diffuse, shading = decompose(source)

    assert np.allclose(diffuse * np.cbrt(shading)[..., None], source, atol=2e-7)
    assert np.isclose(np.median(shading), 1.0, atol=2e-5)
    assert diffuse[..., 0].std() < 0.7 * source[..., 0].std()
    assert np.allclose(diffuse[..., 1] / diffuse[..., 0], pigment[1] / pigment[0])


def test_neutral_step_and_equal_lightness_colour_boundary_are_not_smoothed_away():
    height, width = 120, 200
    source = np.empty((height, width, 3), dtype=np.float32)
    source[:, :100] = (0.48, 0.0, 0.0)
    source[:, 100:] = (0.66, 0.0, 0.0)
    diffuse, shading = decompose(source)
    assert np.max(np.abs(shading - 1.0)) < 0.06
    assert np.all(diffuse[:, 100, 0] - diffuse[:, 99, 0] > 0.17)

    source[:, :100] = (0.55, 0.03, 0.025)
    source[:, 100:] = (0.55, -0.03, 0.025)
    diffuse, shading = decompose(source)
    assert np.allclose(shading, 1.0)
    assert np.allclose(diffuse, source)


def test_black_and_fine_checker_texture_do_not_create_light_gradients():
    y, x = np.mgrid[:120, :200]
    source = np.zeros((120, 200, 3), np.float32)
    source[:, 100:, 0] = 0.3 + 0.08 * ((x[:, 100:] + y[:, 100:]) % 2)
    diffuse, shading = decompose(source)
    assert np.isfinite(diffuse).all()
    assert np.max(np.abs(shading - 1.0)) < 0.07


def test_diffuse_analysis_is_opt_in_for_illustration_and_flat(monkeypatch):
    from stage3 import diffuse, tonesplit

    original = diffuse.decompose
    analyses = []
    decompose_calls = []
    original_analysis = tonesplit.analysis

    def record(lab):
        decompose_calls.append(lab)
        return original(lab)

    def record_analysis(lab, opts):
        analyses.append(lab)
        return original_analysis(lab, opts)

    monkeypatch.setattr(diffuse, "decompose", record)
    monkeypatch.setattr(tonesplit, "analysis", record_analysis)
    source = np.empty((80, 128, 3), np.float32)
    source[:, :64] = (0.45, 0.04, 0.02)
    source[:, 64:] = (0.68, -0.04, 0.025)
    source *= np.linspace(0.9, 1.1, 128, dtype=np.float32)[None, :, None]
    saliency = np.zeros(source.shape[:2], np.float32)
    for preset in ("faithful", "illustration", "flat"):
        params = parse_params({"preset": preset, "dt_levels": 0, "lc_ball": 0})
        assert params["ts_diffuse_strength"] == 0.0
        before = len(decompose_calls)
        off = build(source, saliency, [], params)
        assert len(decompose_calls) == before
        assert np.array_equal(analyses[-1], source)

        on = build(source, saliency, [], {**params, "ts_diffuse_strength": 0.39})
        if preset == "faithful":
            assert len(decompose_calls) == before
            assert np.array_equal(on["labels"], off["labels"])
            assert np.array_equal(analyses[-1], source)
        else:
            assert len(decompose_calls) == before + 1
            expected = source / np.power(original(source).shading, 0.13)[..., None]
            assert np.allclose(analyses[-1], expected)
            assert not np.array_equal(analyses[-1], source)
        for partition in (off, on):
            labels = partition["labels"]
            assert labels[40, 32] != labels[40, 96]
            for region in np.unique(labels):
                assert np.allclose(partition["fill"][region], np.median(source[labels == region], axis=0))
