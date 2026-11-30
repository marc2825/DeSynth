# Tests for the experimental restore modes and spectrum.py.
# Added by Muse (INCOgn1t0-BOT), based on Muse's review.
#
# Pure functions are loaded from desynth.py via ast (no torch/diffusers
# needed), as in the other test files. Every restore mode must satisfy:
# clean == original  ->  output == original, and constant images stay constant.

import ast
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
FUNCS = ["_split", "_restore_gaussian", "_restore_edge", "_restore_butterworth",
         "_restore_pyramid", "_restore_shrink", "_restore_wiener",
         "_guided_filter", "_restore_guided", "_restore"]


def _load():
    tree = ast.parse((ROOT / "desynth.py").read_text())
    wanted = {n.name: n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name in FUNCS}
    assert not [f for f in FUNCS if f not in wanted]
    module = ast.Module(body=[wanted[f] for f in FUNCS], type_ignores=[])
    ns = {"Path": Path, "DEFAULT_RESTORE_ORDER": 12}
    exec(compile(module, "desynth.py", "exec"), ns)
    return ns


@pytest.fixture(scope="module")
def pure():
    pytest.importorskip("cv2")
    return _load()


def _rng_image(h=56, w=72, seed=1):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def _pair(seed=1):
    original = _rng_image(seed=seed)
    rng = np.random.default_rng(seed + 100)
    clean = np.clip(original.astype(int) + rng.integers(-10, 11, size=original.shape),
                    0, 255).astype(np.uint8)
    return clean, original


NEW_MODES = [("pyramid", 2.4), ("shrink", 1.0), ("wiener", 1.0), ("guided", 2.4)]


@pytest.mark.parametrize("mode,sigma", NEW_MODES)
def test_new_mode_identity(pure, mode, sigma):
    from PIL import Image
    img = _rng_image()
    out = np.asarray(pure["_restore"](Image.fromarray(img), Image.fromarray(img),
                                      sigma=sigma, mode=mode))
    assert np.abs(out.astype(int) - img.astype(int)).max() <= 1


@pytest.mark.parametrize("mode,sigma", NEW_MODES)
def test_new_mode_constant_image(pure, mode, sigma):
    from PIL import Image
    img = np.full((40, 48, 3), 200, dtype=np.uint8)
    out = np.asarray(pure["_restore"](Image.fromarray(img), Image.fromarray(img),
                                      sigma=sigma, mode=mode))
    assert np.abs(out.astype(int) - 200).max() <= 1


def test_pyramid_alpha_extremes(pure):
    from PIL import Image
    clean, original = _pair()
    out_clean = np.asarray(pure["_restore"](
        Image.fromarray(clean), Image.fromarray(original),
        sigma=2.4, mode="pyramid", band_alphas=(0.0, 0.0, 0.0)))
    assert np.abs(out_clean.astype(int) - clean.astype(int)).max() <= 1
    out_orig = np.asarray(pure["_restore"](
        Image.fromarray(clean), Image.fromarray(original),
        sigma=2.4, mode="pyramid", band_alphas=(1.0, 1.0, 1.0)))
    # <= 3 (not 1): pyrDown/pyrUp border handling costs up to 2 LSB near the
    # image corner at coarse levels; the interior reconstructs to <= 1.
    assert np.abs(out_orig.astype(int) - original.astype(int)).max() <= 3


def test_shrink_huge_sigma_returns_clean(pure):
    from PIL import Image
    clean, original = _pair()
    out = np.asarray(pure["_restore"](
        Image.fromarray(clean), Image.fromarray(original),
        sigma=1e6, mode="shrink"))
    assert np.array_equal(out, clean)


def test_spectrum_rows():
    pytest.importorskip("cv2")
    spec = importlib.util.spec_from_file_location("spectrum", ROOT / "spectrum.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    original = _rng_image()
    rows = mod.radial_spectrum(original, original.copy(), bins=16)
    assert rows, "no bins produced"
    assert all(r["power_residual"] == 0.0 for r in rows)  # identical pair
    assert all(r["ratio"] == 0.0 for r in rows)
    clean, _ = _pair()
    rows = mod.radial_spectrum(original, clean, bins=16)
    assert any(r["power_residual"] > 0 for r in rows)
    freqs = [r["freq_center"] for r in rows]
    assert freqs == sorted(freqs)
