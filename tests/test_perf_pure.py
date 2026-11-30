# Pure-function tests for the performance changes in desynth.py.
# Added by Muse (INCOgn1t0-BOT), based on Muse's review.
#
# Like tests/test_pure_functions.py (on the correctness branch), these load
# only pure function definitions via ast so no torch/diffusers install is
# needed. The reference implementation below is the pre-change float64
# Butterworth, kept here to prove numeric equivalence of the float32 version.

import ast
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
FUNCS = ["_butterworth_spectrum", "_restore_butterworth", "_restore"]


def _load():
    src = (ROOT / "desynth.py").read_text()
    tree = ast.parse(src)
    wanted = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in FUNCS + ["_split", "_restore_gaussian", "_restore_edge"]:
            wanted[node.name] = node
        targets = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        if any(isinstance(t, ast.Name) and t.id == "_BUTTERWORTH_SPEC_CACHE" for t in targets):
            wanted["_BUTTERWORTH_SPEC_CACHE"] = node
    module = ast.Module(body=[wanted[k] for k in wanted], type_ignores=[])
    ns = {"Path": Path, "DEFAULT_RESTORE_ORDER": 12}
    exec(compile(module, "desynth.py", "exec"), ns)
    return ns


def _reference_butterworth(clean, original, sigma, order=12, pad=64):
    """The original float64 implementation, verbatim in behaviour."""
    original = original.astype("float32")
    diff = clean.astype("float32") - original
    diff = np.pad(diff, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    h, w = diff.shape[:2]
    f = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :])
    fc = np.sqrt(np.log(2) / 2) / (np.pi * sigma)
    gain = 1.0 / (1.0 + (f / fc) ** (2 * order))
    low = np.fft.irfft2(np.fft.rfft2(diff, axes=(0, 1)) * gain[..., None], s=(h, w), axes=(0, 1))
    return (original + low[pad:-pad, pad:-pad]).clip(0, 255)


@pytest.fixture(scope="module")
def pure():
    pytest.importorskip("cv2")
    return _load()


def _pair(h=64, w=80, seed=3):
    rng = np.random.default_rng(seed)
    original = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    clean = np.clip(original.astype(int) + rng.integers(-12, 13, size=(h, w, 3)), 0, 255).astype(np.uint8)
    return clean, original


@pytest.mark.parametrize("sigma,order", [(2.4, 12), (1.2, 12), (2.4, 4), (3.5, 20)])
def test_butterworth_float32_matches_float64_reference(pure, sigma, order):
    clean, original = _pair()
    new = pure["_restore_butterworth"](clean, original, sigma, order)
    ref = _reference_butterworth(clean, original, sigma, order)
    diff = np.abs(new - ref)
    assert diff.max() <= 1.0          # sub-LSB after the final uint8 cast
    assert diff.mean() < 0.05


def test_butterworth_spectrum_cache_reuse(pure):
    from PIL import Image
    clean, original = _pair()
    pure["_BUTTERWORTH_SPEC_CACHE"].clear()
    a = np.asarray(pure["_restore"](Image.fromarray(clean), Image.fromarray(original),
                                    sigma=2.0, mode="butterworth"))
    assert "last" in pure["_BUTTERWORTH_SPEC_CACHE"]
    cached_spec = pure["_BUTTERWORTH_SPEC_CACHE"]["last"][1][0]
    b = np.asarray(pure["_restore"](Image.fromarray(clean), Image.fromarray(original),
                                    sigma=2.8, mode="butterworth"))
    # Second call (different sigma) must have reused the same spectrum object.
    assert pure["_BUTTERWORTH_SPEC_CACHE"]["last"][1][0] is cached_spec
    ref_b = _reference_butterworth(clean, original, 2.8, 12).astype("uint8")
    assert np.abs(b.astype(int) - ref_b.astype(int)).max() <= 1


def test_butterworth_identity(pure):
    from PIL import Image
    _, original = _pair()
    out = np.asarray(pure["_restore"](Image.fromarray(original), Image.fromarray(original),
                                      sigma=2.4, mode="butterworth"))
    assert np.array_equal(out, original)
