# Pure-function tests for desynth.py / compare.py.
# Added by Muse (INCOgn1t0-BOT), based on Muse's review.
#
# desynth.py imports torch/diffusers at module level, which are far too heavy
# for a smoke-test environment. These tests therefore load only the pure
# function definitions from the source (via ast) and exercise those. The
# pipeline itself is not covered here and needs a real GPU machine.

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent

PURE_FUNCS = [
    "_is_oom",
    "_resolve_gguf",
    "validate_args",
    "_split",
    "_restore_gaussian",
    "_restore_edge",
    "_restore_butterworth",
    "_restore",
]


def _load_pure():
    src = (ROOT / "desynth.py").read_text()
    tree = ast.parse(src)
    wanted = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    missing = [name for name in PURE_FUNCS if name not in wanted]
    assert not missing, f"functions not found in desynth.py: {missing}"
    module = ast.Module(body=[wanted[n] for n in PURE_FUNCS], type_ignores=[])
    ns = {"Path": Path, "DEFAULT_RESTORE_ORDER": 12}
    exec(compile(module, "desynth.py", "exec"), ns)
    return ns


@pytest.fixture(scope="module")
def pure():
    pytest.importorskip("cv2")
    return _load_pure()


def _rng_image(h=48, w=64, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


# ---------------------------------------------------------------- _is_oom

def test_is_oom(pure):
    assert pure["_is_oom"](MemoryError("x"))
    assert pure["_is_oom"](RuntimeError("CUDA out of memory: tried to allocate"))
    assert pure["_is_oom"](RuntimeError("memory allocation failed"))
    assert not pure["_is_oom"](RuntimeError("some unrelated failure"))
    assert not pure["_is_oom"](ValueError("out of memory but wrong type"))


# ----------------------------------------------------------- _resolve_gguf

def test_resolve_gguf(pure, tmp_path):
    a, b = tmp_path / "a.gguf", tmp_path / "b.gguf"
    assert pure["_resolve_gguf"]([a, b]) is None
    b.write_bytes(b"x")
    assert pure["_resolve_gguf"]([a, b]) == b
    a.write_bytes(b"x")
    assert pure["_resolve_gguf"]([a, b]) == a


# ------------------------------------------------------------ validate_args

def _args(**kw):
    base = dict(passes=1, steps=32, denoise=[0.15625], restore_sigma=[2.4],
                restore_order=12, resolution=1280, unsharp=0.0)
    base.update(kw)
    return SimpleNamespace(**base)


def test_validate_args_ok(pure):
    assert pure["validate_args"](_args()) == []


@pytest.mark.parametrize("kw", [
    dict(passes=0),
    dict(steps=0),
    dict(denoise=[0.0]),
    dict(denoise=[1.5]),
    dict(denoise=[0.1, -0.2]),
    dict(restore_sigma=[0.0]),
    dict(restore_sigma=[-1.0]),
    dict(restore_order=0),
    dict(resolution=32),
    dict(unsharp=-0.1),
])
def test_validate_args_rejects(pure, kw):
    assert pure["validate_args"](_args(**kw)) != []


# ----------------------------------------------------------------- _restore

@pytest.mark.parametrize("mode,sigma", [("gaussian", 0.8), ("butterworth", 2.4), ("edge", 0.8)])
def test_restore_identity(pure, mode, sigma):
    from PIL import Image
    img = _rng_image()
    out = np.asarray(pure["_restore"](Image.fromarray(img), Image.fromarray(img),
                                      sigma=sigma, mode=mode))
    # clean == original must reproduce the original (float round-off <= 1).
    assert np.abs(out.astype(int) - img.astype(int)).max() <= 1


@pytest.mark.parametrize("mode,sigma", [("gaussian", 0.8), ("butterworth", 2.4), ("edge", 0.8)])
def test_restore_constant_image(pure, mode, sigma):
    from PIL import Image
    img = np.full((32, 40, 3), 128, dtype=np.uint8)
    out = np.asarray(pure["_restore"](Image.fromarray(img), Image.fromarray(img),
                                      sigma=sigma, mode=mode))
    assert np.abs(out.astype(int) - 128).max() <= 1


def test_restore_unknown_mode(pure):
    from PIL import Image
    img = _rng_image(16, 16)
    with pytest.raises(ValueError):
        pure["_restore"](Image.fromarray(img), Image.fromarray(img), sigma=1.0, mode="nope")


# ------------------------------------------------------------ compare.metrics

def test_compare_metrics_identical():
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("skimage")
    import importlib.util
    spec = importlib.util.spec_from_file_location("compare", ROOT / "compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    img = _rng_image()
    m = mod.metrics(img, img.copy())
    assert m["mse"] == 0.0 and m["mae"] == 0.0
    assert m["psnr_db"] == float("inf")
    assert m["ssim"] == pytest.approx(1.0)
    assert m["mean_hist_corr"] == pytest.approx(1.0)
