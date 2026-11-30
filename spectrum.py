# Radial power spectrum of the desynth residual r = original - clean.
# Implemented by Muse (INCOgn1t0-BOT), based on Muse's review.
#
# Measurement tool for designing restore filters: it shows which frequency
# bands the img2img pass actually changed, per image pair, as CSV.
# No model downloads; pure numpy/opencv like compare.py.
#
#   python spectrum.py original.png clean.png [--bins 32] [--out spectrum.csv]
#
# The residual contains both real detail the sampler dropped and whatever
# watermark energy it removed, so a peak here is a *candidate* band, not
# proof of where a watermark lives. Bands that are consistent across many
# images (and across image sources) are the interesting ones.

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent


def load(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"can't read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def radial_spectrum(original: np.ndarray, clean: np.ndarray,
                      bins: int = 32, pad: int = 64) -> list[dict]:
    """Log-spaced radial power of (original - clean) and of original itself."""
    orig = original.astype("float32")
    cln = clean.astype("float32")
    if cln.shape != orig.shape:
        cln = cv2.resize(cln, (orig.shape[1], orig.shape[0]),
                         interpolation=cv2.INTER_LANCZOS4)
    resid = orig - cln

    def _power(x: np.ndarray) -> np.ndarray:
        xp = np.pad(x, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        spec = np.fft.rfft2(xp, axes=(0, 1))
        return (spec.real ** 2 + spec.imag ** 2).mean(axis=2)

    p_res = _power(resid)
    p_orig = _power(orig)
    hp = orig.shape[0] + 2 * pad
    wp = orig.shape[1] + 2 * pad
    fy = np.fft.fftfreq(hp)[:, None]
    fx = np.fft.rfftfreq(wp)[None, :]
    radius = np.hypot(fy, fx)

    f_min = 1.0 / max(hp, wp)
    f_max = float(radius.max())
    edges = np.logspace(np.log10(f_min), np.log10(f_max), bins + 1)
    rows = []
    for i in range(bins):
        m = (radius >= edges[i]) & (radius < edges[i + 1])
        if not m.any():
            continue
        pr = float(p_res[m].mean())
        po = float(p_orig[m].mean())
        rows.append({
            "bin": i,
            "freq_lo": float(edges[i]),
            "freq_hi": float(edges[i + 1]),
            "freq_center": float(np.sqrt(edges[i] * edges[i + 1])),
            "power_residual": pr,
            "power_original": po,
            "ratio": pr / po if po > 0 else 0.0,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("original", help="reference (watermarked) image")
    parser.add_argument("clean", help="pre-restore img2img output (--no-restore / intermediate)")
    parser.add_argument("--bins", type=int, default=32, help="log-spaced radial bins")
    parser.add_argument("--pad", type=int, default=64, help="reflect padding before the FFT")
    parser.add_argument("--out", type=Path, default=None, help="CSV output path (default: stdout)")
    args = parser.parse_args()

    rows = radial_spectrum(load(Path(args.original)), load(Path(args.clean)),
                           bins=args.bins, pad=args.pad)
    fields = ["bin", "freq_lo", "freq_hi", "freq_center",
              "power_residual", "power_original", "ratio"]
    if args.out is None:
        writer = csv.DictWriter(sys.stdout, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    else:
        with args.out.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        top = sorted(rows, key=lambda r: r["ratio"], reverse=True)[:3]
        print(f"  -> {args.out}")
        for r in top:
            print(f"  high residual share: {r['freq_lo']:.4f}-{r['freq_hi']:.4f} cycles/px "
                  f"(ratio {r['ratio']:.3f})")


if __name__ == "__main__":
    main()
