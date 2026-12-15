"""Compute LPIPS, NIQE and BRISQUE for the five classical enhancement methods.

Use --preprocessed for the paired image directory and --output for a new CSV.
PSNR and SSIM check the classical output. All other inputs remain unchanged."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

try:
    import torch
    import pyiqa
except ImportError as exc:  # pragma: no cover
    sys.exit(
        "Missing dependency. Install with:\n"
        "  pip install pyiqa torch torchvision\n"
        f"(import error: {exc})"
    )

from preprocessing.enhancement.methods import (
    apply_clahe,
    apply_gamma_correction,
    apply_log_transform,
    apply_retinex,
    histogram_equalization,
)
from evaluation.metrics import classical_pair, compute_entropy

# ---------------------------------------------------------------------------
# Paths (relative to project root)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
LOW_DIR = BASE_DIR / "preprocessed" / "low"
HIGH_DIR = BASE_DIR / "preprocessed" / "high"
CLASSICAL_CSV = BASE_DIR / "results" / "enhancement_metrics.csv"
OUTPUT_CSV = Path("perceptual_run.csv")

# CSV method label -> enhancement function.
# Update these keys if enhancement_metrics.csv uses different method labels.
METHODS = {
    "clahe": apply_clahe,
    "gamma": apply_gamma_correction,
    "log": apply_log_transform,
    "retinex": apply_retinex,
    "hist_eq": histogram_equalization,
}


def resolve_image(directory: Path, filename: str) -> Path:
    """Return the image path, trying the name as-is then common extensions."""
    candidate = directory / filename
    if candidate.exists():
        return candidate
    stem = Path(filename).stem
    for ext in (".png", ".jpg", ".jpeg", ".bmp"):
        alt = directory / f"{stem}{ext}"
        if alt.exists():
            return alt
    raise FileNotFoundError(f"Image not found for '{filename}' in {directory}")


def load_rgb_float(path: Path) -> np.ndarray:
    """Load an image as RGB float32 in [0, 1]."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0


def to_tensor(img_rgb_float: np.ndarray, device: str) -> "torch.Tensor":
    """HWC RGB float[0,1] numpy -> (1,3,H,W) torch tensor on device."""
    t = torch.from_numpy(img_rgb_float).permute(2, 0, 1).unsqueeze(0).contiguous()
    return t.to(device).float()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preprocessed', type=Path, default=LOW_DIR.parent)
    parser.add_argument('--output', type=Path, default=OUTPUT_CSV)
    parser.add_argument('--fractional', action='store_true', help='Check using fractional PSNR/SSIM')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new output file')
    if not CLASSICAL_CSV.exists():
        sys.exit(f"Not found: {CLASSICAL_CSV} (run the enhancement pipeline first).")

    df = pd.read_csv(CLASSICAL_CSV)
    filenames = sorted(df["filename"].unique())
    csv_methods = sorted(df["method"].unique())
    print(f"Images: {len(filenames)} | methods in CSV: {csv_methods}")

    unknown = [m for m in csv_methods if m not in METHODS]
    if unknown:
        print(f"[WARN] CSV methods without a mapping in METHODS: {unknown}")
        print("       Edit the METHODS dict so the keys match the CSV labels.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print("Creating perceptual metrics (first run downloads small weights)...")
    lpips_m = pyiqa.create_metric("lpips", device=device)      # FR, lower=better
    niqe_m = pyiqa.create_metric("niqe", device=device)        # NR, lower=better
    brisque_m = pyiqa.create_metric("brisque", device=device)  # NR, lower=better

    rows = []
    n = len(filenames)
    for i, fname in enumerate(filenames, 1):
        low = load_rgb_float(resolve_image(args.preprocessed / "low", fname))
        high = load_rgb_float(resolve_image(args.preprocessed / "high", fname))
        high_t = to_tensor(high, device)

        for label, fn in METHODS.items():
            enh = np.clip(fn(low), 0.0, 1.0).astype(np.float32)  # RGB float [0,1]
            enh_t = to_tensor(enh, device)
            with torch.no_grad():
                lpips_val = float(lpips_m(enh_t, high_t).item())
                niqe_val = float(niqe_m(enh_t).item())
                brisque_val = float(brisque_m(enh_t).item())
            psnr, ssim = classical_pair(enh, high, fractional=args.fractional)
            rows.append(
                {
                    "filename": fname,
                    "method": label,
                    "lpips": lpips_val,
                    "niqe": niqe_val,
                    "brisque": brisque_val,
                    # consistency-check columns:
                    "psnr_check": psnr,
                    "ssim_check": ssim,
                    "entropy_check": compute_entropy(enh),
                }
            )
        if i % 25 == 0 or i == n:
            print(f"  {i}/{n} images done")

    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, mode="x")
    print(f"\nSaved: {args.output}  ({len(out)} rows)")

    # ---- consistency check against enhancement_metrics.csv ----
    print("\nConsistency check (recomputed vs enhancement_metrics.csv):")
    merged = out.merge(df, on=["filename", "method"], how="outer", validate="1:1", indicator=True)
    if not merged["_merge"].eq("both").all():
        raise ValueError("Enhanced keys differ from the archive")
    ok = True
    for col in ["psnr", "ssim", "entropy"]:
        diff = (merged[f"{col}_check"] - merged[col]).abs()
        flag = "" if diff.max() < 1e-3 else "  <-- LARGE, check loading/color order"
        if diff.max() >= 1e-3:
            ok = False
        print(f"  {col:8s}: mean|d|={diff.mean():.4g}  max|d|={diff.max():.4g}{flag}")
    if ok:
        print("Classical checks agree within 1e-3.")
    else:
        print("Classical values differ. Check the selected PSNR/SSIM input representation.")


if __name__ == "__main__":
    main()
