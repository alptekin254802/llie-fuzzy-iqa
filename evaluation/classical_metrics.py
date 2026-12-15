"""Regenerate the five LOL operators' PSNR, SSIM and entropy from paired RGB images."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.metrics import classical_pair, compute_entropy
from evaluation.nr_features import METHODS, load_rgb_float, nr_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocessed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--features", type=Path, help="Also write the six unchanged NR features")
    parser.add_argument("--fractional", action="store_true", help="Use floating-point PSNR/SSIM inputs")
    args = parser.parse_args()
    for target in (args.output, args.features):
        if target is not None and target.exists():
            raise FileExistsError("Choose a new output file")
    if args.features and args.features.resolve() == args.output.resolve():
        raise ValueError("Use different files for metrics and features")
    rows, features = [], []
    for path in sorted((args.preprocessed / "low").glob("*.png")):
        low = load_rgb_float(path)
        high = load_rgb_float(args.preprocessed / "high" / path.name)
        for method, fn in METHODS.items():
            im = np.clip(fn(low), 0, 1).astype(np.float32)
            psnr, ssim = classical_pair(im, high, fractional=args.fractional)
            key = dict(filename=path.name, method=method)
            values = nr_features(im) if args.features else dict(entropy=compute_entropy(im))
            rows.append(dict(**key, psnr=psnr, ssim=ssim, entropy=values["entropy"]))
            if args.features:
                features.append(dict(**key, **values))
    if not rows:
        raise ValueError("No paired low/high PNG images")
    for target, data in [(args.output, rows), (args.features, features)]:
        if target:
            target.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(data).to_csv(target, index=False, mode="x")


if __name__ == "__main__":
    main()
