"""Check regenerated LOL values against keyed archive rows and the five original test folds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

RESULTS = Path(__file__).resolve().parents[1] / "results"
KEY = ["filename", "method"]


def check(directory, out, include_perceptual=True):
    out.mkdir(parents=True, exist_ok=False)
    val = pd.read_csv(RESULTS / "validation_predictions.csv")
    index = pd.MultiIndex.from_product(
        [sorted(val.filename.unique()), sorted(val.method.unique())], names=KEY
    )
    if len(index) != 2425 or val.filename.nunique() != 485:
        raise ValueError("Expected 485 inputs and five methods")
    files = {
        name: RESULTS / (name + ".csv")
        for name in (
            "validation_predictions",
            "enhancement_metrics",
            "perceptual_metrics",
            "nr_features",
        )
    }
    for name in ["classical", "fractional", "nr_features"] + (
        ["perceptual"] if include_perceptual else []
    ):
        files["new_" + name] = directory / (name + ".csv")
    checks, frames = [], {}
    for name, path in files.items():
        data = pd.read_csv(path).set_index(KEY)
        checks.append(
            dict(
                source=name,
                rows=len(data),
                duplicates=data.index.duplicated().sum(),
                missing=len(index.difference(data.index)),
                extra=len(data.index.difference(index)),
            )
        )
        frames[name] = data
    checks = pd.DataFrame(checks)
    print(checks.to_string(index=False))
    checks.to_csv(out / "keys.csv", index=False)
    if checks[["duplicates", "missing", "extra"]].to_numpy().any():
        raise ValueError("Invalid keys, see keys.csv")
    frames = {k: v.loc[index] for k, v in frames.items()}
    validation = frames["validation_predictions"]
    fold = validation.fold
    assert set(fold) == set(range(5)) and fold.groupby(level="filename").nunique().eq(1).all()
    target = -frames["perceptual_metrics"].lpips
    assert np.array_equal(rankdata(-validation.lpips), rankdata(target))
    rows = []

    def compare(source, column, archive, reference):
        a, b = frames[source][column], frames[archive][reference]
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"Nonfinite values in {column}")
        stats = [spearmanr(a[fold == i], target[fold == i]).statistic for i in range(5)]
        rows.append(
            dict(
                source=source,
                metric=column,
                archive=archive,
                reference=reference,
                max_abs=abs(a - b).max(),
                rank_changes=sum(rankdata(a) != rankdata(b)),
                fold_mean=np.mean(stats),
                **{f"f{i}": value for i, value in enumerate(stats)},
            )
        )

    for name in ["psnr", "ssim", "entropy"]:
        for source in ("new_classical", "new_fractional"):
            compare(source, name, "enhancement_metrics", name)
        compare("new_fractional", name, "perceptual_metrics", name + "_check")
        if include_perceptual:
            compare("new_perceptual", name + "_check", "enhancement_metrics", name)
    for name in frames["nr_features"].columns:
        compare("new_nr_features", name, "nr_features", name)
    if include_perceptual:
        for name in ["lpips", "niqe", "brisque"]:
            compare("new_perceptual", name, "perceptual_metrics", name)
    report = pd.DataFrame(rows)
    report.to_csv(out / "metrics.csv", index=False)
    print(report.iloc[:, :7].to_string(index=False))
    for row in rows:
        if row["source"] == "new_fractional" and row["archive"] == "enhancement_metrics":
            continue
        if row["metric"] in ("niqe", "brisque"):
            continue  # report device-dependent differences without setting a pass threshold
        tolerance = 1e-6 if row["metric"] == "lpips" else 1e-12
        if row["max_abs"] > tolerance or (row["metric"] == "lpips" and row["rank_changes"]):
            raise ValueError(f"Mismatch in {row['metric']}, see metrics.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skip-perceptual", action="store_true", help="Skip regenerated network scores")
    args = ap.parse_args()
    check(args.inputs, args.out, not args.skip_perceptual)
