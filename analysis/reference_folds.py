"""Compare LOL filename folds with folds grouped by decoded normal-light pixels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from analysis import monotone_fuzzy as mono, reviewer_experiments as rev
from analysis.studies.common import within_group
from evaluation.frozen_scorer import FrozenScorer

RESULTS = Path(__file__).resolve().parents[1] / "results"
KEY = ["filename", "method"]
SPLITS = ("input_fold", "reference_fold")
WITHIN = ["MethodMean", "NR-free", "NR-train", "NR-mono", "Linear", "RF", "SVR"]


def table(name, exact=False):
    return pd.read_csv(RESULTS / (name + ".csv"), float_precision="round_trip" if exact else None)


def assign(groups):
    indices = np.full(len(groups), -1)
    for fold, (train, test) in enumerate(rev.group_kfold(groups, 5, 42)):
        assert not set(groups[train]) & set(groups[test]) and (indices[test] == -1).all()
        indices[test] = fold
    assert (indices >= 0).all()
    return indices


def split_map():
    ref = table("studies/parameter_selection/confirmation/prior_references")
    ref = ref.loc[ref.collection == "LOL485", ["id", "rgb_sha256"]].copy()
    ref["filename"] = ref.pop("id").str.removeprefix("LOL/")
    assert (
        len(ref) == 485 and ref.filename.is_unique and ref.rgb_sha256.str.fullmatch("[a-f0-9]{64}").all()
    )
    ref = ref.sort_values("filename").reset_index(drop=True)
    ref["input_fold"] = assign(ref.filename.to_numpy())
    ref["reference_fold"] = assign(ref.rgb_sha256.to_numpy())
    group = ref.groupby("rgb_sha256")
    ref["size"] = group.filename.transform("size")
    ref["original_folds"] = group.input_fold.transform("nunique")
    assert group.reference_fold.nunique().max() == 1
    repeated = ref[ref["size"] > 1]
    spread = ref[ref.original_folds > 1]
    counts = (
        len(group),
        repeated.rgb_sha256.nunique(),
        len(repeated),
        spread.rgb_sha256.nunique(),
        len(spread),
    )
    assert counts == (399, 66, 152, 58, 136), counts
    return ref[["filename", "rgb_sha256", *SPLITS, "size", "original_folds"]]


def paired(d, other):
    if len(other) != len(d) or other.duplicated(KEY).any():
        raise ValueError("Expected unique filename and method pairs")
    aligned = d[KEY].merge(other, on=KEY, validate="1:1", sort=False)
    if not d[KEY].equals(aligned[KEY]):
        raise ValueError("Missing or reordered pairs")
    return aligned


def inputs(ref, regenerated=None):
    if rev.RESULTS.resolve() != RESULTS:
        raise ValueError("Unset RESULTS_DIR to use the distributed tables")
    source = rev.load_data()[0]
    d = source.merge(ref, on="filename", validate="m:1", sort=False)
    assert len(d) == 2425 and d[KEY].equals(source[KEY]) and not d.duplicated(KEY).any()
    assert d.groupby("filename").size().eq(5).all() and d.method.nunique() == 5
    check = paired(d, table("validation_predictions"))
    assert check.fold.equals(d.input_fold)
    if regenerated:
        # Preserve the distributed row order even when operators were run in a different order.
        for file, cols in [
            ("nr_features", rev.NR_FEATURES),
            ("classical", ["psnr", "ssim"]),
            ("perceptual", ["lpips", "niqe", "brisque"]),
        ]:
            fresh = paired(d, pd.read_csv(regenerated / (file + ".csv")))
            d[cols] = fresh[cols]
    assert not d.isna().any().any()
    return d


def fixed(d):
    fields = {
        "SSIM": "ssim",
        "Entropy": "entropy",
        "Contrast": "contrast",
        "Energy": "sharpness",
        "Hand-tuned": "fuzzy_score",
        "MUSIQ": "musiq",
        "MANIQA": "maniqa",
        "CLIP-IQA": "clipiqa",
        "PSNR": "psnr",
    }
    pred = {name: d[col].to_numpy() for name, col in fields.items()}
    pred["CLIP-IQA+"] = paired(d, table("clipiqa_plus_scores")).clipiqa_plus.to_numpy()
    extra = paired(d, table("studies/extra_metrics_lol_scores", True))
    pred.update(
        BPRI=-extra.bpri.to_numpy(), BMPRI=-extra.bmpri.to_numpy(), StairIQA=extra.stairiqa.to_numpy()
    )
    rich = table("studies/richiqa_scores", True).query("dataset == 'lol'")
    rich = extra[["name"]].merge(rich, on="name", validate="1:1")
    assert np.array_equal(rich.scene, d.filename)
    pred["RichIQA"] = rich.score.to_numpy()
    return pred


def estimate(job):
    d, split, fold, model = job
    train, test = (
        np.flatnonzero(d[split].to_numpy() != fold),
        np.flatnonzero(d[split].to_numpy() == fold),
    )
    y = -d.lpips.to_numpy()
    cols = rev.FR_FEATURES if model.startswith("FR") else rev.NR_FEATURES
    idx = train if model.endswith("train") else None
    x, flips = rev.orient_arrays(d, cols, y, sign_idx=idx)
    pred = {}
    with threadpool_limits(limits=1):
        if model == "baselines":
            features = np.column_stack(x)
            for name, fit in [
                ("Linear", make_pipeline(StandardScaler(), LinearRegression())),
                ("SVR", make_pipeline(StandardScaler(), SVR(C=10.0, gamma="scale"))),
                ("RF", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=1)),
            ]:
                pred[name] = fit.fit(features[train], y[train]).predict(features[test])
            means = d.iloc[train].assign(target=y[train]).groupby("method").target.mean()
            pred["MethodMean"] = d.method.iloc[test].map(means).to_numpy()
            signs = FrozenScorer("nr_mono").signs
            train_flips = rev.orient_arrays(d, cols, y, sign_idx=train)[1]
            assert flips == train_flips and np.array_equal(signs, [-1 if flips[c] else 1 for c in cols])
            knots = rev.mfs_from(x, idx=train)
            theta = mono.fit(features[train], y[train], knots)
            pred["NR-mono"] = mono.design(features[test], knots) @ theta
        else:
            knots = rev.mfs_from(x, idx=idx)
            fire, total = rev.firing(x, knots)
            theta = rev.calibrate(fire, total, y, train, 0.0, seed=42)
            pred[model] = fire[test] @ theta / total[test]
            if idx is None:
                equal = np.array([100 * sum(levels) / 6 for levels in rev.COMBOS])
                pred[model[:2] + "-uncalibrated"] = fire[test] @ equal / total[test]
    return test, pred


def summarize(d, pred, split):
    for name, values in pred.items():
        for target in ["lpips", "niqe", "brisque"]:
            y = -d[target].to_numpy()
            folds = [spearmanr(values[d[split] == i], y[d[split] == i]).statistic for i in range(5)]
            yield dict(
                split=split,
                model=name,
                target=target,
                **{f"f{i}": v for i, v in enumerate(folds)},
                mean=np.mean(folds),
                sd=np.std(folds),
                pooled=spearmanr(values, y).statistic,
            )


def compare_predictions(d, pred=None):
    # Stored rows always use the stored target, even in a raw-input run.
    recorded = d.assign(lpips=paired(d, table("perceptual_metrics")).lpips)
    for name, file, col in [
        ("SVR", "studies/records/lol_svr_predictions", "oof_svr"),
        ("RF", "validation_predictions", "oof_rf"),
        ("Linear", "validation_predictions", "oof_linear"),
        ("NR-free", "nr_fuzzy_oof", "prediction"),
        ("NR-mono", "nr_mono_oof", "prediction"),
    ]:
        archived = paired(d, table(file, True))
        assert np.array_equal(archived.fold, d.input_fold)
        expected = archived[col].to_numpy()
        series = [("archived", expected, recorded)]
        if pred is not None:
            series.append(("refit", pred[name], d))
        for source, values, data in series:
            row = next(summarize(data, {name: values}, "input_fold"))
            within = within_group(values, -data.lpips, data.filename)["mean_srcc"]
            yield dict(
                model=name,
                source=source,
                mean=row["mean"],
                pooled=row["pooled"],
                within=within,
                max_abs=np.max(abs(values - expected)),
                changed_ranks=sum(rankdata(values) != rankdata(expected)),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    route = parser.add_mutually_exclusive_group()
    route.add_argument("--saved-only", action="store_true", help="Summarize archived predictions without fitting")
    route.add_argument(
        "--regenerated", type=Path, help="Directory with fresh classical, NR and perceptual CSVs"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    ref = split_map()
    d = inputs(ref, args.regenerated)
    ref.to_csv(args.out / "folds.csv", index=False)
    if args.saved_only:
        summary = pd.DataFrame(compare_predictions(d))
        summary.to_csv(args.out / "prediction_check.csv", index=False)
        print(summary.to_string(index=False))
        return
    rows, within, checks = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in SPLITS:
            pred = fixed(d)
            for i in range(5):
                a, b = d[d[split] != i], d[d[split] == i]
                shared = len(set(a.rgb_sha256) & set(b.rgb_sha256))
                assert not set(a.filename) & set(b.filename)
                assert split == "input_fold" or not shared
                checks.append(
                    dict(
                        split=split,
                        fold=i,
                        test_inputs=b.filename.nunique(),
                        test_rows=len(b),
                        test_references=b.rgb_sha256.nunique(),
                        shared_references=shared,
                    )
                )
            models = ["NR-free", "NR-train", "baselines", "FR-calibrated", "FR-train"]
            jobs = [(d, split, i, model) for model in models for i in range(5)]
            for test, scores in pool.map(estimate, jobs):
                for name, values in scores.items():
                    if name not in pred:
                        pred[name] = np.full(len(d), np.nan)
                    assert np.isnan(pred[name][test]).all()
                    pred[name][test] = values
                print(split, d[split].iloc[test[0]], list(scores), flush=True)
            assert all(np.isfinite(x).all() for x in pred.values())
            cols = KEY + ["rgb_sha256", *SPLITS, "lpips", "niqe", "brisque"]
            d[cols].assign(**pred).to_csv(args.out / (split + ".csv"), index=False)
            rows.extend(summarize(d, pred, split))
            for name in WITHIN:
                within.append(
                    dict(split=split, model=name, **within_group(pred[name], -d.lpips, d.filename))
                )
            if split == "input_fold":
                pd.DataFrame(compare_predictions(d, pred)).to_csv(
                    args.out / "prediction_check.csv", index=False
                )
    results = pd.DataFrame(rows)
    results.to_csv(args.out / "coefficients.csv", index=False)
    pd.DataFrame(checks).to_csv(args.out / "overlap.csv", index=False)
    pd.DataFrame(within).to_csv(args.out / "within.csv", index=False)
    view = results.pivot(index=["target", "model"], columns="split", values="mean")[list(SPLITS)]
    view["difference"] = view.reference_fold - view.input_fold
    view.to_csv(args.out / "comparison.csv")
    print(view.loc["lpips"].to_string())


if __name__ == "__main__":
    main()
