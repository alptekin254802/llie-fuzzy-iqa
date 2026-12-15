"""Compare three and six features for scene-disjoint human-label calibration on RLIE."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import kendalltau, pearsonr, spearmanr

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

F3 = ["entropy", "contrast", "sharpness"]
F6 = ["entropy", "contrast", "sharpness", "brightness", "colorfulness", "noise"]
K_FOLDS, SEED = 5, 42

BASE = Path(__file__).resolve().parent.parent
RECORD = BASE / "results/studies/records/human_scene_folds.csv"


def load_rlie(root: Path) -> pd.DataFrame:
    sc = pd.read_csv(root / "normalized_scores.csv").rename(
        columns={"Image Name": "name", "Score": "mos"})
    sc["scene"] = sc["name"].str.slice(0, 3).astype(int)
    sc["img_path"] = sc["name"].apply(lambda nm: str(root / "enhancement" / nm))
    return sc[["name", "img_path", "scene", "mos"]].reset_index(drop=True)


def all6_from_path(path: str) -> dict:
    from evaluation.nr_features import nr_features
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    rgb8 = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (256, 256), interpolation=cv2.INTER_AREA)
    values = nr_features(rgb8.astype(np.float32) / 255.0)
    return values


def srho(x, y):
    r = spearmanr(x, y)[0]
    return 0.0 if np.isnan(r) else float(r)


def group_kfold(groups, k, seed, order="text"):
    # "001" becomes 1 and then "1". Padded filenames give the wrong order.
    groups = np.asarray(groups).astype(int)
    if order == "text":
        groups = groups.astype(str)
    elif order != "numeric":
        raise ValueError(order)
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(pd.unique(groups)))
    rng.shuffle(uniq)
    for chunk in np.array_split(uniq, k):
        ts = set(chunk.tolist())
        m = np.array([g in ts for g in groups])
        yield np.where(~m)[0], np.where(m)[0]


def _logistic5(x, b1, b2, b3, b4, b5):
    return b1 * (0.5 - 1.0 / (1.0 + np.exp(b2 * (x - b3)))) + b4 * x + b5


def iqa_scores(pred, y):
    pred = np.asarray(pred, float)
    y = np.asarray(y, float)
    s = srho(pred, y)
    k = kendalltau(pred, y)[0]
    try:
        p0 = [y.max() - y.min(), 1.0 / (pred.std() + 1e-6), float(pred.mean()), 0.0, float(y.mean())]
        b, _ = curve_fit(_logistic5, pred, y, p0=p0, maxfev=20000)
        pl = pearsonr(_logistic5(pred, *b), y)[0]
    except Exception:
        pl = pearsonr(pred, y)[0]
    return float(s), float(k), float(pl)


MAKERS = {
    "Linear":       lambda: make_pipeline(StandardScaler(), LinearRegression()),
    "SVR-RBF":      lambda: make_pipeline(StandardScaler(), SVR(C=10.0, gamma="scale")),
    "RandomForest": lambda: RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=1),
}


def assignments(data, order):
    scene = pd.to_numeric(data["scene"], errors="raise")
    if scene.isna().any() or not scene.eq(scene.astype(int)).all():
        raise ValueError("RLIE scenes must be integers")
    scene = scene.astype(int)
    expected = pd.read_csv(RECORD, dtype={"scene": str}).query("dataset == 'rlie'").copy()
    expected["scene"] = expected.scene.astype(int)
    if (len(expected) != 1540 or not expected.name.is_unique or expected.scene.nunique() != 154
            or not expected.groupby("scene").test_fold.nunique().eq(1).all()):
        raise ValueError("Invalid archived RLIE folds")
    if "name" in data:
        lookup = expected.set_index("name").scene
        if not data.name.is_unique or not data.name.map(lookup).equals(scene):
            raise ValueError("Image IDs do not match the archived RLIE scenes")
    counts = scene.value_counts().sort_index()
    if not counts.equals(expected.scene.value_counts().sort_index()) or not counts.eq(10).all():
        raise ValueError("Each of the 154 scenes must have ten outputs")
    fold = np.full(len(scene), -1)
    for i, (tr, te) in enumerate(group_kfold(scene, K_FOLDS, SEED, order)):
        assert not set(scene.iloc[tr]) & set(scene.iloc[te]) and np.all(fold[te] == -1)
        fold[te] = i
    if order == "text":
        recorded = scene.map(expected.drop_duplicates("scene").set_index("scene").test_fold)
        if not np.array_equal(fold, recorded):
            raise ValueError("Reconstructed text folds disagree with the archived assignments")
        fold = recorded.to_numpy()
    assert (fold >= 0).all()
    return pd.DataFrame({"scene": scene, "test_fold": fold})


def run(data, order, out):
    mapping = assignments(data, order)
    mapping.drop_duplicates().sort_values("scene").to_csv(out / "folds.csv", index=False)
    fold = mapping.test_fold.to_numpy()
    prediction = data[["name"]].copy() if "name" in data else pd.DataFrame(index=data.index)
    prediction[["scene", "test_fold"]] = mapping
    y = prediction["mos"] = data["mos"].to_numpy(float)
    rows = []
    for features in [F3, F6]:
        x = data[features].to_numpy(float)
        for name, make in MAKERS.items():
            p = np.full(len(data), np.nan)
            for i in range(K_FOLDS):
                tr, te = fold != i, fold == i
                p[te] = make().fit(x[tr], y[tr]).predict(x[te])
            if not np.isfinite(p).all():
                raise ValueError("Incomplete held-out predictions")
            prediction[f"{name}_{len(features)}"] = p
            s, k, pl = iqa_scores(p, y)
            mean = np.mean([srho(p[fold == i], y[fold == i]) for i in range(K_FOLDS)])
            rows.append(dict(order=order, model=name, feats=len(features), srcc=s,
                             krcc=k, plcc=pl, fold_mean_srcc=mean))
    prediction.to_csv(out / "predictions.csv", index=False)
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "rlie_enriched.csv", index=False)
    print(scores.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--rlie_root", type=Path, help="Extract features from the RLIE images")
    source.add_argument("--cache", type=Path, help="Read a six-feature CSV with scene and mos columns")
    ap.add_argument("--order", choices=["text", "numeric"], default="text")
    ap.add_argument("--out", type=Path, default=Path("rlie_run"), help="New output directory")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cache = args.cache
    if args.rlie_root:
        meta = load_rlie(args.rlie_root)
        features = pd.DataFrame([all6_from_path(p) for p in meta.img_path])
        cache = args.out / "rlie_features6_area256.csv"
        pd.concat([meta.drop(columns="img_path"), features], axis=1).to_csv(cache, index=False)
    # The original analysis read a CSV. Use the same numeric parsing for both routes.
    data = pd.read_csv(cache)
    run(data, args.order, args.out)


if __name__ == "__main__":
    main()
