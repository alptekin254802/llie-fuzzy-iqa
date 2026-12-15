"""Check S22 RLIE BRISQUE-SVR predictions and isolate the effect of the input matrix."""

import argparse
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analysis.rlie_enriched import BASE, MAKERS, assignments, load_rlie
from analysis.studies import human_objectives as h
from analysis.studies.brisque_features import feats
from analysis.studies.common import load_rgb01


def extract(meta):
    for row in meta.itertuples():
        rgb = (load_rgb01(row.img_path, "area256") * 255).astype(np.uint8)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
        yield {"name": row.name, **dict(zip(h.BC, feats(gray)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rlie_root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--historical-features", type=Path, help="Optional original 36-column matrix")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    meta = load_rlie(args.rlie_root)
    fresh = args.out / "brisque_rlie_area256.csv"
    pd.DataFrame(extract(meta)).to_csv(fresh, index=False)
    # The study read scores back from the area256 feature CSV before fitting.
    scores = args.out / "mos.csv"
    meta[["name", "scene", "mos"]].to_csv(scores, index=False)
    direct = meta.set_index("name").mos
    meta = pd.read_csv(scores)
    meta["test_fold"] = assignments(meta, "text").test_fold
    meta["scene"] = meta.scene.astype(str)
    meta = meta.sort_values(["scene", "name"]).reset_index(drop=True)
    scenes = h.scene_index(meta)
    y = meta.mos.to_numpy()
    archive = BASE / "results/studies/records/human_recalibration_rlie_predictions.csv"
    recorded = pd.read_csv(archive, float_precision="round_trip").set_index("name").loc[meta.name]
    raw_y = direct.loc[meta.name].to_numpy()
    print(
        "Score differences after CSV round trip:", np.count_nonzero(raw_y != y), np.max(abs(raw_y - y))
    )
    matrices = {}
    rows = []
    hashes = []
    for source, path in [
        ("stored_predictions", None),
        ("regenerated", fresh),
        ("historical", args.historical_features),
    ]:
        if path is not None:
            data = pd.read_csv(path)
            if not data.name.is_unique or set(data.name) != set(meta.name):
                raise ValueError("Check RLIE filenames in the feature matrix")
            b = matrices[source] = data.set_index("name").loc[meta.name, h.BC].to_numpy()
            assert b.shape == (1540, 36) and np.isfinite(b).all()
            hashes.append(dict(matrix=source, sha256=sha256(path.read_bytes()).hexdigest()))
        elif source == "historical":
            continue
        for score_input in ["feature_csv", "direct"] if path is not None else ["feature_csv"]:
            fit_y = y if score_input == "feature_csv" else raw_y
            for objective in ("global", "within"):
                original = recorded["BRISQUE-SVR " + objective].to_numpy()
                pred = original.astype(float, copy=True)
                if path is not None:
                    pred.fill(np.nan)
                    for i in range(5):
                        tr, te = meta.test_fold.to_numpy() != i, meta.test_fold.to_numpy() == i
                        train, test, target = b[tr], b[te], fit_y[tr]
                        if objective == "within":
                            a = h.scene_index(meta[tr].reset_index(drop=True))
                            z = h.scene_index(meta[te].reset_index(drop=True))
                            train, test, target = (
                                h.demean(train, a),
                                h.demean(test, z),
                                h.demean(target, a),
                            )
                        pred[te] = MAKERS["SVR-RBF"]().fit(train, target).predict(test)
                assert np.isfinite(pred).all()
                rows.append(
                    dict(
                        source=source,
                        score_input=score_input,
                        objective=objective,
                        pooled=spearmanr(pred, y).statistic,
                        within=h.within_srcc(pred, y, scenes),
                        max_prediction_gap=max(abs(pred - original)),
                    )
                )
    if "historical" in matrices:
        diff = np.abs(matrices["historical"] - matrices["regenerated"])
        hashes[-1].update(
            rows_differing_above_1e_9=int(np.sum(diff.max(axis=1) > 1e-9)), max_feature_gap=diff.max()
        )
    pd.DataFrame(hashes).to_csv(args.out / "features.csv", index=False)
    report = pd.DataFrame(rows)
    report.to_csv(args.out / "s22.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
