"""S20 panel B and a separate whole-reference calibration sensitivity analysis."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from threadpoolctl import threadpool_limits

from analysis import reference_free_fuzzy as ref
from analysis.studies.targeted_overlap import DATA, FEATURES, ROOT
from evaluation.frozen_scorer import FrozenScorer


def references():
    prior = pd.read_csv(ROOT / "results/studies/parameter_selection/confirmation/prior_references.csv")
    prior = prior.loc[prior.collection == "LOL485"]
    ids = prior.id.str.removeprefix("LOL/")
    assert ids.is_unique and prior.rgb_sha256.str.fullmatch("[a-f0-9]{64}").all()
    return dict(zip(ids, prior.rgb_sha256))


def subsets(groups, targets):
    sizes = Counter(groups.values())
    quota = Counter(sizes[h] for h in targets)
    bins = {s: sorted(h for h in sizes if sizes[h] == s) for s in sorted(set(sizes.values()))}
    for seed in range(1, 21):
        rng = np.random.default_rng(seed)
        selected = set()
        for size, pool in bins.items():
            # Draw even when every group in the stratum must be removed.
            selected.update(rng.choice(pool, size=quota[size], replace=False).tolist())
        assert Counter(sizes[h] for h in selected) == quota
        yield seed, selected


def scores(train, square, groups, separate):
    y = -train.lpips.to_numpy()
    x = ref.orient(train, FEATURES, y)
    fire, total = ref.build_firing(x)
    theta = ref.calibrate(fire, total, y, np.arange(len(train)), 0.0)
    params = dict(
        signs={f: bool(spearmanr(train[f], y).statistic < 0) for f in FEATURES},
        mfs=[ref.mfset(a) for a in x],
        theta=theta.tolist(),
        t_norm="minimum",
        feature_order=FEATURES,
        training_scenes=int(train.filename.nunique()),
        training_images=len(train),
        target="-LPIPS (raw)",
        epsilon=1e-9,
        optimizer_seed=42,
    )
    pred = FrozenScorer(params).predict(square[FEATURES].to_numpy())
    mos = square.mos.to_numpy()
    a, b = [rankdata(v[groups], axis=1) for v in (pred, mos)]
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    within = np.divide((a * b).sum(axis=1), den, where=den > 0, out=np.zeros_like(den))
    metrics = {}
    for key, mask in [("all_290", np.ones(len(mos), bool)), ("nonshared_59", separate)]:
        valid = mask[groups[:, 0]] & (np.ptp(mos[groups], axis=1) > 0)
        metrics[key + "_pooled_srcc"] = ref.rho(pred[mask], mos[mask])
        metrics[key + "_within_scene_srcc"] = float(within[valid].mean())
    return metrics, params, pred


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    assert (ref.DE_POPSIZE, ref.DE_MAXITER, ref.SEED, ref.DE_WORKERS) == (8, 40, 42, 1)
    nf, pc, fz = [
        pd.read_csv(ROOT / "results" / n)
        for n in ("nr_features.csv", "perceptual_metrics.csv", "fuzzy_enhancement_results.csv")
    ]
    keys = ["filename", "method"]
    lol = nf.merge(pc[keys + ["lpips", "niqe", "brisque"]], on=keys, validate="1:1")
    lol = lol.merge(fz[keys + ["psnr", "ssim", "fuzzy_score"]], on=keys, validate="1:1")
    square = pd.read_csv(DATA / "squarelol_features.csv", dtype={"scene": str})
    matches = pd.read_csv(ROOT / "results/studies/records/squarelol_lol_scene_matches.csv")
    shared = matches.loc[matches.shared_source.eq(True)]
    best = set(shared.best_our485)
    hashes = references()
    targets = {hashes[name] for name in best}
    files = sorted(hashes)
    assert set(files) == set(lol.filename) and len(files) == 485 and len(lol.dropna()) == 2425
    assert lol.groupby("filename").size().eq(5).all() and len(shared) == len(best) == 231
    assert matches.squarelol.is_unique and set(square.scene) == set(matches.squarelol)
    separate = ~square.scene.isin(shared.squarelol).to_numpy()
    groups = np.array(list(square.groupby("scene", sort=True).indices.values()))
    assert groups.shape == (290, 10) and separate.sum() == 590 and square.name.is_unique
    sizes = Counter(hashes.values())
    bins = Counter(sizes.values())
    quota = Counter(sizes[h] for h in targets)
    strata = [
        dict(inputs_per_group=s, available=bins[s], remove=quota[s], forced=quota[s] == bins[s])
        for s in sorted(bins)
    ]
    print(strata, flush=True)
    pd.DataFrame(strata).to_csv(out / "strata.csv", index=False)
    rows, summaries, memberships = [], [], []
    predictions = square[["name", "scene", "mos"]].assign(nonshared_59=separate)
    models = {}

    def fit(mode, removed, seed=0):
        label = mode if not seed else f"{mode}_{seed:02d}"
        retained = sorted(set(files) - removed)
        kept = {hashes[name] for name in retained}
        digest = sha256(("\n".join(retained) + "\n").encode()).hexdigest()
        train = lol.loc[lol.filename.isin(retained)].reset_index(drop=True)
        assert len(train) == 5 * len(retained)
        if mode.startswith("whole"):
            assert len(removed) == 304 and len(sizes) - len(kept) == 231
            assert all(hashes[name] not in kept for name in removed)
            if not seed:
                assert not kept & targets and best <= removed
        metrics, models[label], predictions[label] = scores(train, square, groups, separate)
        row = dict(
            run=label,
            subset_seed=seed or None,
            optimizer_seed=42,
            removed_inputs=len(removed),
            removed_groups=len(sizes) - len(kept),
            training_inputs=len(retained),
            training_outputs=len(train),
            retained_target_groups=len(kept & targets),
            retained_best_inputs=len(best & set(retained)),
            subset_sha256=digest,
            **metrics,
        )
        rows.append(row)
        memberships.extend(
            (label, name, hashes[name], name in best, hashes[name] in targets)
            for name in sorted(removed)
        )
        print(label, metrics, flush=True)
        return metrics

    def expand(selected):
        return {name for name in files if hashes[name] in selected}

    def compare(design, target, controls):
        for key, value in target.items():
            vals = [row[key] for row in controls]
            rec = dict(
                design=design,
                metric=key,
                targeted=value,
                random_min=min(vals),
                random_mean=float(np.mean(vals)),
                random_max=max(vals),
                inside=min(vals) <= value <= max(vals),
            )
            summaries.append(rec)
            print(rec, flush=True)
        pd.DataFrame(summaries).to_csv(out / "comparison.csv", index=False)
        pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)
        pd.DataFrame(
            memberships, columns=["run", "removed_filename", "rgb_sha256", "best_match", "target_group"]
        ).to_csv(out / "removed.csv", index=False)

    whole = fit("whole_target", expand(targets))
    compare(
        "whole", whole, [fit("whole_random", expand(h), seed) for seed, h in subsets(hashes, targets)]
    )
    fit("full", set())
    original = fit("input_target", best)
    compare(
        "input",
        original,
        [
            fit("input_random", set(np.random.default_rng(s).choice(files, len(best), replace=False)), s)
            for s in range(1, 21)
        ],
    )
    predictions.to_csv(out / "predictions.csv", index=False)
    (out / "models.json").write_text(json.dumps(models, allow_nan=False) + "\n", encoding="utf-8")
    actual = pd.DataFrame(rows).set_index("run")
    refrows = pd.read_csv(DATA / "random_subsets.csv")
    random = actual.loc[[f"input_random_{s:02d}" for s in refrows.subset_seed]]
    assert random.subset_sha256.tolist() == refrows.subset_sha256.tolist()
    errors = [np.max(np.abs(random[k].to_numpy() - refrows[k].to_numpy())) for k in whole]
    for r in pd.read_csv(DATA / "results.csv").itertuples():
        label = {"lol485": "full", "lol254_no_shared": "input_target"}[r.model]
        for metric in ("pooled_srcc", "within_scene_srcc"):
            errors.append(abs(actual.at[label, r.square_subset + "_" + metric] - getattr(r, metric)))
    print("Maximum absolute SRCC difference vs S20 archive:", max(errors))
    assert max(errors) < 1e-12


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args().out)
