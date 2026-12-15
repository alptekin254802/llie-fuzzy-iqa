"""Paired bootstrap of held-out LOL scores, resampling entire reference groups."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from threadpoolctl import threadpool_limits
from analysis.significance_tests import COMPARATORS


def main(source, out):
    out.mkdir(parents=True, exist_ok=False)

    def write(file, records):
        pd.DataFrame(records).to_csv(out / file, index=False)

    def read(name):
        return pd.read_csv(source / (name + ".csv"), float_precision="round_trip")

    old, new = [read(k) for k in ["input_fold", "reference_fold"]]
    assert (
        len(old) == 2425
        and old.rgb_sha256.nunique() == 399
        and old.groupby("rgb_sha256").reference_fold.nunique().max() == 1
    )
    assert old.iloc[:, :8].equals(new.iloc[:, :8])
    models = list(old.columns[8:])
    assert "NR-free" in models and set(COMPARATORS).issubset(models)
    anchors = ["lpips", "niqe"]
    # Include observed sample, then the original 2000-draw algorithm applied to reference identities.
    refs, ix = np.unique(old.rgb_sha256, return_inverse=True)
    rng = np.random.default_rng(20261018)
    n = len(refs)
    rngs = rng.integers(n, size=(2000, n))
    counts = np.vstack([np.ones(n), *[np.bincount(a, minlength=n) for a in rngs]])

    def ranker(x):
        # Collapse exact ties, then expand the centered midranks using draw frequencies.
        order = np.argsort(x, kind="stable")
        starts = np.r_[0, 1 + np.where(np.diff(x[order]) != 0)[0]]
        inv = np.empty(len(x), int)
        inv[order] = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(order)]))

        def ranks(w, N):
            f = np.add.reduceat(w[order], starts, axis=0)
            z = f.cumsum(0) - (f + N) * 0.5
            return z[inv]

        return ranks

    def resample(d, mask):
        sel = np.flatnonzero(mask)
        y = -d[anchors].to_numpy()[sel]
        v = np.column_stack([y, d[models].to_numpy()[sel]])
        ranks = [ranker(x) for x in v.T]
        result = []
        for start in range(0, len(counts), 100):
            w = counts[start : start + 100].T[ix[sel]]
            N = w.sum(axis=0)
            assert N.min() > 0

            def norm(q):
                r = q(w, N)
                ss = np.sqrt((w * r * r).sum(0))
                return r / np.where(ss > 0, ss, 1.0)

            t = [norm(q) * w for q in ranks[:2]]
            r = []
            for q in ranks[2:]:
                x = norm(q)
                r.append([(u * x).sum(0) for u in t])
            result.append(np.asarray(r))
        z = np.concatenate(result, axis=2)
        for no in (0, 1, 100, 2000):
            ii = np.repeat(sel, counts[no, ix[sel]].astype(int))
            ar = rankdata(
                np.column_stack([-d[anchors].to_numpy()[ii], d[models].to_numpy()[ii]]), axis=0
            )
            truth = np.corrcoef(ar.T)[2:, :2]
            assert np.max(abs(z[:, :, no] - truth)) < 1e-11
        return z

    def stats(x):
        return dict(value=x[0], lo=np.quantile(x[1:], 0.025), hi=np.quantile(x[1:], 0.975))

    def pval(x):
        return (1 + np.sum(abs(x[1:] - x[0]) >= abs(x[0]))) / 2001

    def cross(s):
        k, h = s
        df = {"input_fold": old, "reference_fold": new}[k]
        v = np.stack([resample(df, df[h].to_numpy() == i) for i in range(5)])
        return (s, v.mean(0))

    def key(k, t="fold_mean"):
        return (k, k) if t == "fold_mean" else (k, "pooled")

    S = {}
    pair = []
    changes = []
    extra = []
    for pair_key in [("input_fold", "input_fold"), ("reference_fold", "reference_fold")]:
        k, m = cross(pair_key)
        S[k] = m
    for k, d in [("input_fold", old), ("reference_fold", new)]:
        S[k, "pooled"] = resample(d, np.ones(len(d), bool))
        for t in ("fold_mean", "pooled"):
            matrix = S[key(k, t)]
            for j, a in enumerate(anchors):
                diffs = []
                for comp in COMPARATORS:
                    xx = matrix[models.index("NR-free"), j] - matrix[models.index(comp), j]
                    diffs.append(
                        dict(split=k, anchor=a, estimand=t, comparator=comp, **stats(xx), p=pval(xx))
                    )
                assert len(diffs) == 8
                last = 0
                for i, u in enumerate(sorted(diffs, key=lambda x: x["p"])):
                    last = max(last, min(1, (8 - i) * u["p"]))
                    u["holm8"] = last
                pair += diffs
                for nm in models:
                    if nm != "NR-free":
                        extra.append(
                            dict(
                                split=k,
                                anchor=a,
                                estimand=t,
                                comparator=nm,
                                **stats(
                                    matrix[models.index("NR-free"), j] - matrix[models.index(nm), j]
                                ),
                            )
                        )
    write("holm.csv", pair)
    write("contrasts.csv", extra)
    for j, a in enumerate(anchors):
        for t in ["fold_mean", "pooled"]:
            for i, nm in enumerate(models):
                z = S[key("input_fold", t)][i, j]
                b = S[key("reference_fold", t)][i, j]
                changes.append(
                    dict(
                        model=nm,
                        target=a,
                        estimand=t,
                        input_fold=z[0],
                        input_lo=stats(z)["lo"],
                        input_hi=stats(z)["hi"],
                        reference_fold=b[0],
                        reference_lo=stats(b)["lo"],
                        reference_hi=stats(b)["hi"],
                        **stats(b - z),
                    )
                )
    write("changes.csv", changes)
    print(
        pd.DataFrame(changes)
        .query("target=='lpips' and estimand=='fold_mean'")
        .round(6)
        .to_string(index=False)
    )

    arith = []
    for nm in models:

        def f(d, k):
            return np.mean([spearmanr(z[nm], -z.lpips).statistic for _, z in d.groupby(k)])

        x = f(old, "input_fold")
        y = f(old, "reference_fold")
        z = f(new, "input_fold")
        w = f(new, "reference_fold")
        arith.append(
            dict(
                model=nm,
                input_fold=x,
                input_fit_reference_summary=y,
                reference_fit_input_summary=z,
                reference_fold=w,
                composition=y - x,
                refitting=w - y,
                change=w - x,
            )
        )
    write("composition.csv", arith)
    grows = []
    for k, d in [("input_fold", old), ("reference_fold", new)]:
        for nm in ["NR-free", "NR-train", "NR-mono", "MethodMean", "RF", "Linear", "SVR"]:
            scores = np.array(
                [
                    spearmanr(z[nm], -z.lpips).statistic if z[nm].nunique() > 1 else 0.0
                    for _, z in d.groupby("filename")
                ]
            )
            group = d.groupby("filename").rgb_sha256.first()
            u = counts[:, np.searchsorted(refs, group)]
            vals = u @ scores / u.sum(1)
            if k == "input_fold":
                S["within", nm] = vals
            grows.append(dict(split=k, model=nm, **stats(vals)))
            if k == "reference_fold":
                grows.append(
                    dict(split="reference_minus_input", model=nm, **stats(vals - S["within", nm]))
                )
    write("within_intervals.csv", grows)
    print("Verified bootstrap midranks against explicit row replication.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True, help="Output from analysis.reference_folds")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        main(args.source, args.out)
