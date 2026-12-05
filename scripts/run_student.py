"""Approximation vs DP on the UCI student performance data (Portuguese).

data/student/student-por_cleaned.csv, as shared by Kshitij on 4 Dec: 649
students, group = sex, need = true_need (an integer 1..20; it is 20 minus the
final grade G3, so a failing student has need >= 11, which is Kshitij's
binary_need column; that column is dropped and recomputed from the threshold).
The qualification probability is P(true_need >= threshold) and the need
handed to the allocation is the expected true_need; both come from a
multinomial logistic regression on the student features. G1 and G2 (earlier
grades) are excluded unless --include-grades; sex is excluded unless
--include-group.

Design, since the data set is small: cross-fitting. For each of `cohorts`
draws, a cohort of n students is sampled without replacement, `models`
bootstrap multinomial logistic regressions are fit on the OTHER students, and
every model predicts for the cohort. Per cohort the same rows as
run_synthetic.solve_cohort are recorded, with the realised need standing in
for the (unknown) expected need in the truth rows: so "DP on h", "DP-mu" and
both truth approximations are all hindsight allocations on the realised
need, and "OPT (true p)" is top-k on the realised 0/1 qualification with
ties broken by position. The prediction rows are the real comparison.

    uv run python scripts/run_student.py --n 200 --k 20 --cohorts 200 --models 100
"""

import argparse
import sys
import time
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_synthetic import solve_cohort, summarise  # noqa: E402

DATA = ROOT / "data" / "student" / "student-por_cleaned.csv"
DROP = ("person_id", "sex", "binary_need", "true_need")
GRADES = ("G1", "G2")
LEVELS = np.arange(0, 21)


def load(include_grades):
    df = pd.read_csv(DATA)
    features = [c for c in df.columns if c not in DROP and (include_grades or c not in GRADES)]
    return df, features


def fit_predict(X_train, y_train, g_train, X_test, g_test, models, threshold, include_group, C, rng):
    """Bootstrap multinomial logistic regressions -> P(h >= threshold), E[h] for the test rows."""
    if include_group:
        X_train = np.column_stack([X_train, g_train])
        X_test = np.column_stack([X_test, g_test])
    P, MU = [], []
    while len(P) < models:
        idx = rng.integers(0, len(y_train), len(y_train))
        yb = y_train[idx]
        if len(np.unique(yb)) < 2:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        clf.fit(X_train[idx], yb)
        proba = np.zeros((len(X_test), len(LEVELS)))
        proba[:, np.searchsorted(LEVELS, clf.classes_)] = clf.predict_proba(X_test)
        P.append(proba[:, LEVELS >= threshold].sum(axis=1))
        MU.append(proba @ LEVELS)
    return np.vstack(P), np.vstack(MU)


def one_cohort(c, df, features, n, k, models, threshold, include_group, C, lp_solver, seed):
    rng = np.random.default_rng(seed)
    cohort_idx = np.sort(rng.choice(len(df), n, replace=False))
    mask = np.zeros(len(df), bool); mask[cohort_idx] = True
    X = df[features].to_numpy(float); y = df["true_need"].to_numpy(int); g = df["sex"].to_numpy(int)
    P, MU = fit_predict(X[~mask], y[~mask], g[~mask], X[mask], g[mask], models, threshold, include_group, C, rng)
    h = y[mask]
    cohort = pd.DataFrame({"person_id": df["person_id"].to_numpy()[mask], "group": g[mask],
                           "expected_need": h.astype(float), "true_need": h, "p_true": (h >= threshold).astype(float)})
    rows, mult = solve_cohort(c, cohort, P, MU, k, models, lp_solver, qualified=h >= threshold)
    rmse_h = float(np.sqrt(np.mean((MU - h) ** 2)))
    for r in rows:
        r["qualified_rate_0"] = float((h[g[mask] == 0] >= threshold).mean())
        r["qualified_rate_1"] = float((h[g[mask] == 1] >= threshold).mean())
    return rows, mult, rmse_h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--cohorts", type=int, default=200)
    ap.add_argument("--models", type=int, default=100)
    ap.add_argument("--threshold", type=int, default=11, help="qualified: true_need >= threshold (11 = failing)")
    ap.add_argument("--include-group", action="store_true")
    ap.add_argument("--include-grades", action="store_true", help="keep G1 and G2 as features")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--lp-solver", default="highs", choices=["highs", "gurobi"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--out-dir", default="data/results/student")
    args = ap.parse_args()

    start = time.time()
    df, features = load(args.include_grades)
    tag = f"student_thr-{args.threshold}{'_withgroup' if args.include_group else ''}{'_withgrades' if args.include_grades else ''}" \
          f"_C-{args.C:g}_n-{args.n}_k-{args.k}_cohorts-{args.cohorts}_models-{args.models}"
    print(f"[start] {tag}: {len(df)} students, {len(features)} features, group 1 share {df['sex'].mean():.2f}, "
          f"qualified rate {(df['true_need'] >= args.threshold).mean():.3f}", flush=True)
    seeds = np.random.SeedSequence(args.seed).generate_state(args.cohorts)
    jobs = [delayed(one_cohort)(c, df, features, args.n, args.k, args.models, args.threshold, args.include_group,
                                args.C, args.lp_solver, int(seeds[c])) for c in range(args.cohorts)]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=args.n_jobs)(jobs)
    rows = pd.DataFrame([r for rs, _, _ in results for r in rs])
    mult = pd.DataFrame([m for _, ms, _ in results for m in ms])
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out_dir / f"{tag}.csv", index=False)
    mult.to_csv(out_dir / f"multiplicity_{tag}.csv", index=False)
    text = summarise(rows, mult)
    text += f"\n\nprediction RMSE vs realised need (all cohort rows): {np.mean([r for _, _, r in results]):.3f}"
    text += f"\nqualified rate in cohorts: group 0 {rows['qualified_rate_0'].mean():.3f}, group 1 {rows['qualified_rate_1'].mean():.3f}"
    (out_dir / f"summary_{tag}.txt").write_text(text + "\n")
    print(text)
    print(f"[done] {len(rows):,} rows in {(time.time()-start)/60:.1f} min -> {out_dir / f'{tag}.csv'}", flush=True)


if __name__ == "__main__":
    main()
