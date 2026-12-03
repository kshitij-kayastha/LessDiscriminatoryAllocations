"""Does choosing among tied allocations with the Rashomon set lower the TRUE disparity?

Per cohort, all with the best model's probabilities p_1 and utility floor:

  OPT          top-k by p_1
  DP           allocations_parallel._solve_dp on np.rint(model 1's needs)
  MILP-single  solve_milp on model 1's raw needs
  MILP-avg     solve_milp on the mean of the top M models' raw needs
  MILP-robust  solve_milp on all M models' raw needs at once: d >= |m1^s - m0^s|
               for every model s, minimise the worst (LLDAV2 Sec 9.3)
  MILP-single-lowutil  control: model 1's needs again, but with the utility capped
               at what MILP-robust reached, so the two differ only in robustness

Each allocation's disparity is measured on the true needs. Cohorts and models
as in compare_milp_dp.py (uniform group split, lowest-validation-loss models).

    uv run python scripts/compare_robust.py --size 250 --k 25 --iters-per-seed 20 --n-top 5
"""

import argparse
import sys
import time
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_milp_dp import sample_cohorts, true_disparity  # noqa: E402
from run_perturbation_sweep import ALLOCATION_EPS, GROUP_COL, MODEL_CLASS, NEED_COL  # noqa: E402
from run_variability import load_top_models  # noqa: E402
from src.allocations_parallel import _solve_dp  # noqa: E402
from src.allocations_milp import solve_milp  # noqa: E402


def solve_cohort(seed, iteration, cohort, k, n_top, time_limit, solver, tie_tol):
    group = cohort[GROUP_COL].to_numpy()
    need = cohort[NEED_COL].to_numpy(dtype=np.float64)
    groups = [np.flatnonzero(group == g).tolist() for g in (0, 1)]
    p = cohort["p_1"].to_numpy(dtype=np.float64)
    series = pd.Series(p)
    top_k = series.nlargest(k).index.to_list()
    floor = series.loc[top_k].sum().item() - k * ALLOCATION_EPS
    mus = np.vstack([cohort[f"exp_need_m_{j}"].to_numpy(dtype=np.float64) for j in range(1, n_top + 1)])
    rounded = np.rint(mus[0])
    common = {"seed": seed, "iteration": iteration, "k": k, "n_models": n_top,
              "cohort_n0": len(groups[0]), "cohort_n1": len(groups[1])}
    rows = []

    def record(name, selected, seconds, extra=None):
        d, k0, k1 = true_disparity(selected, group, need)
        per_model = [true_disparity(selected, group, mus[s])[0] for s in range(n_top)]
        rows.append({**common, "algorithm": name, "selected": sorted(int(i) for i in selected),
                     "absolute_disparity": d, "disparity_model_1": per_model[0],
                     "disparity_worst_model": max(per_model), "disparity_mean_model": float(np.mean(per_model)),
                     "utility": float(p[selected].sum()), "k_0": k0, "k_1": k1,
                     "seconds": seconds, **(extra or {})})

    record("OPT", top_k, 0.0)
    t0 = time.perf_counter()
    dp_sel, fallback = _solve_dp(groups, p.tolist(), [int(v) for v in rounded], k, floor, top_k)
    record("DP", dp_sel, time.perf_counter() - t0, {"fallback": fallback})
    robust_utility = None
    for name, needs in (("MILP-single", mus[0]), ("MILP-avg", mus.mean(axis=0)), ("MILP-robust", mus)):
        sel, info = solve_milp(groups, p, needs, k, floor, time_limit=time_limit, solver=solver, tie_tol=tie_tol)
        record(name, sel if sel is not None else top_k, info["seconds"],
               {"fallback": sel is None, "status": info["status"], "objective": info["disparity"]})
        if name == "MILP-robust" and sel is not None:
            robust_utility = info["utility"]
    if robust_utility is not None:
        sel, info = solve_milp(groups, p, mus[0], k, floor, time_limit=time_limit, solver=solver,
                               tie_tol=tie_tol, utility_cap=robust_utility + 1e-9)
        record("MILP-single-lowutil", sel if sel is not None else top_k, info["seconds"],
               {"fallback": sel is None, "status": info["status"], "objective": info["disparity"]})
    return rows


def summarise(df):
    piv = df.pivot_table(index=["seed", "iteration"], columns="algorithm",
                         values=["absolute_disparity", "disparity_worst_model", "utility", "seconds"])
    algs = [a for a in ["OPT", "DP", "MILP-single", "MILP-avg", "MILP-robust", "MILP-single-lowutil"]
            if a in piv["utility"].columns]
    lines = [f"cohorts: {len(piv)}   models in the robust/avg objective: {df['n_models'].iloc[0]}", "",
             f"{'':12s} {'true disp':>10s} {'(sd)':>7s} {'worst model':>12s} {'utility':>8s} {'seconds':>8s}"]
    for a in algs:
        lines.append(f"{a:12s} {piv['absolute_disparity'][a].mean():10.3f} {piv['absolute_disparity'][a].std():7.3f} "
                     f"{piv['disparity_worst_model'][a].mean():12.3f} {piv['utility'][a].mean():8.3f} {piv['seconds'][a].mean():8.2f}")
    lines.append("")
    for a in algs[2:]:
        diff = piv["absolute_disparity"][a] - piv["absolute_disparity"]["DP"]
        lines.append(f"{a} minus DP on true needs: mean {diff.mean():+.3f}, better in {(diff < -1e-9).mean():.0%}, "
                     f"worse in {(diff > 1e-9).mean():.0%}")
    for other in ("MILP-avg", "MILP-single-lowutil"):
        if other not in piv["utility"].columns:
            continue
        diff = piv["absolute_disparity"]["MILP-robust"] - piv["absolute_disparity"][other]
        lines.append(f"MILP-robust minus {other}: mean {diff.mean():+.3f}, better in {(diff < -1e-9).mean():.0%}, "
                     f"worse in {(diff > 1e-9).mean():.0%}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=250)
    ap.add_argument("--k", type=int, default=25)
    ap.add_argument("--iters-per-seed", type=int, default=20)
    ap.add_argument("--n-top", type=int, default=5, help="models M in the robust objective")
    ap.add_argument("--n-models", type=int, default=1000)
    ap.add_argument("--need-threshold", type=int, default=1)
    ap.add_argument("--pred-method", default="average")
    ap.add_argument("--time-limit", type=float, default=0.1)
    ap.add_argument("--solver", default="gurobi", choices=["highs", "gurobi"])
    ap.add_argument("--tie-tol", type=float, default=None,
                    help="disparities within this of the minimum count as tied and go to the utility "
                         "stage (default min(1e-4, 1/k^2)); e.g. 0.1 trades worst-case disparity for utility")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--out-dir", default="data/results/milp")
    args = ap.parse_args()

    start = time.time()
    fp = ROOT / ("data/predictions/"
                 f"test_bootstrap_{MODEL_CLASS}_{args.pred_method}_qualified_gagne_{args.need_threshold}.csv")
    frame, _ = load_top_models(fp, args.n_models, args.n_top, round_needs=False)
    race = pd.read_csv(ROOT / "data/obermeyer/obermeyer_data_cleaned.csv", usecols=["person_id", GROUP_COL])
    frame = frame.merge(race, on="person_id", how="left")
    frame[GROUP_COL] = frame[GROUP_COL].fillna(0).astype(int)
    cohorts = sample_cohorts(frame, args.size, args.iters_per_seed)
    print(f"[start] n={args.size} k={args.k} cohorts={len(cohorts)} M={args.n_top} solver={args.solver} "
          f"limit={args.time_limit}s tie_tol={args.tie_tol}", flush=True)

    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=args.n_jobs)(
            delayed(solve_cohort)(seed, it, cohort, args.k, args.n_top, args.time_limit, args.solver, args.tie_tol)
            for seed, it, cohort in cohorts)
    df = pd.DataFrame([row for rows in results for row in rows])
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"size-{args.size}_k-{args.k}_iters-{args.iters_per_seed}_M-{args.n_top}_{args.solver}"
    if args.tie_tol is not None:
        tag += f"_tol-{args.tie_tol:g}"
    df.to_csv(out_dir / f"robust_{tag}.csv", index=False)
    text = summarise(df)
    (out_dir / f"robust_summary_{tag}.txt").write_text(text + "\n")
    print(text)
    print(f"[done] {len(df):,} rows in {(time.time()-start)/60:.1f} min -> {out_dir / f'robust_{tag}.csv'}", flush=True)


if __name__ == "__main__":
    main()
