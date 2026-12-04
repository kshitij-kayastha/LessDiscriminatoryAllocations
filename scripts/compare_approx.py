"""Kshitij's approximation algorithm vs the DP and the MILP on real cohorts.

For every cohort and model (its own probabilities, utility floor and raw
predicted needs):

  OPT          top-k by p
  DP           _solve_dp on np.rint(predicted need)
  MILP         solve_milp on the raw predicted needs (Gurobi, per-split time
               limit): the exact optimum on the given needs, the yardstick
  Approx       solve_approx as written (input order, higher-p final pair)
  Approx-need  fractional weights taken in order of need
  Approx-plus  need order and the final pair chosen by disparity

Each allocation is scored on the given (predicted) needs, where the MILP is
optimal, and on the true needs. Cohorts and models as in compare_milp_dp.py.

    uv run python scripts/compare_approx.py --size 250 --k 25 --iters-per-seed 20 --n-top 5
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
from src.allocations_approx import solve_approx  # noqa: E402

VARIANTS = (("Approx", "input", "probability"),
            ("Approx-need", "need", "probability"),
            ("Approx-plus", "need", "disparity"))
ALGS = ["OPT", "DP", "MILP"] + [v[0] for v in VARIANTS]


def solve_cohort(seed, iteration, cohort, k, n_top, time_limit, solver):
    group = cohort[GROUP_COL].to_numpy()
    need = cohort[NEED_COL].to_numpy(dtype=np.float64)
    groups = [np.flatnonzero(group == g).tolist() for g in (0, 1)]
    rows = []
    for j in range(1, n_top + 1):
        p = cohort[f"p_{j}"].to_numpy(dtype=np.float64)
        series = pd.Series(p)
        top_k = series.nlargest(k).index.to_list()
        floor = series.loc[top_k].sum().item() - k * ALLOCATION_EPS
        raw = cohort[f"exp_need_m_{j}"].to_numpy(dtype=np.float64)
        common = {"seed": seed, "iteration": iteration, "model": j, "k": k,
                  "cohort_n0": len(groups[0]), "cohort_n1": len(groups[1]),
                  "need_range": float(raw.max() - raw.min())}

        def record(name, selected, seconds, extra=None):
            d_true, k0, k1 = true_disparity(selected, group, need)
            d_given, _, _ = true_disparity(selected, group, raw)
            rows.append({**common, "algorithm": name, "selected": sorted(int(i) for i in selected),
                         "absolute_disparity": d_true, "disparity_given": d_given,
                         "utility": float(p[selected].sum()), "k_0": k0, "k_1": k1,
                         "seconds": seconds, **(extra or {})})

        record("OPT", top_k, 0.0)
        t0 = time.perf_counter()
        dp_sel, fallback = _solve_dp(groups, p.tolist(), [int(v) for v in np.rint(raw)], k, floor, top_k)
        record("DP", dp_sel, time.perf_counter() - t0, {"fallback": fallback})
        sel, info = solve_milp(groups, p, raw, k, floor, time_limit=time_limit, solver=solver)
        record("MILP", sel if sel is not None else top_k, info["seconds"],
               {"fallback": sel is None, "status": info["status"]})
        for name, order, final in VARIANTS:
            sel, info = solve_approx(groups, p, raw, k, floor, order=order, final=final)
            record(name, sel if sel is not None else top_k, info["seconds"],
                   {"fallback": sel is None, "certificate": info["certificate"],
                    "n_fractional": info.get("n_fractional"), "rounding_steps": info.get("rounding_steps"),
                    "final_pair": info.get("final_pair"), "split": info.get("split")})
    return rows


def summarise(df):
    piv = df.pivot_table(index=["seed", "iteration", "model"], columns="algorithm",
                         values=["absolute_disparity", "disparity_given", "utility", "seconds"])
    algs = [a for a in ALGS if a in piv["utility"].columns]
    lines = [f"cohort-model pairs: {len(piv)}", "",
             f"{'':12s} {'given disp':>10s} {'true disp':>10s} {'(sd)':>7s} {'utility':>8s} {'seconds':>8s}"]
    for a in algs:
        lines.append(f"{a:12s} {piv['disparity_given'][a].mean():10.4f} {piv['absolute_disparity'][a].mean():10.3f} "
                     f"{piv['absolute_disparity'][a].std():7.3f} {piv['utility'][a].mean():8.3f} {piv['seconds'][a].mean():8.3f}")
    lines.append("")
    for a in algs[3:]:
        gap = piv["disparity_given"][a] - piv["disparity_given"]["MILP"]
        lines.append(f"{a} minus MILP on the GIVEN needs: mean {gap.mean():+.4f}, median {gap.median():.4f}, "
                     f"max {gap.max():.4f}, within 1e-4 of the MILP in {(gap <= 1e-4).mean():.0%}")
    sub = df[df["algorithm"] == "Approx"]
    if "final_pair" in sub:
        lines.append(f"Approx: winning split ended with a final pair in {sub['final_pair'].mean():.0%} of pairs; "
                     f"fractional weights at the LP vertex: mean {sub['n_fractional'].mean():.1f}, max {sub['n_fractional'].max()}")
        gap = (sub["disparity_given"] - sub["certificate"])
        lines.append(f"Approx: certificate L mean {sub['certificate'].mean():.4f}; given disparity minus L mean {gap.mean():.4f}")
    lines.append("")
    for a in algs[2:]:
        diff = piv["absolute_disparity"][a] - piv["absolute_disparity"]["DP"]
        lines.append(f"{a} minus DP on TRUE needs: mean {diff.mean():+.3f}, better in {(diff < -1e-9).mean():.0%}, "
                     f"worse in {(diff > 1e-9).mean():.0%}")
    for a in algs[3:]:
        diff = piv["absolute_disparity"][a] - piv["absolute_disparity"]["MILP"]
        lines.append(f"{a} minus MILP on TRUE needs: mean {diff.mean():+.3f}, better in {(diff < -1e-9).mean():.0%}, "
                     f"worse in {(diff > 1e-9).mean():.0%}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=250)
    ap.add_argument("--k", type=int, default=25)
    ap.add_argument("--iters-per-seed", type=int, default=20)
    ap.add_argument("--n-top", type=int, default=5)
    ap.add_argument("--n-models", type=int, default=1000)
    ap.add_argument("--need-threshold", type=int, default=1)
    ap.add_argument("--pred-method", default="average")
    ap.add_argument("--time-limit", type=float, default=0.1)
    ap.add_argument("--solver", default="gurobi", choices=["highs", "gurobi"])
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
    print(f"[start] n={args.size} k={args.k} cohorts={len(cohorts)} models={args.n_top} solver={args.solver} "
          f"limit={args.time_limit}s", flush=True)

    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=args.n_jobs)(
            delayed(solve_cohort)(seed, it, cohort, args.k, args.n_top, args.time_limit, args.solver)
            for seed, it, cohort in cohorts)
    df = pd.DataFrame([row for rows in results for row in rows])
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"size-{args.size}_k-{args.k}_iters-{args.iters_per_seed}_models-{args.n_top}_{args.solver}"
    df.to_csv(out_dir / f"approx_{tag}.csv", index=False)
    text = summarise(df)
    (out_dir / f"approx_summary_{tag}.txt").write_text(text + "\n")
    print(text)
    print(f"[done] {len(df):,} rows in {(time.time()-start)/60:.1f} min -> {out_dir / f'approx_{tag}.csv'}", flush=True)


if __name__ == "__main__":
    main()
