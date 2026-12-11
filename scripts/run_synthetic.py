"""Approximation vs DP on synthetic populations, truth vs predictions.

One setting (src/synthetic.Setting) per run. A training sample is drawn, M
bootstrap logistic regressions are fit, and `cohorts` cohorts of n people are
drawn from a separate pool. Per cohort:

  truth    with the TRUE p: OPT; DP on the realised integer need h (the
           hindsight oracle) and Approx-h on the same h (like for like);
           DP-mu on rint(mu) and Approx on the true expected need mu, which
           may be fractional (the conditional-mean oracles)
  model j  OPT_j, DP on rint(mu_j) and Approx on mu_j, with model j's own
           p_j and utility floor, for j = 1..eval_models

For binary rules the O(n log n) zero-tolerance allocator of LLDAV2
Proposition 2 (src/allocations_binary) runs as well: Binary0 on the raw
probabilities (no ties, so it returns OPT) and Binary0-r2 on probabilities
rounded to 0.01 (ties, so it can move the split). For count rules DP-x10 runs
the DP on rint(10 mu): with few need levels (0/1/2) rint(mu) loses most of the
information in the expected need and the plain DP cannot beat OPT. Noise knobs --feature-noise
and --label-noise, model-generation methods --model-method (see src/synthetic).

If Kshitij's approximation raises on a split (HiGHS returned an unknown
status on one of the group_shift runs), the pair falls back to our
src/allocations_approx and is flagged fallback_impl.

Every allocation is scored on the realised true needs h. Multiplicity across
the M model allocations (pairwise difference, systemic exclusion, ...) comes
from Kshitij's metrics.cohort_metrics, separately for the DP and the
approximation. Algorithms: Kshitij's src/kk code (dp, approximate), ours only
as the top-k helper.

    uv run python scripts/run_synthetic.py --rule linear --n 250 --k 25 --cohorts 100 --models 100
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

from src.synthetic import MODEL_METHODS, RULES, Setting, fit_models, generate, observe, predict_needs  # noqa: E402
from src.allocations_binary import binary_zero_tolerance  # noqa: E402
from src.allocations_approx import solve_approx  # noqa: E402
from src.kk.allocations import DPResult, dp as kk_dp, top_k as kk_top_k  # noqa: E402
from src.kk.approximation import approximate as kk_approximate  # noqa: E402
from src.kk.metrics import cohort_metrics, disparity  # noqa: E402

EPS = 0.1


def approximate(ids, group, needs, p, k, lp_solver):
    """Kshitij's approximation; ours if his LP raises. Returns (result, used_fallback)."""
    try:
        return kk_approximate(ids, group, needs, p, k=k, epsilon=EPS, lp_solver=lp_solver), False
    except RuntimeError:
        groups = [np.flatnonzero(group == g).tolist() for g in (0, 1)]
        top = np.argsort(-p, kind="stable")[:k]
        floor = float(p[top].sum() - k * EPS)
        sel, info = solve_approx(groups, p, needs, k, floor)
        if sel is None:
            return DPResult("infeasible", None, "fallback", floor), True
        return DPResult("feasible", tuple(sel), "fallback", floor, info["utility"], info["disparity"]), True


def _row(common, name, model, result, group, h, mu_given, p):
    sel = None if result.selected is None else list(result.selected)
    d_true = disparity(h, group, sel)
    counts = [int(np.sum(group[sel] == g)) for g in (0, 1)] if sel is not None else [None, None]
    return {**common, "algorithm": name, "model": model, "status": result.status,
            "selected": None if sel is None else sorted(sel),
            "absolute_disparity": d_true, "disparity_given": disparity(mu_given, group, sel),
            "utility": float(result.utility) if result.utility is not None else np.nan,
            "k_0": counts[0], "k_1": counts[1]}


SCALE = 10   # DP-x10: the DP on rint(SCALE * mu), a finer integer grid than rint(mu) for few-level needs


def solve_cohort(cohort_id, cohort, P, MU, k, eval_models, lp_solver, qualified=None, binary=False, scaled=False):
    """cohort: DataFrame; P, MU: (M, n) predictions for its rows; qualified: bool mask
    for the multiplicity metrics (default: realised need >= 1)."""
    ids = cohort["person_id"].to_numpy()
    group = cohort["group"].to_numpy()
    h = cohort["true_need"].to_numpy(int)
    mu_true = cohort["expected_need"].to_numpy(float)
    p_true = cohort["p_true"].to_numpy(float)
    n = len(cohort)
    common = {"cohort": cohort_id, "n": n, "k": k, "n_0": int((group == 0).sum()), "n_1": int((group == 1).sum()),
              "need_rate_0": float(h[group == 0].mean()), "need_rate_1": float(h[group == 1].mean())}
    rows = []

    def record(name, model, result, mu_given, p, seconds, extra):
        rows.append({**_row(common, name, model, result, group, h, mu_given, p), "seconds": seconds, **extra})

    def run(model, p, mu_given, needs_int, extra, truth=False):
        t0 = time.perf_counter()
        opt = kk_top_k(ids, group, needs_int, p, k=k, epsilon=EPS)
        record("OPT", model, opt, mu_given, p, time.perf_counter() - t0, extra)
        t0 = time.perf_counter()
        res = kk_dp(ids, group, needs_int, p, k=k, epsilon=EPS)
        record("DP", model, res, mu_given, p, time.perf_counter() - t0, extra)
        t0 = time.perf_counter()
        res, fb = approximate(ids, group, mu_given, p, k, lp_solver)
        record("Approx", model, res, mu_given, p, time.perf_counter() - t0, {**extra, "fallback_impl": fb})
        if scaled:   # the DP on a finer integer grid of the same expected need
            t0 = time.perf_counter()
            res = kk_dp(ids, group, np.rint(SCALE * mu_given).astype(int), p, k=k, epsilon=EPS)
            record("DP-x10", model, res, mu_given, p, time.perf_counter() - t0, extra)
        if binary:   # LLDAV2 Proposition 2: epsilon = 0, mu = p
            t0 = time.perf_counter()
            res = binary_zero_tolerance(ids, group, p, k=k)
            record("Binary0", model, res, mu_given, p, time.perf_counter() - t0, extra)
            t0 = time.perf_counter()
            res = binary_zero_tolerance(ids, group, p, k=k, decimals=2)
            record("Binary0-r2", model, res, mu_given, p, time.perf_counter() - t0, extra)
        if truth:   # like for like: both on the realised need, both on the rounded expectation
            t0 = time.perf_counter()
            res, fb = approximate(ids, group, needs_int.astype(float), p, k, lp_solver)
            record("Approx-h", model, res, mu_given, p, time.perf_counter() - t0, {**extra, "fallback_impl": fb})
            t0 = time.perf_counter()
            res = kk_dp(ids, group, np.rint(mu_given).astype(int), p, k=k, epsilon=EPS)
            record("DP-mu", model, res, mu_given, p, time.perf_counter() - t0, extra)
        back = (2 if truth else 0) + (2 if binary else 0) + (1 if scaled else 0)
        return rows[-2 - back], rows[-1 - back]

    run(0, p_true, mu_true, h, {"rmse_expected": 0.0, "rmse_realised": float(np.sqrt(np.mean((mu_true - h) ** 2)))}, truth=True)
    dp_sets, ap_sets = [], []
    for j in range(min(eval_models, len(P))):
        mu_j = MU[j]
        dp_row, ap_row = run(j + 1, P[j], mu_j, np.rint(mu_j).astype(int),
                             {"rmse_expected": float(np.sqrt(np.mean((mu_j - mu_true) ** 2))),
                              "rmse_realised": float(np.sqrt(np.mean((mu_j - h) ** 2)))})
        if dp_row["selected"] is not None:
            dp_sets.append(dp_row["selected"])
        if ap_row["selected"] is not None:
            ap_sets.append(ap_row["selected"])
    multiplicity = []
    for name, sets in (("DP", dp_sets), ("Approx", ap_sets)):
        m = cohort_metrics(sets, list(range(n)), (h >= 1) if qualified is None else np.asarray(qualified, bool))
        multiplicity.append({**common, "algorithm": name, **m})
    return rows, multiplicity


def summarise(df, mult):
    truth = df[df["model"] == 0].pivot_table(index="cohort", columns="algorithm", values=["absolute_disparity", "utility", "seconds"])
    pred = df[df["model"] > 0].pivot_table(index=["cohort", "model"], columns="algorithm",
                                           values=["absolute_disparity", "disparity_given", "utility", "seconds"])
    lines = [f"cohorts: {df['cohort'].nunique()}   models per cohort: {df['model'].max()}   n={df['n'].iloc[0]} k={df['k'].iloc[0]}",
             f"need rate: group 0 {df['need_rate_0'].mean():.2f}, group 1 {df['need_rate_1'].mean():.2f}; "
             f"prediction RMSE vs expected need {df.loc[df['model'] > 0, 'rmse_expected'].mean():.3f}, vs realised {df.loc[df['model'] > 0, 'rmse_realised'].mean():.3f}",
             "", f"{'':40s} {'true disp':>10s} {'(sd)':>7s} {'utility':>8s} {'seconds':>8s}"]
    truth_rows = (("OPT", "OPT (true p)"), ("DP", "DP on realised need h"), ("Approx-h", "Approx on realised need h"),
                  ("DP-mu", "DP on rint(expected need)"), ("Approx", "Approx on expected need mu"))
    for a, label in truth_rows:
        lines.append(f"{label:40s} {truth['absolute_disparity'][a].mean():10.3f} {truth['absolute_disparity'][a].std():7.3f} "
                     f"{truth['utility'][a].mean():8.3f} {truth['seconds'][a].mean():8.3f}")
    extra = [("Binary0", "Binary0 (eps=0) on predicted p"), ("Binary0-r2", "Binary0 on p rounded to 0.01"),
             ("DP-x10", "DP on rint(10 x predicted need)")]
    for a, label in [x for x in extra if x[0] in truth["absolute_disparity"]]:
        lines.append(f"{label.replace('predicted', 'true'):40s} {truth['absolute_disparity'][a].mean():10.3f} {truth['absolute_disparity'][a].std():7.3f} "
                     f"{truth['utility'][a].mean():8.3f} {truth['seconds'][a].mean():8.3f}")
    for a, label in [("OPT", "OPT (predicted p)"), ("DP", "DP on rint(predicted need)"), ("Approx", "Approx on predicted need")] + \
            [x for x in extra if x[0] in pred["absolute_disparity"]]:
        lines.append(f"{label:40s} {pred['absolute_disparity'][a].mean():10.3f} {pred['absolute_disparity'][a].std():7.3f} "
                     f"{pred['utility'][a].mean():8.3f} {pred['seconds'][a].mean():8.3f}")
    lines.append("")
    d = truth["absolute_disparity"]["Approx-h"] - truth["absolute_disparity"]["DP"]
    lines.append(f"truth, same input h: Approx minus DP: mean {d.mean():+.3f}, worse in {(d > 1e-9).mean():.0%}, equal in {(d.abs() <= 1e-9).mean():.0%}")
    d = truth["absolute_disparity"]["Approx"] - truth["absolute_disparity"]["DP-mu"]
    lines.append(f"truth, expected need: Approx(mu) minus DP(rint mu): mean {d.mean():+.3f}, better in {(d < -1e-9).mean():.0%}, worse in {(d > 1e-9).mean():.0%}")
    g = pred["disparity_given"]["Approx"] - pred["disparity_given"]["DP"]
    lines.append(f"predictions, scored on the predicted need: Approx(raw) minus DP(rounded): mean {g.mean():+.4f}, Approx better in {(g < -1e-9).mean():.0%}, worse in {(g > 1e-9).mean():.0%}")
    d = pred["absolute_disparity"]["Approx"] - pred["absolute_disparity"]["DP"]
    lines.append(f"predictions, scored on TRUE need: Approx minus DP: mean {d.mean():+.3f}, better in {(d < -1e-9).mean():.0%}, worse in {(d > 1e-9).mean():.0%}")
    if "Binary0-r2" in pred["absolute_disparity"]:
        d = pred["absolute_disparity"]["Binary0-r2"] - pred["absolute_disparity"]["OPT"]
        lines.append(f"predictions, scored on TRUE need: Binary0-r2 minus OPT: mean {d.mean():+.3f}, better in {(d < -1e-9).mean():.0%}, worse in {(d > 1e-9).mean():.0%}")
        d = pred["absolute_disparity"]["Binary0"] - pred["absolute_disparity"]["OPT"]
        lines.append(f"predictions: Binary0 (no rounding) differs from OPT in {(d.abs() > 1e-9).mean():.0%} of allocations (ties in p)")
    for a in ("DP", "Approx"):
        d = pred["absolute_disparity"][a].groupby("cohort").mean() - truth["absolute_disparity"]["DP"]
        lines.append(f"{a} on predictions minus the hindsight oracle: mean {d.mean():+.3f} (cost of predicting)")
    fb = df.loc[df["algorithm"].str.startswith("Approx"), "fallback_impl"]
    if fb.any():
        lines.append(f"Kshitij's LP raised on {int(fb.sum())} of {len(fb)} approximation solves; ours used instead")
    lines.append("")
    mp = mult.groupby("algorithm")[["num_unique_allocations", "pairwise_difference", "systemic_exclusion_all", "systemic_exclusion_qualified"]].mean()
    lines.append("multiplicity across the model allocations (mean over cohorts):")
    lines.append(mp.round(3).to_string())
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", default="linear", choices=RULES)
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--q", type=float, default=0.5)
    ap.add_argument("--rate", type=float, default=0.5, help="positive rate for feature/linear/noisy/coin")
    ap.add_argument("--rates", type=float, nargs=2, default=(0.3, 0.7))
    ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--scale", type=float, default=1.0, help="logit: signal strength")
    ap.add_argument("--bound", type=int, default=5)
    ap.add_argument("--shift", type=float, nargs=2, default=(0.0, 0.0))
    ap.add_argument("--include-group", action="store_true")
    ap.add_argument("--feature-noise", type=float, default=0.0, help="sd of measurement error on the model's features")
    ap.add_argument("--label-noise", type=float, default=0.0, help="share of training labels flipped / resampled")
    ap.add_argument("--model-method", default="bootstrap", choices=MODEL_METHODS)
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--k", type=int, default=25)
    ap.add_argument("--cohorts", type=int, default=100)
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--models", type=int, default=100)
    ap.add_argument("--eval-models", type=int, default=100)
    ap.add_argument("--C", type=float, default=100.0, help="logistic regression inverse penalty (weak by default)")
    ap.add_argument("--lp-solver", default="highs", choices=["highs", "gurobi"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--out-dir", default="data/results/synthetic")
    args = ap.parse_args()

    setting = Setting(rule=args.rule, d=args.d, q=args.q, rate=args.rate, rates=tuple(args.rates), eta=args.eta, scale=args.scale,
                      bound=args.bound, shift=tuple(args.shift), include_group=args.include_group,
                      feature_noise=args.feature_noise, label_noise=args.label_noise, model_method=args.model_method)
    start = time.time()
    rng = np.random.default_rng(args.seed)
    train = observe(generate(setting, args.train, rng), setting, rng)
    pool = observe(generate(setting, args.cohorts * args.n, rng), setting, rng)
    models, levels = fit_models(train, setting, args.models, rng, C=args.C)
    if len(models) < min(args.eval_models, args.models):
        print(f"[warn] only {len(models)} models passed the {setting.model_method} filter", flush=True)
    P, MU = predict_needs(models, levels, pool, setting)
    pool_rmse = float(np.sqrt(np.mean((MU - pool["expected_need"].to_numpy())**2)))
    print(f"[start] {setting.tag()} n={args.n} k={args.k} cohorts={args.cohorts} models={len(models)} "
          f"train={args.train} pool RMSE(mu) {pool_rmse:.3f}, need rate {pool['true_need'].mean():.2f} in {time.time()-start:.0f}s", flush=True)

    jobs = []
    for c in range(args.cohorts):
        rows = slice(c * args.n, (c + 1) * args.n)
        jobs.append(delayed(solve_cohort)(c, pool.iloc[rows].reset_index(drop=True), P[:, rows], MU[:, rows],
                                          args.k, args.eval_models, args.lp_solver, binary=setting.rule != "count",
                                          scaled=setting.rule == "count"))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=args.n_jobs)(jobs)
    df = pd.DataFrame([r for rows, _ in results for r in rows])
    mult = pd.DataFrame([m for _, ms in results for m in ms])
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{setting.tag()}_train-{args.train}_n-{args.n}_k-{args.k}_cohorts-{args.cohorts}_models-{args.eval_models}"
    df.to_csv(out_dir / f"synthetic_{tag}.csv", index=False)
    mult.to_csv(out_dir / f"multiplicity_{tag}.csv", index=False)
    text = summarise(df, mult)
    (out_dir / f"summary_{tag}.txt").write_text(text + "\n")
    print(text)
    print(f"[done] {len(df):,} rows in {(time.time()-start)/60:.1f} min -> {out_dir / f'synthetic_{tag}.csv'}", flush=True)


if __name__ == "__main__":
    main()
