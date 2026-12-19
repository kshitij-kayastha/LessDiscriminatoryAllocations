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

--needs expected: the no-model experiment. The generated expected need mu
is the need (binary 0/1 for feature/linear/group_shift, mu = p in (0, 1) for
logit), there is no training and no model, and every allocation is scored on
mu: OPT, DP (only when mu is integer-valued and k <= --dp-max-k), Approx,
MILP (--milp-time-limit, seconds per split; 0 = exact) and Binary0 for the
binary rules. --k-frac sets k as a share of n. --models M > 0 in this mode adds M
model rows (predictions of mu, scored on mu), so prediction error can be studied
against the no-model baseline. --cap m: at most m group-1 people have need.

In the default --needs realised mode every allocation is scored on the
realised true needs h. Multiplicity across
the M model allocations (pairwise difference, systemic exclusion, ...) comes
from Kshitij's metrics.cohort_metrics, separately for the DP and the
approximation. Algorithms: Kshitij's src/kk code (dp, approximate), ours only
as the top-k helper.

    uv run python scripts/run_synthetic.py --rule linear --n 250 --k 25 --cohorts 100 --models 100
"""

import argparse
import dataclasses
import sys
import time
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.synthetic import CONTINUOUS_RULES, COUNT_RULES, MODEL_METHODS, RULES, Setting, fit_models, generate, generate_pool, observe, predict_needs  # noqa: E402
from src.allocations_binary import binary_zero_tolerance  # noqa: E402
from src.allocations_approx import solve_approx  # noqa: E402
from src.allocations_milp import solve_milp  # noqa: E402
from src.allocations_rounding import solve_interval  # noqa: E402
from src.kk.allocations import DPResult, dp as kk_dp, top_k as kk_top_k  # noqa: E402
from src.kk.approximation import approximate as kk_approximate  # noqa: E402
from src.kk.metrics import cohort_metrics, disparity  # noqa: E402

EPS = 0.1


def approximate(ids, group, needs, p, k, lp_solver, eps=EPS):
    """Kshitij's approximation; ours if his LP raises. Returns (result, used_fallback)."""
    try:
        return kk_approximate(ids, group, needs, p, k=k, epsilon=eps, lp_solver=lp_solver), False
    except RuntimeError:
        groups = [np.flatnonzero(group == g).tolist() for g in (0, 1)]
        top = np.argsort(-p, kind="stable")[:k]
        floor = float(p[top].sum() - k * eps)
        sel, info = solve_approx(groups, p, needs, k, floor)
        if sel is None:
            return DPResult("infeasible", None, "fallback", floor), True
        return DPResult("feasible", tuple(sel), "fallback", floor, info["utility"], info["disparity"]), True



def _rescale(result, c):
    """Undo the utility scaling used to call the [0, 1]-only allocators on a continuous need."""
    if c == 1.0:
        return result
    return dataclasses.replace(result, utility_requirement=result.utility_requirement * c,
                               utility=None if result.utility is None else result.utility * c)


def _row(common, name, model, result, group, score, h, mu_true, mu_given, p):
    sel = None if result.selected is None else list(result.selected)
    counts = [int(np.sum(group[sel] == g)) for g in (0, 1)] if sel is not None else [None, None]
    return {**common, "algorithm": name, "model": model, "status": result.status,
            "selected": None if sel is None else sorted(sel),
            "absolute_disparity": disparity(score, group, sel), "disparity_given": disparity(mu_given, group, sel),
            "utility": float(result.utility) if result.utility is not None else np.nan,
            "k_0": counts[0], "k_1": counts[1],
            "disparity_realised": disparity(h, group, sel), "disparity_expected": disparity(mu_true, group, sel)}


def learned_penalties(learned, model, group, mu_given, mu_true):
    """The Algorithm 2 penalties for one model row (none on the truth row): per-group
    RMSE bounds b_g from (a) the oracle, the actual pool RMSE of the model's need against
    the true expected need, with w = 0 (Table 1 row 1) and with w = w_eta (row 3), and
    (b) the validation formula (5) of the note, a_g + M sqrt(log(4/delta)) (v_g^-1/2 + n_g^-1/2),
    with w = 0 (row 2) and with w = w_eta. Returns a list for solve_interval(penalties=...)."""
    if learned is None or model == 0:
        return None
    M = float(learned["M"])
    n_g = np.array([(group == g).sum() for g in (0, 1)], float)
    oracle = tuple(float(np.sqrt(np.mean((mu_given[group == g] - mu_true[group == g]) ** 2))) for g in (0, 1))
    out = [{"name": "oracle", "b": oracle, "M": M, "w": 0.0},
           {"name": "oracle-w", "b": oracle, "M": M, "w": float(learned["w"])}]
    if learned.get("val_rmse") is not None:
        a = np.asarray(learned["val_rmse"])[model - 1]
        v = np.asarray(learned["val_counts"], float)
        slack = M * np.sqrt(np.log(4.0 / learned["delta"])) * (v ** -0.5 + n_g ** -0.5)
        bval = tuple(float(min(M, x)) for x in a + slack)
        out.append({"name": "val", "b": bval, "M": M, "w": 0.0})
        out.append({"name": "val-w", "b": bval, "M": M, "w": float(learned["w"])})
    return out


SCALE = 10   # DP-x10: the DP on rint(SCALE * mu), a finer integer grid than rint(mu) for few-level needs
BINARY_RULES = ("feature", "linear", "group_shift")   # rules whose expected need is 0/1


def solve_cohort(cohort_id, cohort, P, MU, k, eval_models, lp_solver, qualified=None, binary=False, scaled=False,
                 *, score_on="realised", milp=None, dp_max_k=None, eps=EPS, interval=None, learned=None, continuous=False):
    """cohort: DataFrame; P, MU: (M, n) predictions for its rows; qualified: bool mask
    for the multiplicity metrics (default: realised need >= 1).
    score_on: "realised" scores absolute_disparity on h (the default), "expected" on
    the expected need mu (the no-model experiment, where mu is the need).
    milp: None, or {"time_limit": seconds or None, "solver": "gurobi"|"highs"} to add
    the MILP. dp_max_k: skip the DP (no row) when k exceeds it. eps: utility tolerance
    (floor = top-k sum - k * eps). interval: None, or the resolution ("auto", "k", "sqrt"
    or an integer) of the interval rounding, run whenever the given need equals p.
    learned: None, or (model rows only) the learned-needs note's extras: {"M": range of
    the need, "w": outcome-noise weight w_eta, "delta", "val_rmse": (models, 2) RMSE of
    each model against the realised need on a fresh validation set per group,
    "val_counts": (2,), "time_limit", "solver"}. Adds the two oracles under the
    PREDICTED utility floor (Hindsight on h, CondMean on mu) and the penalised
    interval rule (Algorithm 2) with three error-bound sources.
    continuous: real-valued need equal to the utility (the shift rule): no DP, no binary
    allocator, no hindsight oracle; the [0, 1]-only top-k and approximation are called on
    the utility divided by its maximum (the floor is scale-free) and the utility rescaled."""
    ids = cohort["person_id"].to_numpy()
    group = cohort["group"].to_numpy()
    h = cohort["true_need"].to_numpy(float if continuous else int)
    mu_true = cohort["expected_need"].to_numpy(float)
    p_true = cohort["p_true"].to_numpy(float)
    score = h if score_on == "realised" else mu_true
    n = len(cohort)
    common = {"cohort": cohort_id, "n": n, "k": k, "n_0": int((group == 0).sum()), "n_1": int((group == 1).sum()),
              "need_rate_0": float(h[group == 0].mean()), "need_rate_1": float(h[group == 1].mean()), "scored_on": score_on}
    dp_ok = dp_max_k is None or k <= dp_max_k
    rows = []

    def record(name, model, result, mu_given, p, seconds, extra):
        rows.append({**_row(common, name, model, result, group, score, h, mu_true, mu_given, p), "seconds": seconds, **extra})
        return rows[-1]

    def run_milp(model, p, mu_given, extra):
        groups_idx = [np.flatnonzero(group == g).tolist() for g in (0, 1)]
        top = np.argsort(-p, kind="stable")[:k]
        floor = float(p[top].sum() - k * eps)
        sel, info = solve_milp(groups_idx, p, mu_given, k, floor, time_limit=milp["time_limit"], solver=milp["solver"])
        if sel is None:
            res = DPResult("infeasible", None, "no feasible split", floor)
        else:
            res = DPResult("time_limit" if info["splits_timed_out"] else "optimal", tuple(sel), "", floor,
                           info["utility"], info["disparity"])
        record("MILP", model, res, mu_given, p, info["seconds"],
               {**extra, "splits": info["splits"], "splits_total": info["splits_total"],
                "splits_timed_out": info["splits_timed_out"], "milp_status": info["status"],
                "time_limit": np.nan if milp["time_limit"] is None else milp["time_limit"]})

    def run(model, p, mu_given, needs_int, extra, truth=False):
        """needs_int None: no DP row (non-integer need, or k above dp_max_k)."""
        c = float(max(p.max(), 1e-12)) if continuous else 1.0   # scale the utility into [0, 1] for the kk allocators
        ps, es = (p / c, eps / c) if continuous else (p, eps)
        t0 = time.perf_counter()
        opt = _rescale(kk_top_k(ids, group, mu_given if needs_int is None else needs_int, ps, k=k, epsilon=es), c)
        record("OPT", model, opt, mu_given, p, time.perf_counter() - t0, extra)
        dp_row = None
        if needs_int is not None:
            t0 = time.perf_counter()
            res = kk_dp(ids, group, needs_int, p, k=k, epsilon=eps)
            dp_row = record("DP", model, res, mu_given, p, time.perf_counter() - t0, extra)
        t0 = time.perf_counter()
        res, fb = approximate(ids, group, mu_given, ps, k, lp_solver, es)
        ap_row = record("Approx", model, _rescale(res, c), mu_given, p, time.perf_counter() - t0, {**extra, "fallback_impl": fb})
        if interval is not None:   # mu = p for binary need; otherwise tables on mu, floor on p (17 Dec)
            groups_idx = [np.flatnonzero(group == g).tolist() for g in (0, 1)]
            top = np.argsort(-p, kind="stable")[:k]
            floor = float(p[top].sum() - k * eps)
            penalties = learned_penalties(learned, model, group, mu_given, mu_true)
            sel, info = solve_interval(groups_idx, p, mu_given, k, floor, resolution=interval, penalties=penalties, candidates="lp")
            res = DPResult("infeasible", None, "no feasible split", floor) if sel is None else \
                DPResult("feasible", tuple(sel), "", floor, info["utility"], info["disparity"])
            record("Interval", model, res, mu_given, p, info["seconds"],
                   {**extra, "interval_m": info["m"], "interval_bound": info["bound"], "interval_certificate": info["certificate"],
                    "interval_states": info["states"], "interval_exchange": info["exchange_improved"],
                    "interval_splits": info["splits"]})
            for out in info["penalised"]:   # Algorithm 2 of the learned-needs note: same candidates, penalised split choice
                res = DPResult("infeasible", None, "no feasible split", floor) if out["selected"] is None else \
                    DPResult("feasible", tuple(out["selected"]), "", floor, out["utility"], out["disparity"])
                record(f"Interval-P-{out['name']}", model, res, mu_given, p, info["seconds"],
                       {**extra, "interval_m": info["m"], "interval_bound": info["bound"], "interval_certificate": info["certificate"],
                        "pen_b0": out["b"][0], "pen_b1": out["b"][1], "pen_M": out["M"], "pen_w": out["w"],
                        "pen_P": out["penalty"], "pen_B": out["B"], "pen_lower": out["lower"],
                        "pen_P_plain": out.get("penalty_at_plain", np.nan), "pen_B_plain": out.get("B_at_plain", np.nan)})
            if learned is not None and model > 0:   # the endpoint search as well: lowest predicted disparity, any utility
                sel, info = solve_interval(groups_idx, p, mu_given, k, floor, resolution=interval, candidates="both")
                res = DPResult("infeasible", None, "no feasible split", floor) if sel is None else \
                    DPResult("feasible", tuple(sel), "", floor, info["utility"], info["disparity"])
                record("Interval-end", model, res, mu_given, p, info["seconds"],
                       {**extra, "interval_m": info["m"], "interval_bound": info["bound"], "interval_certificate": info["certificate"]})
        if learned is not None and model > 0:   # the note's two oracles, both under the PREDICTED utility floor
            if not continuous:   # hindsight needs an integer realised need; with a continuous need it equals CondMean anyway
                t0 = time.perf_counter()
                res = kk_dp(ids, group, needs_h, p, k=k, epsilon=eps)
                record("Hindsight", model, res, mu_given, p, time.perf_counter() - t0, extra)
            t0 = time.perf_counter()
            if np.allclose(mu_true, np.rint(mu_true)):
                res = kk_dp(ids, group, np.rint(mu_true).astype(int), p, k=k, epsilon=eps)
                record("CondMean", model, res, mu_given, p, time.perf_counter() - t0, extra)
            else:
                groups_idx = [np.flatnonzero(group == g).tolist() for g in (0, 1)]
                top = np.argsort(-p, kind="stable")[:k]
                floor = float(p[top].sum() - k * eps)
                sel, info = solve_milp(groups_idx, p, mu_true, k, floor, time_limit=learned.get("time_limit", 1.0),
                                       solver=learned.get("solver", "gurobi"))
                res = DPResult("infeasible", None, "no feasible split", floor) if sel is None else \
                    DPResult("time_limit" if info["splits_timed_out"] else "optimal", tuple(sel), "", floor,
                             info["utility"], info["disparity"])
                record("CondMean", model, res, mu_given, p, info["seconds"], {**extra, "splits_timed_out": info["splits_timed_out"]})
        if milp is not None:
            run_milp(model, p, mu_given, extra)
        if scaled:   # the DP on a finer integer grid of the same expected need
            t0 = time.perf_counter()
            res = kk_dp(ids, group, np.rint(SCALE * mu_given).astype(int), p, k=k, epsilon=eps)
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
            res, fb = approximate(ids, group, needs_int.astype(float), p, k, lp_solver, eps)
            record("Approx-h", model, res, mu_given, p, time.perf_counter() - t0, {**extra, "fallback_impl": fb})
            t0 = time.perf_counter()
            res = kk_dp(ids, group, np.rint(mu_given).astype(int), p, k=k, epsilon=eps)
            record("DP-mu", model, res, mu_given, p, time.perf_counter() - t0, extra)
        return dp_row, ap_row

    needs_h = h
    rmse_h = float(np.sqrt(np.mean((mu_true - h) ** 2)))
    if continuous:   # the truth row on the need itself; no integer grid, no like-for-like rows
        run(0, p_true, mu_true, None, {"rmse_expected": 0.0, "rmse_realised": rmse_h})
    elif score_on == "realised":
        run(0, p_true, mu_true, h, {"rmse_expected": 0.0, "rmse_realised": rmse_h}, truth=True)
    else:   # the expected need is the need: the DP only when it is integer-valued
        integer = bool(np.allclose(mu_true, np.rint(mu_true)))
        run(0, p_true, mu_true, np.rint(mu_true).astype(int) if integer and dp_ok else None,
            {"rmse_expected": 0.0, "rmse_realised": rmse_h})
    for j in range(min(eval_models, len(P))):
        mu_j = MU[j]
        run(j + 1, P[j], mu_j, np.rint(mu_j).astype(int) if dp_ok and not continuous else None,
            {"rmse_expected": float(np.sqrt(np.mean((mu_j - mu_true) ** 2))),
             "rmse_realised": float(np.sqrt(np.mean((mu_j - h) ** 2)))})
    # multiplicity across the model allocations, per algorithm (DP and Approx as before, now every rule and OPT)
    sets = {name: [] for name in ("DP", "Approx")}
    for r in rows:
        if r["model"] > 0 and r["selected"] is not None:
            sets.setdefault(r["algorithm"], []).append(r["selected"])
    multiplicity = []
    for name, s in sets.items():
        m = cohort_metrics(s, list(range(n)), (h >= 1) if qualified is None else np.asarray(qualified, bool))
        multiplicity.append({**common, "algorithm": name, **m})
    return rows, multiplicity


PENALISED = ("Interval-P-oracle", "Interval-P-oracle-w", "Interval-P-val", "Interval-P-val-w")
ORDER = ("OPT", "DP", "MILP", "Approx", "Interval", "Interval-end", *PENALISED, "Hindsight", "CondMean",
         "Approx-h", "DP-mu", "DP-x10", "Binary0", "Binary0-r2")
TRUTH_LABELS = {"OPT": "OPT (true p)", "DP": "DP on realised need h", "MILP": "MILP on expected need mu",
                "Approx": "Approx on expected need mu", "Interval": "Interval rounding on mu = p", "Approx-h": "Approx on realised need h",
                "DP-mu": "DP on rint(expected need)", "DP-x10": "DP on rint(10 x true need)",
                "Binary0": "Binary0 (eps=0) on true p", "Binary0-r2": "Binary0 on true p rounded to 0.01"}
PRED_LABELS = {"OPT": "OPT (predicted p)", "DP": "DP on rint(predicted need)", "MILP": "MILP on predicted need",
               "Approx": "Approx on predicted need", "Interval": "Interval rounding on predicted p", "DP-x10": "DP on rint(10 x predicted need)",
               "Interval-end": "Interval, endpoint search (lowest predicted disparity)",
               "Interval-P-oracle": "Interval, penalised split (oracle b, w=0)",
               "Interval-P-oracle-w": "Interval, penalised split (oracle b, w=w_eta)",
               "Interval-P-val": "Interval, penalised split (validation b, w=0)",
               "Interval-P-val-w": "Interval, penalised split (validation b, w=w_eta)",
               "Hindsight": "Hindsight: DP on h, predicted floor", "CondMean": "Cond. mean: optimum on mu, predicted floor",
               "Binary0": "Binary0 (eps=0) on predicted p", "Binary0-r2": "Binary0 on p rounded to 0.01"}


def summarise(df, mult):
    expected = "scored_on" in df and str(df["scored_on"].iloc[0]) == "expected"
    has_pred = bool((df["model"] > 0).any())
    truth = df[df["model"] == 0].pivot_table(index="cohort", columns="algorithm", values=["absolute_disparity", "utility", "seconds"])
    T = truth["absolute_disparity"]
    labels = dict(TRUTH_LABELS)
    if expected:
        labels["DP"] = "DP on expected need mu (integer)"
    lines = [f"cohorts: {df['cohort'].nunique()}   models per cohort: {df['model'].max()}   n={df['n'].iloc[0]} k={df['k'].iloc[0]}",
             f"need rate: group 0 {df['need_rate_0'].mean():.2f}, group 1 {df['need_rate_1'].mean():.2f}"]
    if has_pred:
        lines[-1] += (f"; prediction RMSE vs expected need {df.loc[df['model'] > 0, 'rmse_expected'].mean():.3f}, "
                      f"vs realised {df.loc[df['model'] > 0, 'rmse_realised'].mean():.3f}")
    lines += ["", f"disparity scored on the {'expected need mu' if expected else 'realised need h'}",
              f"{'':40s} {'true disp':>10s} {'(sd)':>7s} {'utility':>8s} {'seconds':>8s}"]

    def block(table, a, label):
        lines.append(f"{label:40s} {table['absolute_disparity'][a].mean():10.3f} {table['absolute_disparity'][a].std():7.3f} "
                     f"{table['utility'][a].mean():8.3f} {table['seconds'][a].mean():8.3f}")

    for a in [a for a in ORDER if a in T]:
        block(truth, a, labels[a])
    if "MILP" in T:
        m = df[(df["model"] == 0) & (df["algorithm"] == "MILP")]
        tl = m["time_limit"].iloc[0]
        lines.append(f"MILP: {m['splits_total'].mean():.1f} solves per cohort, time limit "
                     f"{'none' if pd.isna(tl) else f'{tl:g} s per split'}, a solve hit the limit in "
                     f"{(m['splits_timed_out'] > 0).mean():.0%} of cohorts, infeasible in {(m['status'] == 'infeasible').mean():.0%}")
    if "Interval" in T:
        iv = df[(df["model"] == 0) & (df["algorithm"] == "Interval")]
        lines.append(f"Interval: m = {iv['interval_m'].iloc[0]:g}, {iv['interval_states'].mean():.0f} DP cells per cohort, "
                     f"bound (Thm 5) {iv['interval_bound'].mean():.4f}, LP certificate {iv['interval_certificate'].mean():.4f} "
                     f"(disparity - certificate {(iv['absolute_disparity'] - iv['interval_certificate']).mean():.5f}), "
                     f"exchange rule improved a split in {iv['interval_exchange'].astype(bool).mean():.0%} of cohorts")
    if has_pred:
        pred = df[df["model"] > 0].pivot_table(index=["cohort", "model"], columns="algorithm",
                                               values=["absolute_disparity", "disparity_given", "disparity_expected", "utility", "seconds", "k_0"])
        for a in [a for a in ORDER if a in pred["absolute_disparity"]]:
            block(pred, a, PRED_LABELS.get(a, a))
    lines.append("")

    def cmp(table, a, b, text):
        if a in table and b in table:
            d = table[a] - table[b]
            lines.append(f"{text}: mean {d.mean():+.3f}, better in {(d < -1e-9).mean():.0%}, "
                         f"equal in {(d.abs() <= 1e-9).mean():.0%}, worse in {(d > 1e-9).mean():.0%}")

    if expected:
        cmp(T, "DP", "OPT", "expected need: DP minus OPT")
        cmp(T, "MILP", "OPT", "expected need: MILP minus OPT")
        cmp(T, "Approx", "OPT", "expected need: Approx minus OPT")
        cmp(T, "MILP", "DP", "expected need: MILP minus DP (0 when no solve hit the time limit)")
        cmp(T, "Approx", "MILP", "expected need: Approx minus MILP")
        cmp(T, "Approx", "DP", "expected need: Approx minus DP")
        cmp(T, "Interval", "OPT", "expected need: Interval minus OPT")
        cmp(T, "Interval", "MILP", "expected need: Interval minus MILP")
        cmp(T, "Interval", "Approx", "expected need: Interval minus Approx")
        cmp(T, "Binary0", "OPT", "expected need: Binary0 (eps=0) minus OPT")
    else:
        cmp(T, "Approx-h", "DP", "truth, same input h: Approx minus DP")
        cmp(T, "Approx", "DP-mu", "truth, expected need: Approx(mu) minus DP(rint mu)")
        cmp(T, "MILP", "Approx", "truth, expected need: MILP(mu) minus Approx(mu)")
    if has_pred:
        G, D = pred["disparity_given"], pred["absolute_disparity"]
        cmp(G, "Approx", "DP", "predictions, scored on the predicted need: Approx(raw) minus DP(rounded)")
        cmp(D, "Approx", "DP", "predictions, scored on TRUE need: Approx minus DP")
        cmp(D, "MILP", "DP", "predictions, scored on TRUE need: MILP minus DP")
        cmp(D, "Binary0-r2", "OPT", "predictions, scored on TRUE need: Binary0-r2 minus OPT")
        if "Binary0" in D:
            d = D["Binary0"] - D["OPT"]
            lines.append(f"predictions: Binary0 (no rounding) differs from OPT in {(d.abs() > 1e-9).mean():.0%} of allocations (ties in p)")
        if "DP" in T:
            for a in [a for a in ("DP", "Approx", "MILP") if a in D]:
                d = D[a].groupby("cohort").mean() - T["DP"]
                lines.append(f"{a} on predictions minus the hindsight oracle: mean {d.mean():+.3f} (cost of predicting)")
    if has_pred and "Hindsight" in D:
        E = pred["disparity_expected"]
        lines.append("")
        lines.append("learned scores: excess over the oracles with the PREDICTED utility floor (mean over cohorts x models)")
        lines.append(f"{'':40s} {'vs cond. mean (on mu)':>22s} {'vs hindsight (on h)':>20s} {'differs from Interval':>22s}")
        ref = pred["k_0"]["Interval"] if "Interval" in pred["k_0"] else None
        for a in [a for a in ("Approx", "MILP", "Interval", "Interval-end", *PENALISED) if a in D]:
            e_mu = (E[a] - E["CondMean"]).mean() if "CondMean" in E else np.nan
            e_h = (D[a] - D["Hindsight"]).mean()
            diff = f"{(pred['k_0'][a] != ref).mean():.0%} of splits" if ref is not None and a != "Interval" else ""
            lines.append(f"{PRED_LABELS.get(a, a):40s} {e_mu:+22.4f} {e_h:+20.4f} {diff:>22s}")
        rows_p = df[(df["model"] > 0) & df["algorithm"].isin(PENALISED)]
        if len(rows_p):
            g = rows_p.groupby("algorithm")
            lines.append("penalty terms (mean): " + "; ".join(
                f"{a}: b=({r['pen_b0']:.3f}, {r['pen_b1']:.3f}) B(c)={r['pen_B']:.3f} P(c)={r['pen_P']:.3f} L_P={r['pen_lower']:.3f}"
                for a, r in g[["pen_b0", "pen_b1", "pen_B", "pen_P", "pen_lower"]].mean().iterrows()))
        iv = df[(df["model"] > 0) & (df["algorithm"] == "Interval")]
        if len(iv):
            lines.append(f"Interval on predictions: gamma = disparity - certificate {(iv['disparity_given'] - iv['interval_certificate']).mean():.4f}, "
                         f"certificate L {iv['interval_certificate'].mean():.4f}, bound rho {iv['interval_bound'].mean():.4f}")
    fb = df.loc[df["algorithm"].str.startswith("Approx"), "fallback_impl"]
    if fb.any():
        lines.append(f"Kshitij's LP raised on {int(fb.sum())} of {len(fb)} approximation solves; ours used instead")
    if has_pred:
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
    ap.add_argument("--scales", type=float, nargs=2, default=(1.0, 1.0), help="group_logit / group_count: slope per group")
    ap.add_argument("--bound", type=int, default=5)
    ap.add_argument("--shift", type=float, nargs=2, default=(0.0, 0.0))
    ap.add_argument("--include-group", action="store_true")
    ap.add_argument("--feature-noise", type=float, default=0.0, help="sd of measurement error on the model's features")
    ap.add_argument("--label-noise", type=float, default=0.0, help="share of training labels flipped / resampled")
    ap.add_argument("--model-method", default="bootstrap", choices=MODEL_METHODS)
    ap.add_argument("--cap", type=int, default=0, help="at most this many group-1 people have need (0 = no cap)")
    ap.add_argument("--need-means", type=float, nargs=2, default=(2.0, 2.0), help="shift: mean need per group")
    ap.add_argument("--need-sds", type=float, nargs=2, default=(0.5, 0.5), help="shift: sd of the need per group")
    ap.add_argument("--quad", type=float, default=0.0, help="shift: quadratic term of the need function (0 = linear)")
    ap.add_argument("--outcome-sd", type=float, default=0.0, help="shift: sd of the noise on the realised need (0 = observed exactly)")
    ap.add_argument("--model-degree", type=int, default=1, help="shift: polynomial degree of the regression model")
    ap.add_argument("--needs", default="realised", choices=["realised", "expected"],
                    help="expected: the generated expected need is the need, no models, scored on mu")
    ap.add_argument("--n", type=int, default=250)
    kk = ap.add_mutually_exclusive_group()
    kk.add_argument("--k", type=int, default=None, help="resources (default 25)")
    kk.add_argument("--k-frac", type=float, default=None, help="resources as a share of n")
    ap.add_argument("--cohorts", type=int, default=100)
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--models", type=int, default=None, help="models to fit (default 100; in --needs expected mode default 0 = none)")
    ap.add_argument("--eval-models", type=int, default=100)
    ap.add_argument("--C", type=float, default=100.0, help="logistic regression inverse penalty (weak by default)")
    ap.add_argument("--lp-solver", default="highs", choices=["highs", "gurobi"])
    ap.add_argument("--milp-time-limit", type=float, default=None,
                    help="also run the MILP, with this many seconds per split (0 = no limit); omit to skip the MILP")
    ap.add_argument("--milp-solver", default="gurobi", choices=["gurobi", "highs"])
    ap.add_argument("--dp-max-k", type=int, default=250, help="skip the DP when k exceeds this")
    ap.add_argument("--eps", type=float, default=None,
                    help="utility tolerance: floor = top-k sum - k * eps (default 0.1; shift rule: 0.1 x the range of the training need)")
    ap.add_argument("--interval", default="auto",
                    help="interval rounding resolution m: auto (min(k, 32)), k, sqrt, an integer, or off")
    ap.add_argument("--val", type=int, default=1000, help="fresh labelled validation set for the error bound (0 = none)")
    ap.add_argument("--delta", type=float, default=0.025, help="failure probability of the validation error bound")
    ap.add_argument("--outcome-eta", type=float, default=0.025, help="outcome-noise failure probability: w_eta = M sqrt(log(4/eta)/2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calibrate-group", nargs="?", const="mean", default=None, choices=["mean", "linear"],
                    help="shift rule: recalibrate each model's predictions per group on the validation set before allocating: "
                         "mean = subtract the group's mean error; linear = regress the true need on the prediction within the group")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--out-dir", default="data/results/synthetic")
    args = ap.parse_args()

    setting = Setting(rule=args.rule, d=args.d, q=args.q, rate=args.rate, rates=tuple(args.rates), eta=args.eta, scale=args.scale,
                      scales=tuple(args.scales), bound=args.bound, shift=tuple(args.shift), include_group=args.include_group,
                      feature_noise=args.feature_noise, label_noise=args.label_noise, model_method=args.model_method, cap=args.cap,
                      need_means=tuple(args.need_means), need_sds=tuple(args.need_sds), quad=args.quad, outcome_sd=args.outcome_sd,
                      model_degree=args.model_degree)
    continuous = setting.rule in CONTINUOUS_RULES
    k = (25 if args.k is None else args.k) if args.k_frac is None else max(2, int(round(args.k_frac * args.n)))
    expected = args.needs == "expected"
    milp = None if args.milp_time_limit is None else {"time_limit": args.milp_time_limit or None, "solver": args.milp_solver}
    interval = None if args.interval == "off" else args.interval
    start = time.time()
    rng = np.random.default_rng(args.seed)
    n_models = (0 if expected else 100) if args.models is None else args.models
    if n_models == 0:   # no training, no models: the expected need is the need
        pool = generate_pool(setting, args.n, args.cohorts, rng)
        P = MU = np.empty((0, len(pool)))
        eval_models = 0
        learned = None
        need_range = float(np.ptp(pool["true_need"].to_numpy(float)))
        print(f"[start] {setting.tag()} needs={args.needs} n={args.n} k={k} cohorts={args.cohorts} "
              f"mean expected need {pool['expected_need'].mean():.3f}"
              + (f", MILP time limit {args.milp_time_limit:g}" if milp else ""), flush=True)
    else:
        train = observe(generate(setting, args.train, rng), setting, rng)
        pool = observe(generate_pool(setting, args.n, args.cohorts, rng), setting, rng)
        models, levels = fit_models(train, setting, n_models, rng, C=args.C)
        if len(models) < min(args.eval_models, n_models):
            print(f"[warn] only {len(models)} models passed the {setting.model_method} filter", flush=True)
        P, MU = predict_needs(models, levels, pool, setting)
        eval_models = args.eval_models
        pool_rmse = float(np.sqrt(np.mean((MU - pool["expected_need"].to_numpy())**2)))
        need_range = float(np.ptp(train["true_need"].to_numpy(float)))
        M_need = need_range if continuous else (float(setting.bound) if setting.rule in COUNT_RULES else 1.0)
        w_eta = 0.0 if continuous and not setting.outcome_sd else M_need * np.sqrt(np.log(4.0 / args.outcome_eta) / 2.0)
        learned = {"M": M_need, "w": w_eta, "delta": args.delta,
                   "val_rmse": None, "val_counts": None,
                   "time_limit": (args.milp_time_limit or None) if args.milp_time_limit is not None else 1.0,
                   "solver": args.milp_solver}
        if args.val:
            val = observe(generate(setting, args.val, rng), setting, rng)
            _, MU_val = predict_needs(models, levels, val, setting)
            vg, vh = val["group"].to_numpy(), val["true_need"].to_numpy(float)
            learned["val_rmse"] = np.stack([[float(np.sqrt(np.mean((MU_val[j, vg == g] - vh[vg == g]) ** 2))) for g in (0, 1)]
                                            for j in range(len(models))])
            learned["val_counts"] = np.array([(vg == g).sum() for g in (0, 1)])
            if args.calibrate_group:
                if not continuous:
                    raise SystemExit("--calibrate-group is only defined for the continuous (shift) rule")
                pg = pool["group"].to_numpy()
                bias = np.stack([[float(np.mean(MU_val[j, vg == g] - vh[vg == g])) for g in (0, 1)] for j in range(len(models))])
                if args.calibrate_group == "mean":
                    MU = np.maximum(MU - bias[:, pg], 0.0)
                    MU_val = np.maximum(MU_val - bias[:, vg], 0.0)
                else:
                    coef = np.zeros((len(models), 2, 2))
                    for j in range(len(models)):
                        for g in (0, 1):
                            b1, b0 = np.polyfit(MU_val[j, vg == g], vh[vg == g], 1)
                            coef[j, g] = (b0, b1)
                    MU = np.maximum(coef[:, pg, 0] + coef[:, pg, 1] * MU, 0.0)
                    MU_val = np.maximum(coef[:, vg, 0] + coef[:, vg, 1] * MU_val, 0.0)
                    print(f"[calibrate] linear recalibration slopes (mean over models): group 0 {coef[:, 0, 1].mean():.3f}, "
                          f"group 1 {coef[:, 1, 1].mean():.3f}", flush=True)
                P = MU.copy()
                learned["val_rmse"] = np.stack([[float(np.sqrt(np.mean((MU_val[j, vg == g] - vh[vg == g]) ** 2))) for g in (0, 1)]
                                                for j in range(len(models))])
                pool_rmse = float(np.sqrt(np.mean((MU - pool["expected_need"].to_numpy())**2)))
                print(f"[calibrate] mean validation bias per group (over models): "
                      f"group 0 {bias[:, 0].mean():+.3f}, group 1 {bias[:, 1].mean():+.3f}; pool RMSE after {pool_rmse:.3f}", flush=True)
        elif args.calibrate_group:
            raise SystemExit("--calibrate-group needs a validation set (--val > 0)")
        print(f"[start] {setting.tag()} needs={args.needs} n={args.n} k={k} cohorts={args.cohorts} models={len(models)} "
              f"train={args.train} pool RMSE(mu) {pool_rmse:.3f}, need rate {pool['true_need'].mean():.2f} in {time.time()-start:.0f}s", flush=True)

    eps = args.eps if args.eps is not None else (0.1 * need_range if continuous else EPS)
    binary = (setting.rule in BINARY_RULES if expected else setting.rule not in COUNT_RULES) and not continuous
    if continuous:
        print(f"[shift] need range in training {need_range:.2f}, eps {eps:.3f} per slot, M {need_range:.2f}", flush=True)
    jobs = []
    for c in range(args.cohorts):
        rows = slice(c * args.n, (c + 1) * args.n)
        jobs.append(delayed(solve_cohort)(c, pool.iloc[rows].reset_index(drop=True), P[:, rows], MU[:, rows],
                                          k, eval_models, args.lp_solver, binary=binary, scaled=setting.rule in COUNT_RULES,
                                          score_on=args.needs, milp=milp, dp_max_k=args.dp_max_k, eps=eps, interval=interval,
                                          learned=None if expected else learned, continuous=continuous))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=args.n_jobs)(jobs)
    df = pd.DataFrame([r for rows, _ in results for r in rows])
    mult = pd.DataFrame([m for _, ms in results for m in ms])
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    kpart = f"k-{k}" if args.k_frac is None else f"k-frac-{args.k_frac:g}"
    if expected:
        tag = f"{setting.tag()}_needs-expected_n-{args.n}_{kpart}_cohorts-{args.cohorts}"
        if n_models:
            tag += f"_train-{args.train}_models-{args.eval_models}"
    else:
        tag = f"{setting.tag()}_train-{args.train}_n-{args.n}_{kpart}_cohorts-{args.cohorts}_models-{args.eval_models}"
    if milp is not None:
        tag += f"_milp-tl-{args.milp_time_limit:g}"
    if args.eps is not None and args.eps != EPS:
        tag += f"_eps-{args.eps:g}"
    if args.calibrate_group:
        tag += "_calib-group" + ("" if args.calibrate_group == "mean" else f"-{args.calibrate_group}")
        if args.val != 1000:
            tag += f"_val-{args.val}"
    df.to_csv(out_dir / f"synthetic_{tag}.csv", index=False)
    mult.to_csv(out_dir / f"multiplicity_{tag}.csv", index=False)
    text = summarise(df, mult)
    (out_dir / f"summary_{tag}.txt").write_text(text + "\n")
    print(text)
    print(f"[done] {len(df):,} rows in {(time.time()-start)/60:.1f} min -> {out_dir / f'synthetic_{tag}.csv'}", flush=True)


if __name__ == "__main__":
    main()
