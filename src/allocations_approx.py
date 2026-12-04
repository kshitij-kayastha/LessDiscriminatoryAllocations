"""Kshitij's approximation algorithm (document of 3 Dec 2026, Section 2.2).

For each group split t (t resources to group 0, k - t to group 1) solve the LP
relaxation of the least-discriminatory allocation,

    minimise d  s.t.  sum_{G0} w = t,  sum_{G1} w = k - t,  p.w >= B,
                      -d <= Gamma_t(w) <= d,  0 <= w <= 1,  0 <= d <= range(mu),

where Gamma_t(w) = (1/(k-t)) sum_{G1} mu_i w_i - (1/t) sum_{G0} mu_i w_i, then
round the fractional weights (Algorithm 2): while at least three weights are
fractional, move four of them (three if only three remain) along a direction a
with zero total change in each group and zero change in Gamma_t, in the sign
that does not lower utility, as far as the box allows; this fixes at least one
weight per step and keeps the disparity. If two fractional weights remain they
are in one group and sum to one; give the resource to the higher probability.
Return the best rounded allocation over the splits. Needs may be fractional.

Guarantee (Theorem 2.2): D(z_alg) - D(z*) <= range(mu) / min(k0*, k1*).
Certificate: L = min_t d_t <= D(z*), so D(z_alg) - L bounds the actual error.

Two knobs beyond the document, both off by default, for the "smarter rounding"
question raised on the 3 Dec call:
  order="need"       take the four fractional weights in order of need instead
                     of input order (extremes get fixed first, so the final pair
                     tends to be close in need)
  final="disparity"  at the final pair pick whichever of the two people keeps
                     the utility floor and gives the smaller |Gamma_t|, instead
                     of always the higher probability

    from src.allocations_approx import solve_approx
    selected, info = solve_approx(groups, probabilities, needs, k, utility_requirement)
"""

from time import perf_counter

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linprog

_FRAC_TOL = 1e-7     # a weight within this of 0 or 1 counts as integral
_STEP_TOL = 1e-12


def _lp_split(g0, g1, p, mu, k, t, B, mu_range):
    """LP_t. Returns (w, d) or (None, None) if infeasible."""
    n = len(p)
    c = np.zeros(n + 1); c[-1] = 1.0
    count_0 = np.zeros(n + 1); count_0[g0] = 1.0
    count_1 = np.zeros(n + 1); count_1[g1] = 1.0
    gamma = np.zeros(n + 1)
    gamma[g0] = -mu[g0] / t
    gamma[g1] = mu[g1] / (k - t)
    A_eq = np.vstack([count_0, count_1])
    b_eq = np.array([t, k - t], float)
    # -p.w <= -B ;  Gamma - d <= 0 ;  -Gamma - d <= 0
    d_col = np.zeros(n + 1); d_col[-1] = 1.0
    A_ub = np.vstack([np.append(-p, 0.0), gamma - d_col, -gamma - d_col])
    b_ub = np.array([-B, 0.0, 0.0])
    bounds = [(0.0, 1.0)] * n + [(0.0, mu_range)]
    # dual simplex returns a vertex, so at most five weights start fractional
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs-ds")
    if res.status != 0:
        return None, None
    return res.x[:n], float(res.x[-1])


def _gap(w, g0, g1, mu, t, k):
    return float(mu[g1] @ w[g1] / (k - t) - mu[g0] @ w[g0] / t)


def round_weights(w, g0, g1, p, mu, k, t, B, *, order="input", final="probability"):
    """Algorithm 2. Returns (z as a boolean array, number of fractional weights
    at the start, number of while-loop iterations, whether a final pair was rounded)."""
    n = len(w)
    in_g0 = np.zeros(n, bool); in_g0[g0] = True
    coef = np.where(in_g0, -mu / t, mu / (k - t))
    w = np.array(w, dtype=np.float64)
    w[np.abs(w) < _FRAC_TOL] = 0.0
    w[np.abs(w - 1.0) < _FRAC_TOL] = 1.0
    F = [int(i) for i in np.flatnonzero((w > 0.0) & (w < 1.0))]
    if order == "need":
        F.sort(key=lambda i: (mu[i], i))
    elif order != "input":
        raise ValueError("order must be 'input' or 'need'")
    n_frac, iterations = len(F), 0
    while len(F) >= 3:
        iterations += 1
        S = F[:min(4, len(F))]
        rows = [np.where(in_g0[S], 1.0, 0.0), np.where(in_g0[S], 0.0, 1.0), coef[S]]
        A = np.array([r for r in rows if np.any(r != 0.0)])
        basis = null_space(A)
        if basis.shape[1] == 0:                       # cannot happen in exact arithmetic
            break
        a = basis[:, 0]
        if p[S] @ a < 0:
            a = -a
        steps = []
        for ai, wi in zip(a, w[S]):
            if ai > _STEP_TOL:
                steps.append((1.0 - wi) / ai)
            elif ai < -_STEP_TOL:
                steps.append(wi / -ai)
        if not steps:
            break
        lam = min(steps)
        w[S] = w[S] + lam * a
        for i in S:
            if abs(w[i]) < _FRAC_TOL:
                w[i] = 0.0
            elif abs(w[i] - 1.0) < _FRAC_TOL:
                w[i] = 1.0
        F = [i for i in F if 0.0 < w[i] < 1.0]
    final_pair = len(F) == 2
    if final_pair:
        r, s = F
        if p[s] > p[r]:
            r, s = s, r
        if final == "disparity":
            z_r = w.copy(); z_r[r], z_r[s] = 1.0, 0.0
            z_s = w.copy(); z_s[r], z_s[s] = 0.0, 1.0
            ok_r = p @ z_r >= B - 1e-9
            ok_s = p @ z_s >= B - 1e-9
            d_r = abs(_gap(z_r, g0, g1, mu, t, k)) if ok_r else np.inf
            d_s = abs(_gap(z_s, g0, g1, mu, t, k)) if ok_s else np.inf
            if d_s < d_r - 1e-12:
                r, s = s, r
        elif final != "probability":
            raise ValueError("final must be 'probability' or 'disparity'")
        w[r], w[s] = 1.0, 0.0
    elif len(F) == 1:                                 # numerical leftover; snap
        w[F[0]] = 1.0 if w[F[0]] >= 0.5 else 0.0
    return w > 0.5, n_frac, iterations, final_pair


def solve_approx(groups, probabilities, needs, k, utility_requirement, *,
                 minima=(1, 1), order="input", final="probability"):
    """Algorithm 1. groups: two index lists (group 0, group 1); needs may be
    fractional. Returns (sorted selected indices or None if infeasible, info)
    with the disparity on the given needs, utility, split, the certificate L
    (smallest LP value over feasible splits), the LP values per split and
    solve time."""
    p = np.asarray(probabilities, dtype=np.float64)
    mu = np.asarray(needs, dtype=np.float64)
    g0, g1 = (np.asarray(g, dtype=np.int64) for g in groups)
    n0, n1 = len(g0), len(g1)
    l0, l1 = minima
    B = float(utility_requirement)
    mu_range = float(mu.max() - mu.min())
    sorted_p0 = np.sort(p[g0])[::-1]
    sorted_p1 = np.sort(p[g1])[::-1]
    started = perf_counter()
    best = None
    lp_values = {}
    t_min, t_max = max(l0, k - n1), min(n0, k - l1)
    for t in range(t_min, t_max + 1):
        if sorted_p0[:t].sum() + sorted_p1[:k - t].sum() < B - 1e-9:
            continue
        w, d = _lp_split(g0, g1, p, mu, k, t, B, mu_range)
        if w is None:
            continue
        lp_values[t] = d
        z, n_frac, iters, final_pair = round_weights(w, g0, g1, p, mu, k, t, B, order=order, final=final)
        disparity = abs(_gap(z.astype(float), g0, g1, mu, t, k))
        if best is None or disparity < best[0]:
            best = (disparity, t, z, float(p[z].sum()), n_frac, iters, final_pair)
    info = {"seconds": perf_counter() - started, "splits": len(lp_values),
            "lp_values": lp_values, "certificate": min(lp_values.values()) if lp_values else np.inf}
    if best is None:
        return None, {**info, "disparity": np.inf, "utility": 0.0, "split": None}
    disparity, t, z, utility, n_frac, iters, final_pair = best
    info.update({"disparity": disparity, "utility": utility, "split": t,
                 "n_fractional": n_frac, "rounding_steps": iters, "final_pair": final_pair})
    return np.flatnonzero(z).tolist(), info
