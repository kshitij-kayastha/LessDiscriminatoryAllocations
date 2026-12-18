"""Interval rounding: Algorithm 2 of the monotone-rounding note (14 Dec 2026),
Theorem 5, with the final exchange rule of page 15.

Setting: two groups, binary need, so the need equals the qualification
probability (mu = p). Choose k people with at least `minima[g]` from group g
and total score at least F (the utility floor, F = top-k sum - k * epsilon).
Disparity is |mean p of group 0's recipients - mean p of group 1's recipients|.

The idea. The old approximation solves the LP at each split, takes its
highest-utility optimum and rounds that one point. Here we never round a
fractional point. Each group's attainable totals at each count are covered by
intervals whose two endpoints are actual recipient lists; the best feasible
pair of endpoints over all splits is the answer, and a final exchange step
walks it toward the LP target. The guarantee (Theorem 5, with m = k) is

    D(z) - D*(k, eps) <= (R + min(R, [r - p_min]+)) / (2m) <= R / k,

R the larger within-group score range, r = F / k. It does not depend on the
smaller group's count and it falls as k or epsilon grows.

Building the intervals (one group at a time, scores sorted ascending).
  * Subtract the group's smallest score: excesses in [0, R]. Grid
    z_j = kR (j/M + j(j-1)/(2M^2)), M = 2mk, finer at the bottom.
  * Counts c < 2m: a DP over (count, grid index). Taking a person adds their
    excess to the cell's grid value and rounds down to the grid. Per cell keep
    the list with the smallest true total and the list with the largest. The
    cell's [lowest, highest] interval contains every list that reaches it, and
    its width in mean is at most R / m. Predecessors are stored sparsely (only
    the cells a person improves) so lists can be recovered.
  * Counts c >= 2m: the path T_j = (c - j smallest) + (j largest), j = 0..c.
    Its steps are at most R <= cR/(2m), so consecutive path points cut it into
    O(m) intervals of mean width at most R/(2m) with no grid at all.
Every endpoint is a real list, so any endpoint of group 0 at count a paired
with any endpoint of group 1 at count k - a is a candidate allocation. For
each endpoint x of group 0 the best partner is the feasible endpoint y of
group 1 nearest to y/b = x/a (binary search), so a split costs
O(E log E) rather than E^2.

Final exchange rule (page 15), applied to the best candidate of each split.
With means v >= w: if the lower group can reach v, swap it upward toward its
top list, stopping at v or just before passing it (we also test the swap that
passes, which is still feasible). Otherwise put the lower group on its top
list (mean q) and move the higher group down toward A/t,
A = max(t * bottom mean, t q, F - (k - t) q), stopping at A/t or just before
passing it. Each retained endpoint meets the floor and weakly improves
disparity.

Certificate. The two-variable LP of a rectangle (one interval per group,
clipped by the floor) is a lower bound on the disparity of every integral
pair in it; the minimum over merged intervals and splits is a computable
lower bound on D*, so `disparity - certificate` bounds the actual excess.

    from src.allocations_rounding import solve_interval
    selected, info = solve_interval(groups, p, p, k, floor)            # m = min(k, 32)
    selected, info = solve_interval(groups, p, p, k, floor, resolution=10)

Separate qualification probability (needs beyond 0/1, 17 Dec). When `needs`
differs from `probabilities`, the tables are built on the need (the disparity
score) and the floor is checked on the probability total of each endpoint list,
which the DP carries along. Per split the candidates are the feasible endpoint
pairs nearest to equal mean need (a window around the equal-means position plus
the feasible lists of largest and smallest need total), followed by the
exchange step with the floor checked on the probability. The split LP, its
bracketing candidate and the certificate need the floor in need units, so they
are off in this mode (certificate NaN); the guarantee of Theorem 5 does not
apply. Algorithm 2's penalty then uses M = the range of the need.
"""

from math import ceil, sqrt
from time import perf_counter

import numpy as np

_TOL = 1e-9


def _resolution(resolution, k):
    if resolution is None or resolution == "auto":
        return min(k, 32)                   # nondecreasing in k, so the bound of Theorem 5 stays monotone
    if resolution == "k":
        return k
    if resolution == "sqrt":
        return max(int(ceil(sqrt(k))), 1)
    m = int(resolution)
    if m < 1:
        raise ValueError("resolution must be a positive integer, 'k', 'sqrt' or 'auto'")
    return m


class _Group:
    """One group's scores sorted ascending, its DP cells for small counts and
    its path intervals for large counts."""

    def __init__(self, idx, p, k, m, R, z, c_max, u=None):
        order = np.argsort(p, kind="stable")
        self.idx = np.asarray(idx)[order]            # global indices, ascending p
        self.p = np.asarray(p, float)[order]         # the score the tables are built on (the need)
        self.u = self.p if u is None else np.asarray(u, float)[order]   # the utility (qualification probability)
        self.N = len(self.p)
        self.prefix = np.concatenate([[0.0], np.cumsum(self.p)])
        self.uprefix = np.concatenate([[0.0], np.cumsum(self.u)])
        self.k, self.m, self.R, self.z = k, m, R, z
        self.c_max = int(c_max)
        self.c_dp = min(self.c_max, 2 * m - 1)       # counts handled by the DP
        self.J = 2 * m * self.c_dp                    # largest grid index a DP count can reach
        self.lo = self.hi = None
        self.n_states = 0
        if self.c_dp >= 1:
            self._dp()
        self.path = {}                                # count -> array of path indices j cutting the path
        for c in range(max(2 * m, 1), self.c_max + 1):
            self.path[c] = self._path_cuts(c)

    # ---- small counts: the DP over (count, grid index) --------------------------------------
    def _dp(self):
        C, J, z = self.c_dp, self.J, self.z
        W = J + 1
        lo = np.full((C + 1, W), np.inf)
        hi = np.full((C + 1, W), -np.inf)
        lo[0, 0] = hi[0, 0] = 0.0
        lo_u = np.zeros((C + 1, W))                   # utility total of the list stored in each cell
        hi_u = np.zeros((C + 1, W))
        excess = self.p - self.p[0]
        jr = np.arange(W)
        self.changed_lo, self.changed_hi = [], []
        for s in range(self.N):
            e, ps, us = excess[s], self.p[s], self.u[s]
            new_j = np.searchsorted(z, z[:W] + e, side="right") - 1
            new_j = np.minimum(new_j, J)
            starts = np.flatnonzero(np.diff(new_j, prepend=-1))
            uniq = new_j[starts]
            inv = np.repeat(np.arange(len(uniq)), np.diff(np.append(starts, W)))
            for arr, red, better, changed, arr_u in ((lo, np.minimum, np.less, self.changed_lo, lo_u),
                                                      (hi, np.maximum, np.greater, self.changed_hi, hi_u)):
                old = arr[:-1].copy()                                   # counts 0..C-1 before this person
                old_u = arr_u[:-1].copy()
                seg = red.reduceat(old, starts, axis=1)                 # extreme per (count, new cell)
                cand = seg + ps
                cur = arr[1:, uniq]
                imp = better(cand, cur) & np.isfinite(cand)
                if not imp.any():
                    continue
                eq = old == seg[:, inv]
                arg = np.minimum.reduceat(np.where(eq, jr[None, :], W), starts, axis=1)
                arr[1:, uniq] = np.where(imp, cand, cur)
                rows, cols = np.nonzero(imp)
                arr_u[rows + 1, uniq[cols]] = old_u[rows, arg[rows, cols]] + us
                sid = (rows + 1) * W + uniq[cols]
                order = np.argsort(sid, kind="stable")
                changed.append((s, sid[order].astype(np.int64), arg[rows, cols][order].astype(np.int32)))
        self.lo, self.hi, self.W = lo, hi, W
        self.lo_u, self.hi_u = lo_u, hi_u
        self.n_states = int(np.isfinite(lo).sum())

    def _backtrack(self, which, c, j):
        """Positions (in ascending-p order) of the list stored at cell (c, j)."""
        changed = self.changed_lo if which == "lo" else self.changed_hi
        W = self.W
        sid = c * W + j
        taken = []
        for s, ids, prev in reversed(changed):
            if c == 0:
                break
            pos = np.searchsorted(ids, sid)
            if pos < len(ids) and ids[pos] == sid:
                taken.append(s)
                c -= 1
                sid = c * W + int(prev[pos])
        if c != 0 or sid != 0:
            raise RuntimeError("interval rounding: predecessor chain did not reach the empty list")
        return np.array(sorted(taken), dtype=np.int64)

    # ---- large counts: the bottom-to-top path ---------------------------------------------
    def _path_totals(self, c):
        j = np.arange(c + 1)
        return self.prefix[c - j] + (self.prefix[self.N] - self.prefix[self.N - j])

    def _path_cuts(self, c):
        T = self._path_totals(c)
        width = c * self.R / (2 * self.m)
        cuts = [0]
        a = 0
        while a < c:
            b = int(np.searchsorted(T, T[a] + width + 1e-12, side="right") - 1)
            b = max(b, a + 1)
            cuts.append(b)
            a = b
        return np.array(cuts)

    def _path_positions(self, c, j):
        return np.concatenate([np.arange(c - j), np.arange(self.N - j, self.N)])

    # ---- what the split loop needs --------------------------------------------------------
    def endpoints(self, c):
        """(totals, handles) of every interval endpoint at count c; each handle names a real list."""
        if c <= self.c_dp:
            reach = np.flatnonzero(np.isfinite(self.lo[c]))
            tot = np.concatenate([self.lo[c, reach], self.hi[c, reach]])
            handles = [("lo", c, int(j)) for j in reach] + [("hi", c, int(j)) for j in reach]
            return tot, handles
        T = self._path_totals(c)
        cuts = self.path[c]
        return T[cuts], [("path", c, int(j)) for j in cuts]

    def endpoint_utils(self, c):
        """Utility totals of the lists behind endpoints(c), same order."""
        if c <= self.c_dp:
            reach = np.flatnonzero(np.isfinite(self.lo[c]))
            return np.concatenate([self.lo_u[c, reach], self.hi_u[c, reach]])
        j = np.arange(c + 1)
        T = self.uprefix[c - j] + (self.uprefix[self.N] - self.uprefix[self.N - j])
        return T[self.path[c]]

    def intervals(self, c):
        """Merged [low, high] intervals of attainable totals at count c (for the certificate)."""
        if c <= self.c_dp:
            reach = np.flatnonzero(np.isfinite(self.lo[c]))
            lo, hi = self.lo[c, reach], self.hi[c, reach]
        else:
            T = self._path_totals(c)
            cuts = self.path[c]
            lo, hi = T[cuts[:-1]], T[cuts[1:]]
        order = np.argsort(lo, kind="stable")
        lo, hi = lo[order], hi[order]
        merged_lo, merged_hi = [lo[0]], [hi[0]]
        for l, h in zip(lo[1:], hi[1:]):
            if l <= merged_hi[-1] + 1e-12:
                merged_hi[-1] = max(merged_hi[-1], h)
            else:
                merged_lo.append(l); merged_hi.append(h)
        return np.array(merged_lo), np.array(merged_hi)

    def positions(self, handle):
        kind, c, j = handle
        if kind == "path":
            return self._path_positions(c, j)
        return self._backtrack(kind, c, j)

    def mask(self, handle):
        msk = np.zeros(self.N, bool)
        msk[self.positions(handle)] = True
        return msk

    def top_total(self, c):
        return float(self.prefix[self.N] - self.prefix[self.N - c])

    def bottom_total(self, c):
        return float(self.prefix[c])


def _rect_lp(l0, h0, a, l1, h1, b, F):
    """Minimum |x/a - y/b| over the rectangles [l0,h0] x [l1,h1] clipped by x + y >= F (vectorised)."""
    pts = []
    for x, y in ((l0, l1), (l0, h1), (h0, l1), (h0, h1)):
        ok = x + y >= F - _TOL
        pts.append((np.where(ok, x, np.nan), np.where(ok, y, np.nan)))
    for x in (l0, h0):                     # the floor line meets a vertical edge
        y = F - x
        ok = (y >= l1 - _TOL) & (y <= h1 + _TOL)
        pts.append((np.where(ok, x, np.nan), np.where(ok, y, np.nan)))
    for y in (l1, h1):                     # ... or a horizontal edge
        x = F - y
        ok = (x >= l0 - _TOL) & (x <= h0 + _TOL)
        pts.append((np.where(ok, x, np.nan), np.where(ok, y, np.nan)))
    g = np.stack([x / a - y / b for x, y in pts])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        gmin, gmax = np.nanmin(g, axis=0), np.nanmax(g, axis=0)
    val = np.where((gmin <= 0) & (gmax >= 0), 0.0, np.minimum(np.abs(gmin), np.abs(gmax)))
    return np.where(np.isnan(gmin), np.inf, val)


def _lp_target(l0, h0, a, l1, h1, b, F, vals):
    """Over the rectangle pairs whose LP value equals the minimum, the point of largest
    total x + y with |x/a - y/b| <= that minimum (the note's Round: among minimisers
    maximise x0 + x1). Returns (L, x*, y*)."""
    L = float(vals.min())
    best = None
    for i, j in zip(*np.nonzero(vals <= L + 1e-12)):
        lo0, hi0, lo1, hi1 = float(l0[i]), float(h0[i]), float(l1[j]), float(h1[j])
        for x, y in ((hi0, min(hi1, b * (hi0 / a + L))), (min(hi0, a * (hi1 / b + L)), hi1)):
            if y < max(lo1, b * (x / a - L)) - _TOL or x < max(lo0, a * (y / b - L)) - _TOL:
                continue
            if x + y < F - _TOL:
                continue
            if best is None or x + y > best[0] + 1e-12:
                best = (x + y, x, y)
    return L, (None if best is None else (best[1], best[2]))


def _bracket(tot, handles, target):
    """Indices of the endpoints nearest below and above a target total."""
    order = np.argsort(tot, kind="stable")
    j = int(np.searchsorted(tot[order], target - _TOL))
    out = []
    if j > 0:
        out.append(int(order[j - 1]))
    if j < len(order):
        out.append(int(order[j]))
    return out


def _single_swaps(p, msk, direction):
    """All (selected i, unselected j) swaps that move the total in `direction` (+1 up, -1 down):
    returns arrays (i, j, delta) with delta the change in total."""
    sel, uns = np.flatnonzero(msk), np.flatnonzero(~msk)
    if len(sel) == 0 or len(uns) == 0:
        return np.empty(0, int), np.empty(0, int), np.empty(0)
    delta = p[uns][None, :] - p[sel][:, None]
    keep = delta > 1e-12 if direction > 0 else delta < -1e-12
    ii, jj = np.nonzero(keep)
    return sel[ii], uns[jj], delta[ii, jj]


def _walk(p, msk, target_total, direction):
    """Move the list by swaps toward target_total without passing it (direction +1: raise the
    total, lowest selected for highest unselected first; -1: lower it). Returns (mask stopping
    just before the target, mask of the single swap that passes it, or None)."""
    msk = msk.copy()
    tot = float(p[msk].sum())
    passing = None
    while True:                                                    # big steps first
        sel, uns = np.flatnonzero(msk), np.flatnonzero(~msk)
        if len(sel) == 0 or len(uns) == 0:
            break
        i, j = (sel[0], uns[-1]) if direction > 0 else (sel[-1], uns[0])
        d = p[j] - p[i]
        if (direction > 0 and d <= 1e-12) or (direction < 0 and d >= -1e-12):
            break
        if (direction > 0 and tot + d <= target_total + _TOL) or (direction < 0 and tot + d >= target_total - _TOL):
            msk[i], msk[j] = False, True
            tot += d
        else:
            break
    ii, jj, dd = _single_swaps(p, msk, direction)                 # then the finest single step
    if len(dd):
        new = tot + dd
        stay = new <= target_total + _TOL if direction > 0 else new >= target_total - _TOL
        if stay.any():
            best = np.argmax(np.where(stay, new * direction, -np.inf))
            msk[ii[best]], msk[jj[best]] = False, True
            tot = float(new[best])
            ii, jj, dd = _single_swaps(p, msk, direction)
            new = tot + dd
            stay = new <= target_total + _TOL if direction > 0 else new >= target_total - _TOL
        over = ~stay
        if len(dd) and over.any():
            best = np.argmin(np.where(over, new * direction, np.inf))
            passing = msk.copy()
            passing[ii[best]], passing[jj[best]] = False, True
    return msk, passing


def _exchange(groups, masks, counts, k, F, separate=False):
    """Final exchange rule on an allocation given as one boolean mask per group.
    Returns (masks, disparity, utility, improved). separate: the floor F is on the
    groups' utility arrays (u) rather than on the score the walk moves along."""
    tot = [float(g.p[m].sum()) for g, m in zip(groups, masks)]
    util = [float(g.u[m].sum()) for g, m in zip(groups, masks)]
    means = [tot[g] / counts[g] for g in (0, 1)]
    best = (abs(means[0] - means[1]), -(util[0] + util[1]), masks)
    hi_g, lo_g = (0, 1) if means[0] >= means[1] else (1, 0)
    v = means[hi_g]
    G, B = groups[hi_g], groups[lo_g]
    t, cB = counts[hi_g], counts[lo_g]
    candidates = []
    if B.top_total(cB) / cB >= v - _TOL:                           # the lower group can reach v
        stop, passing = _walk(B.p, masks[lo_g], v * cB, +1)
        for mB in (stop, passing):
            if mB is not None:
                mG = masks[hi_g]
                candidates.append((mG, mB))
    else:                                                          # lower group to its top list, higher one down to A/t
        mB = np.zeros(B.N, bool); mB[B.N - cB:] = True
        q = B.top_total(cB) / cB
        A = max(G.bottom_total(t), t * q) if separate else max(G.bottom_total(t), t * q, F - cB * q)
        stop, passing = _walk(G.p, masks[hi_g], A, -1)
        for mG in (stop, passing):
            if mG is not None:
                candidates.append((mG, mB))
    improved = False
    for mG, mB in candidates:
        new = [None, None]
        new[hi_g], new[lo_g] = mG, mB
        tg, tb = float(G.p[mG].sum()), float(B.p[mB].sum())
        ug, ub = float(G.u[mG].sum()), float(B.u[mB].sum())
        if ug + ub < F - _TOL or mG.sum() != t or mB.sum() != cB:
            continue
        d, u = abs(tg / t - tb / cB), ug + ub
        if d < best[0] - 1e-12 or (abs(d - best[0]) <= 1e-12 and u > -best[1] + 1e-12):
            best = (d, -u, new)
            improved = True
    return best[2], best[0], -best[1], improved


def split_penalty(a, b, n0, n1, bounds, M=1.0, w=0.0):
    """P(c) of the learned-needs note (Algorithm 2): B(c) + w sqrt(1/c0 + 1/c1) with
    B(c) = min(M, b0 sqrt(n0/c0) + b1 sqrt(n1/c1)); bounds = (b0, b1) are per-group
    RMSE bounds on the predicted need, M the range of the need. Returns (P, B)."""
    b0, b1 = bounds
    B = min(float(M), b0 * sqrt(n0 / a) + b1 * sqrt(n1 / b))
    return B + w * sqrt(1.0 / a + 1.0 / b), B


def _partners_separate(x, xu, ys, yus, pos, F, window=64):
    """Candidate partner positions (into ys, sorted by need total) for each endpoint x when
    the floor is on the utility: the feasible positions within `window` of the equal-means
    position, plus the feasible lists of largest and smallest need total. Returns
    (cand_pos, valid) of shape (C, len(x))."""
    E1 = len(ys)
    offs = np.arange(-window, window)
    cp = pos[:, None] + offs[None, :]
    ok = (cp >= 0) & (cp < E1)
    cpc = np.clip(cp, 0, E1 - 1)
    feas = ok & (xu[:, None] + yus[cpc] >= F - _TOL)
    su = np.sort(yus)
    cnt = E1 - np.searchsorted(su, F - xu - _TOL, side="left")       # feasible partners per x
    ou = np.argsort(-yus, kind="stable")
    pmax, pmin = np.maximum.accumulate(ou), np.minimum.accumulate(ou)
    has = cnt >= 1
    ext_hi = np.where(has, pmax[np.maximum(cnt, 1) - 1], 0)
    ext_lo = np.where(has, pmin[np.maximum(cnt, 1) - 1], 0)
    cand = np.concatenate([cpc, ext_hi[:, None], ext_lo[:, None]], axis=1).T
    valid = np.concatenate([feas, has[:, None], has[:, None]], axis=1).T
    return cand, valid


def solve_interval(groups, probabilities, needs, k, utility_requirement, *, minima=(1, 1),
                   resolution=None, exchange=True, certificate=True, penalties=None, candidates="lp"):
    """Algorithm 2 (interval rounding) with the final exchange rule.
    groups: two index lists. When needs equal probabilities (binary need, mu = p) this is
    Algorithm 2 of the note with its guarantee; otherwise the tables are built on the need
    and the floor is checked on the probability (see the module docstring).
    Returns (sorted selected indices or None if infeasible, info) with the disparity,
    utility, split (count for group 0), resolution m, the bound of Theorem 5, the LP
    certificate (a lower bound on the integral optimum), the per-split table and timings.
    penalties: optional list of {"name", "b": (b0, b1), "M", "w"}; for each, the split
    is chosen by predicted disparity + split_penalty (Algorithm 2 of the learned-needs
    note) over the same candidates, reported in info["penalised"] with its own lower
    bound L_P = min_c (L_c + P(c)); the plain answer is unchanged.
    candidates: "lp" (default: per split, only the endpoints bracketing the highest-utility
    optimum of the split LP, the note's Round lines 4-6), "endpoints" (the endpoint pairs
    nearest to equal means) or "both" (the better of the two per split)."""
    util = np.asarray(probabilities, dtype=np.float64)
    p = np.asarray(needs, dtype=np.float64)                        # the score: the need
    separate = not np.allclose(util, p, atol=1e-9)
    g0, g1 = (np.asarray(g, dtype=np.int64) for g in groups)
    n0, n1 = len(g0), len(g1)
    l0, l1 = minima
    F = float(utility_requirement)
    started = perf_counter()
    m = _resolution(resolution, k)
    R = float(max(np.ptp(p[g0]) if n0 else 0.0, np.ptp(p[g1]) if n1 else 0.0))
    r = F / k
    bound = (R + min(R, max(r - float(p.min()), 0.0))) / (2 * m)
    a_min, a_max = max(l0, k - n1), min(n0, k - l1)
    info = {"m": m, "R": R, "bound": bound, "splits": 0, "candidates": 0, "states": 0,
            "certificate": np.inf, "exchange_improved": False, "table": [], "penalised": [], "lp_candidate_won": 0,
            "separate": separate}
    penalties = list(penalties or [])
    if a_min > a_max:
        return None, {**info, "disparity": np.inf, "utility": 0.0, "split": None, "seconds": perf_counter() - started}

    if R <= 0.0:                                                   # every list has the same disparity: best utility
        best = None
        for a in range(a_min, a_max + 1):
            u = np.sort(util[g0])[::-1][:a].sum() + np.sort(util[g1])[::-1][:k - a].sum()
            if u >= F - _TOL and (best is None or u > best[0]):
                best = (u, a)
        if best is None:
            return None, {**info, "disparity": np.inf, "utility": 0.0, "split": None, "seconds": perf_counter() - started}
        u, a = best
        sel = np.concatenate([g0[np.argsort(-util[g0], kind="stable")[:a]], g1[np.argsort(-util[g1], kind="stable")[:k - a]]])
        sel = sorted(int(i) for i in sel)
        d = abs(p[g0].mean() - p[g1].mean()) if n0 and n1 else 0.0
        return sel, {**info, "disparity": d, "utility": float(u), "split": a, "certificate": d,
                     "seconds": perf_counter() - started}

    M = 2 * m * k
    j = np.arange(M + 1, dtype=np.float64)
    z = k * R * (j / M + j * (j - 1) / (2 * M * M))
    G = [_Group(g0, p[g0], k, m, R, z, a_max, util[g0]), _Group(g1, p[g1], k, m, R, z, k - a_min, util[g1])]
    t_build = perf_counter() - started
    info["states"] = G[0].n_states + G[1].n_states

    best = None                                                    # (disparity, -utility, a, masks)
    n_cand = 0
    table = []                                                     # per feasible split: (a, d, u, L_c, masks)
    for a in range(a_min, a_max + 1):
        b = k - a
        x, hx = G[0].endpoints(a)
        y, hy = G[1].endpoints(b)
        xu, yu = (G[0].endpoint_utils(a), G[1].endpoint_utils(b)) if separate else (x, y)
        if xu.max() + yu.max() < F - _TOL:
            continue
        info["splits"] += 1
        order = np.argsort(y, kind="stable")
        ys, yus = y[order], yu[order]
        pos = np.searchsorted(ys, b * x / a)                       # nearest to equal means
        if separate:
            cand_pos, valid = _partners_separate(x, xu, ys, yus, pos, F)
        else:
            start = np.searchsorted(ys, F - x - _TOL)              # first feasible partner for each x
            cand_pos = np.stack([np.maximum(pos - 1, start), np.maximum(pos, start)])
            valid = cand_pos < len(ys)
            cand_pos = np.minimum(cand_pos, len(ys) - 1)
        gap = np.abs(x[None, :] / a - ys[cand_pos] / b)
        utl = xu[None, :] + yus[cand_pos]
        gap = np.where(valid, gap, np.inf)
        n_cand += int(valid.sum())
        if not np.isfinite(gap).any():
            continue
        flat = np.lexsort((-utl.ravel(), np.round(gap.ravel(), 12)))[0]
        row, col = divmod(int(flat), len(x))
        if not valid[row, col]:
            continue
        d, u = float(gap[row, col]), float(utl[row, col])
        masks = [G[0].mask(hx[col]), G[1].mask(hy[order[cand_pos[row, col]]])]
        if candidates == "lp" and not separate:
            d, u, masks = np.inf, 0.0, None
        elif exchange:
            masks, d, u, imp = _exchange(G, masks, (a, b), k, F, separate)
            info["exchange_improved"] = info["exchange_improved"] or imp
        # the LP of this split over the merged intervals: its value L_c (a lower bound) and the
        # highest-utility optimum, bracketed by real endpoints (the note's Round, lines 4-6);
        # needs the floor in score units, so only when the need is the probability
        Lc, target = np.nan, None
        if not separate:
            l0i, h0i = G[0].intervals(a)
            l1i, h1i = G[1].intervals(b)
            Lc, target = _lp_target(l0i, h0i, a, l1i, h1i, b, F,
                                    _rect_lp(l0i[:, None], h0i[:, None], a, l1i[None, :], h1i[None, :], b, F))
        if target is not None and candidates != "endpoints":
            xs, ys = target
            alt = None
            for i0 in _bracket(x, hx, xs):
                for i1 in _bracket(y, hy, ys):
                    if x[i0] + y[i1] < F - _TOL:
                        continue
                    d2, u2 = abs(x[i0] / a - y[i1] / b), x[i0] + y[i1]
                    if alt is None or (round(d2, 12), -u2) < (round(alt[0], 12), -alt[1]):
                        alt = (d2, u2, [G[0].mask(hx[i0]), G[1].mask(hy[i1])])
            if alt is not None:
                m2 = alt[2]
                d2, u2 = alt[0], alt[1]
                if exchange:
                    m2, d2, u2, imp = _exchange(G, m2, (a, b), k, F)
                    info["exchange_improved"] = info["exchange_improved"] or imp
                if (round(d2, 12), -u2) < (round(d, 12), -u):
                    info["lp_candidate_won"] += 1
                    d, u, masks = d2, u2, m2
        if masks is None:
            continue
        table.append((a, d, u, Lc, masks))
        if best is None or d < best[0] - 1e-12 or (abs(d - best[0]) <= 1e-12 and u > -best[1] + 1e-12):
            best = (d, -u, a, masks)
    info["candidates"] = n_cand
    info["table"] = [{"split": a, "disparity": d, "utility": u, "lower": Lc} for a, d, u, Lc, _ in table]
    info["certificate"] = np.nan if separate else min((t[3] for t in table), default=np.inf)
    t_search = perf_counter() - started - t_build

    def lists(masks):
        return sorted(int(i) for i in np.concatenate([G[0].idx[masks[0]], G[1].idx[masks[1]]]))

    for pen in penalties:                                          # Algorithm 2 of the learned-needs note
        M_, w_ = pen.get("M", 1.0), pen.get("w", 0.0)
        P = {a: split_penalty(a, k - a, n0, n1, pen["b"], M_, w_) for a, *_ in table}
        out = {"name": pen.get("name", "penalised"), "b": tuple(pen["b"]), "M": M_, "w": w_, "selected": None,
               "disparity": np.inf, "utility": 0.0, "split": None, "lower": np.inf, "penalty": np.nan, "B": np.nan}
        if table:
            a, d, u, Lc, masks = min(table, key=lambda t: (round(t[1] + P[t[0]][0], 12), -t[2], t[0]))
            out.update({"selected": lists(masks), "disparity": d, "utility": u, "split": a,
                        "penalty": P[a][0], "B": P[a][1],
                        "lower": min(t[3] + P[t[0]][0] for t in table)})
        if best is not None:
            out["penalty_at_plain"], out["B_at_plain"] = P[best[2]]
        info["penalised"].append(out)

    info.update({"seconds": perf_counter() - started, "seconds_build": t_build, "seconds_search": t_search})
    if best is None:
        return None, {**info, "disparity": np.inf, "utility": 0.0, "split": None}
    d, neg_u, a, masks = best
    info.update({"disparity": d, "utility": -neg_u, "split": a})
    return lists(masks), info
