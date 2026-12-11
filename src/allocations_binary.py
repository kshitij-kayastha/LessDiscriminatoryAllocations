"""The O(n log n) binary-need allocator of LLDAV2, Proposition 2.

Setting: binary need, so the expected need mu equals the qualification
probability p, and ZERO utility tolerance (epsilon = 0). Every allocation with
the maximum utility sum(top-k p) must take everyone whose p is strictly above
the k-th largest value q, drop everyone strictly below q, and fill the r
remaining slots from the candidates tied at q. Writing b_g, s_g for the count
and p-sum of the compulsory candidates of group g and t_g for its tied
candidates, the selected mean of group g is (s_g + j_g q) / (b_g + j_g) when
j_g tied candidates are taken from it, so the gap is a function of the single
integer j_0 in [max(0, r - t_1), min(t_0, r)]. Enumerate it (at most n + 1
values), keep the smallest gap, break ties toward OPT's own split.

With continuous predicted probabilities there are no ties, r = 0 and the
answer is OPT. The method only has room to move when p takes repeated values:
the true mu of the step rules (0 or 1), a model with few distinct outputs, or
probabilities rounded to a grid (`decimals`). Rounding is a crude tolerance:
two people whose p differ by less than the grid are treated as equal.

Exact arithmetic throughout (Fractions of the float probabilities), as in
Kshitij's src/kk code. Returns his AllocationResult so the callers that read
.selected (positions), .utility and .disparity need no changes.

    from src.allocations_binary import binary_zero_tolerance
    res = binary_zero_tolerance(ids, group, p, k=25)
"""

from fractions import Fraction

import numpy as np

from src.kk.allocations import DPResult, _identified, _population, _probability_order


def binary_zero_tolerance(person_ids, groups, qualification_probs, *, k, min_selected_per_group=1, decimals=None):
    ids, groups, probabilities = _population(person_ids, groups, qualification_probs, qualification_probs)
    p = np.asarray(probabilities, float)
    if decimals is not None:
        p = np.round(p, int(decimals))
    n = len(p)
    if not 1 <= k <= n:
        raise ValueError("k must be between 1 and n")
    order = _probability_order(p)                      # descending, stable
    q = p[order[k - 1]]
    exact = [Fraction(*float(v).as_integer_ratio()) for v in p]
    above = p > q
    tied = p == q
    b = [int(np.sum(above & (groups == g))) for g in (0, 1)]
    s = [sum((exact[i] for i in np.flatnonzero(above & (groups == g))), Fraction(0)) for g in (0, 1)]
    t = [int(np.sum(tied & (groups == g))) for g in (0, 1)]
    r = k - b[0] - b[1]
    qf = Fraction(*float(q).as_integer_ratio())
    utility = s[0] + s[1] + r * qf
    requirement = utility                              # epsilon = 0

    # OPT's split: the tied candidates it takes are the first r in input order
    opt_tied = [i for i in order[:k] if tied[i]]
    j0_opt = int(np.sum(groups[opt_tied] == 0))

    best = None
    for j0 in range(max(0, r - t[1]), min(t[0], r) + 1):
        j1 = r - j0
        counts = (b[0] + j0, b[1] + j1)
        if counts[0] < min_selected_per_group or counts[1] < min_selected_per_group:
            continue
        if counts[0] == 0 or counts[1] == 0:
            continue                                   # a group mean would be undefined
        means = [(s[g] + jg * qf) / counts[g] for g, jg in ((0, j0), (1, j1))]
        gap = abs(means[0] - means[1])
        key = (gap, abs(j0 - j0_opt))
        if best is None or key < best[0]:
            best = (key, j0, j1)
    if best is None:
        return _identified(DPResult("infeasible", None, "no tie split meets the per-group minimum", requirement), ids)
    _, j0, j1 = best
    selected = list(np.flatnonzero(above))
    for g, jg in ((0, j0), (1, j1)):
        selected.extend(np.flatnonzero(tied & (groups == g))[:jg].tolist())
    selected = tuple(sorted(int(i) for i in selected))
    reason = "none" if r == 0 else f"{r} tied slots at p={q:g}: group 0 gets {j0}, group 1 gets {j1} (OPT: {j0_opt})"
    return _identified(DPResult("optimal", selected, reason, requirement, utility, best[0][0]), ids)
