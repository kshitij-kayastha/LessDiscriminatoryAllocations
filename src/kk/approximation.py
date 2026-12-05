"""Approximate least-discriminatory allocation by split LPs and rounding."""

from collections import deque
from fractions import Fraction
from functools import cache
from itertools import accumulate
from threading import Lock

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from .allocations import DPResult, _identified, _population, _positive_int, _top_positions, utility_inputs

APPROXIMATION_VERSION = "split-lp-rounding-v2"
_GUROBI_LOCK = Lock()


def approximate(person_ids, groups, needs, qualification_probs, *, k, epsilon, min_selected_per_group=1,
                lp_solver="highs"):
    """Approximate the minimum need gap, allowing fractional supplied needs.

    HiGHS and Gurobi solve the same floating-point LP. Split feasibility,
    rounding and the returned allocation's diagnostics use exact arithmetic.
    """
    if lp_solver not in ("highs", "gurobi"):
        raise ValueError("lp_solver must be highs or gurobi")
    ids, groups, probabilities = _population(person_ids, groups, needs, qualification_probs)
    top = _top_positions(probabilities, k)
    utility = utility_inputs(probabilities, int(k), epsilon, top)
    requirement = utility.value(utility.requirement)
    minimum = _positive_int("min_selected_per_group", min_selected_per_group)
    try:
        needs = tuple(Fraction(value.item() if isinstance(value, np.generic) else value) for value in needs)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Needs must be finite and nonnegative") from None
    if any(need < 0 for need in needs):
        raise ValueError("Needs must be finite and nonnegative")

    indicators = np.array([groups == 0, groups == 1])
    orders = [
        sorted(np.flatnonzero(members).tolist(), key=utility.weights.__getitem__, reverse=True)
        for members in indicators
    ]
    first = max(minimum, k - len(orders[1]))
    last = min(len(orders[0]), k - minimum)
    if first > last:
        return _identified(DPResult("infeasible", None, "group_count_requirement", requirement), ids)

    prefixes = [list(accumulate((utility.weights[i] for i in order), initial=0)) for order in orders]
    origin = min(needs)
    need_range = max(needs) - origin
    scaled = np.array([float((need - origin) / need_range) for need in needs]) if need_range else None
    best = None
    for count_0 in range(first, last + 1):
        counts = (count_0, int(k) - count_0)
        slack = prefixes[0][counts[0]] + prefixes[1][counts[1]] - utility.requirement
        if slack < 0:
            continue
        preferred = orders[0][:counts[0]] + orders[1][:counts[1]]
        if scaled is None:
            selected = tuple(sorted(preferred))
        else:
            cutoffs = [utility.weights[order[count - 1]] for order, count in zip(orders, counts)]
            losses = [abs(score - cutoffs[int(g)]) for score, g in zip(utility.weights, groups)]
            weights = _split_lp(indicators, scaled, counts, preferred, losses, slack, lp_solver)
            weights = _restore_feasibility(weights, orders, counts, utility.weights, utility.requirement)
            selected = _round(weights, groups, needs, counts, utility.weights)

        parts = [[i for i in selected if groups[i] == g] for g in (0, 1)]
        total = sum(utility.weights[i] for i in selected)
        if tuple(map(len, parts)) != counts or total < utility.requirement:
            raise ArithmeticError("Rounded allocation violates a group count or the utility floor")
        gap = abs(sum(needs[i] for i in parts[1]) / counts[1] - sum(needs[i] for i in parts[0]) / counts[0])
        if best is None or (gap, -total) < (best.disparity, -best.utility * utility.denominator):
            best = DPResult("feasible", selected, "none", requirement, utility.value(total), gap)

    if best is None:
        best = DPResult("infeasible", None, "utility_requirement", requirement)
    return _identified(best, ids)


def _split_lp(indicators, needs, counts, preferred, losses, slack, lp_solver):
    """Optimize in switch weights relative to the best-utility split allocation."""
    n = len(needs)
    baseline = np.zeros(n)
    baseline[preferred] = 1
    direction = 1 - 2 * baseline
    gap = np.where(indicators[0], -needs / counts[0], needs / counts[1])
    initial_gap = gap @ baseline
    gap *= direction
    bounds = [(0, 1)] * (n + 1)
    rows = [np.r_[gap, -1], np.r_[-gap, -1]]
    limits = [-initial_gap, initial_gap]
    if slack == 0:
        # An exact maximum-utility split can only exchange equal scores at its cutoffs.
        bounds = [(0, int(loss == 0)) for loss in losses] + [(0, 1)]
    elif slack < sum(losses):
        scale = max(slack, max(losses))
        rows.append(np.r_[[loss / scale for loss in losses], 0])
        limits.append(slack / scale)

    objective = np.r_[np.zeros(n), 1]
    equalities = np.column_stack((indicators * direction, np.zeros(2)))
    if lp_solver == "gurobi":
        solution = _solve_gurobi(objective, rows, limits, equalities, bounds, counts)
    else:
        result = linprog(
            objective, A_ub=rows, b_ub=limits, A_eq=equalities, b_eq=[0, 0],
            bounds=bounds, method="highs-ds",
            options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
        )
        if not result.success:
            raise RuntimeError(f"Approximation LP failed at group counts {counts}: {result.message}")
        solution = result.x
    return np.clip(baseline + direction * solution[:-1], 0, 1)


@cache
def _gurobi_environment():
    try:
        import gurobipy as gp
    except ModuleNotFoundError as error:
        if error.name != "gurobipy":
            raise
        raise RuntimeError("Install the Gurobi backend with uv sync --extra gurobi") from error
    env = gp.Env(params={"OutputFlag": 0, "Threads": 1, "Method": 1,
                         "FeasibilityTol": 1e-9, "OptimalityTol": 1e-9})
    return gp, env


def _solve_gurobi(objective, rows, limits, equalities, bounds, counts):
    constraints = csc_matrix(np.vstack([*rows, equalities]))
    upper = np.asarray([last for _, last in bounds], dtype=float)
    # Share one initialized environment. Gurobi environments are not thread-safe.
    with _GUROBI_LOCK:
        gp, env = _gurobi_environment()
        senses = [gp.GRB.LESS_EQUAL] * len(rows) + [gp.GRB.EQUAL] * len(equalities)
        with gp.loadModel(env=env, numvars=len(objective), numconstrs=len(senses), obj=objective, ub=upper,
                          constr_csc=(constraints.data, constraints.indices, constraints.indptr),
                          sense=senses, rhs=[*limits, *np.zeros(len(equalities))]) as model:
            model.optimize()
            if model.Status != gp.GRB.OPTIMAL:
                raise RuntimeError(f"Approximation LP failed at group counts {counts} (Gurobi status {model.Status})")
            return np.asarray(model.getAttr("X"))


def _restore_feasibility(weights, orders, counts, probabilities, requirement):
    """Correct numerical LP residuals by moving weight toward better scores."""
    weights = [int(w) if w in (0, 1) else Fraction(float(w)) for w in weights]
    for order, count in zip(orders, counts):
        missing = count - sum(weights[i] for i in order)
        if missing > 0:
            for i in order:
                amount = min(missing, 1 - weights[i])
                weights[i] += amount
                missing -= amount
                if missing == 0:
                    break
        elif missing < 0:
            for i in reversed(order):
                amount = min(-missing, weights[i])
                weights[i] -= amount
                missing += amount
                if missing == 0:
                    break

    shortfall = requirement - sum(weight * score for weight, score in zip(weights, probabilities))
    for order in orders:
        if shortfall <= 0:
            break
        receivers = (i for i in order if weights[i] < 1)
        donors = (i for i in reversed(order) if weights[i] > 0)
        receiver, donor = next(receivers, None), next(donors, None)
        while receiver is not None and donor is not None:
            gain = probabilities[receiver] - probabilities[donor]
            if gain <= 0:
                break
            amount = min(1 - weights[receiver], weights[donor], Fraction(shortfall) / gain)
            weights[receiver] += amount
            weights[donor] -= amount
            shortfall -= amount * gain
            if shortfall == 0:
                return weights
            if weights[receiver] == 1:
                receiver = next(receivers, None)
            if weights[donor] == 0:
                donor = next(donors, None)
    return weights


def _round(weights, groups, needs, counts, probabilities):
    """Preserve the signed gap until the final pair is assigned by utility."""
    fractional = deque(i for i, weight in enumerate(weights) if 0 < weight < 1)
    while len(fractional) >= 3:
        indices = [fractional.popleft() for _ in range(min(4, len(fractional)))]
        direction = _round_direction(indices, groups, needs, counts)
        if sum(probabilities[i] * change for i, change in zip(indices, direction)) < 0:
            direction = [-change for change in direction]
        step = min(
            (1 - weights[i]) / change if change > 0 else -weights[i] / change
            for i, change in zip(indices, direction) if change
        )
        for i, change in reversed(list(zip(indices, direction))):
            weights[i] += step * change
            if 0 < weights[i] < 1:
                fractional.appendleft(i)

    if fractional:
        winner = max(fractional, key=probabilities.__getitem__)
        for i in fractional:
            weights[i] = int(i == winner)
    return tuple(i for i, weight in enumerate(weights) if weight == 1)


def _round_direction(indices, groups, needs, counts):
    """Combine two within-group transfers to give zero signed-gap change."""
    anchors, transfers = {}, []
    for j, i in enumerate(indices):
        group = int(groups[i])
        anchor = anchors.setdefault(group, j)
        if j != anchor:
            gap = (2 * group - 1) * (needs[i] - needs[indices[anchor]]) / counts[group]
            transfers.append((anchor, j, gap))
    (anchor_1, j_1, first_gap), (anchor_2, j_2, second_gap) = transfers[:2]
    first_move, second_move = (second_gap, -first_gap) if first_gap else (Fraction(1), Fraction(0))
    direction = [Fraction(0)] * len(indices)
    for anchor, j, move in ((anchor_1, j_1, first_move), (anchor_2, j_2, second_move)):
        direction[anchor] -= move
        direction[j] += move
    return direction
