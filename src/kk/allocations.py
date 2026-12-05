"""Pure top-k and DP allocators with exact comparisons of stored numeric inputs."""
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from numbers import Integral

import numpy as np

BASE_SOLVER_VERSION = "exact-utility-explicit-infeasibility-v1"


@dataclass(frozen=True)
class UtilityInputs:
    weights: tuple[int, ...]
    requirement: int
    denominator: int

    def value(self, numerator):
        return Fraction(numerator, self.denominator)


@dataclass(frozen=True)
class DPResult:
    status: str
    selected: tuple[int, ...] | None
    reason: str
    utility_requirement: Fraction
    utility: Fraction | None = None
    disparity: Fraction | None = None

    @property
    def feasible(self):
        return self.status in ("optimal", "feasible")


def utility_inputs(probabilities, k, epsilon, top_k):
    """Represent the threshold sum(top-k) - k*epsilon without a float sum."""
    values = [float(p) for p in probabilities]
    eps = float(epsilon)
    if not all(isfinite(p) and 0 <= p <= 1 for p in values):
        raise ValueError("Probabilities must be finite and in [0, 1]")
    if not isfinite(eps) or eps < 0:
        raise ValueError("allocation_eps must be finite and nonnegative")
    ratios = [p.as_integer_ratio() for p in values]
    eps_num, eps_den = eps.as_integer_ratio()
    denominator = max([eps_den, *(den for _, den in ratios)])
    weights = tuple(num * (denominator // den) for num, den in ratios)
    requirement = sum(weights[i] for i in top_k) - k * eps_num * (denominator // eps_den)
    return UtilityInputs(weights, requirement, denominator)


def integer_needs(values):
    """Normalize before sums/products, avoiding fixed-width integer overflow."""
    result = []
    for value in values:
        if isinstance(value, Integral):
            number = int(value)
        else:
            number = float(value)
            if not isfinite(number) or not number.is_integer():
                raise ValueError("DP needs must be finite integers (use scaled integers for fractional needs)")
            number = int(number)
        if number < 0:
            raise ValueError("DP needs must be nonnegative")
        result.append(number)
    return result


def better_gap(numerator, denominator, utility, best):
    """Compare rational disparity, then exact utility; retain first complete tie."""
    if best is None:
        return True
    best_numerator, best_denominator, best_utility = best
    left, right = numerator * best_denominator, best_numerator * denominator
    return left < right or (left == right and utility > best_utility)


def parse_selection(value):
    """CSV converter: blank/null means no allocation, never an empty selection."""
    from ast import literal_eval
    if value is None or (isinstance(value, str) and value.strip() in ("", "None", "null")):
        return None
    return literal_eval(value) if isinstance(value, str) else value


SOLVER_VERSION = f"{BASE_SOLVER_VERSION}:multi-rate-v1"
_PAIR_BLOCK_ENTRIES = 262_144


@dataclass(frozen=True)
class AllocationResult(DPResult):
    """IDs are public; selected positions and exact values support saved diagnostics."""
    person_ids: tuple = ()

    @property
    def selected_ids(self):
        return None if self.selected is None else tuple(self.person_ids[i] for i in self.selected)

    def as_binary(self):
        if self.selected is None:
            return None
        allocation = np.zeros(len(self.person_ids), dtype=np.int8)
        allocation[list(self.selected)] = 1
        return allocation


def person_index(person_ids):
    """Build one ID-to-position map without coercing mixed ID types."""
    try:
        positions = {pid: i for i, pid in enumerate(person_ids)}
        if len(positions) != len(person_ids) or any(pid is None or pid != pid for pid in positions):
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError("Person IDs must be unique and nonmissing") from None
    return positions


def _population(person_ids, groups, needs, probabilities):
    ids = tuple(pid.item() if isinstance(pid, np.generic) else pid for pid in person_ids)
    person_index(ids)
    groups, probabilities = np.asarray(groups), np.asarray(probabilities)
    if groups.shape != (len(ids),) or probabilities.shape != (len(ids),) or np.shape(needs) != (len(ids),):
        raise ValueError("Provide one group, need, and probability per person in the same order")
    if not np.isin(groups, [0, 1]).all():
        raise ValueError("Group labels must be 0 or 1")
    return ids, groups, probabilities


def _identified(result, person_ids):
    return AllocationResult(result.status, result.selected, result.reason, result.utility_requirement, result.utility, result.disparity, person_ids)


def _top_positions(probabilities, k):
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)) or not 1 <= k <= len(probabilities):
        raise ValueError("Selection count must be an integer between one and the cohort size")
    return tuple(_probability_order(probabilities)[:k].tolist())


def _probability_order(probabilities):
    # Convert integer scores before negation to avoid unsigned wraparound.
    scores = np.asarray(probabilities)
    if scores.dtype.kind != "f":
        scores = scores.astype(float)
    return np.argsort(-scores, kind="stable")


def top_k(person_ids, groups, needs, qualification_probs, *, k, epsilon=0):
    """Select the k largest probabilities; ties retain input order."""
    ids, groups, probabilities = _population(person_ids, groups, needs, qualification_probs)
    selected = _top_positions(probabilities, k)
    utility = utility_inputs(probabilities, k, epsilon, selected)
    result = DPResult("optimal", selected, "none", utility.value(utility.requirement), utility.value(sum(utility.weights[i] for i in selected)))
    return _identified(result, ids)


def dp(person_ids, groups, needs, qualification_probs, *, k, epsilon, min_selected_per_group=1):
    """Minimize the selected groups' need gap under the existing utility constraint."""
    ids, groups, probabilities = _population(person_ids, groups, needs, qualification_probs)
    top = _top_positions(probabilities, k)
    positions = [np.flatnonzero(groups == g).tolist() for g in (0, 1)]
    result = _solve_dp(positions, probabilities, needs, k, allocation_eps=epsilon, top_k=top, min_selected_per_group=min_selected_per_group)
    return _identified(result, ids)


def dp_rates(person_ids, groups, needs, qualification_probs, counts, *, epsilon, min_selected_per_group=1):
    """Solve several admission counts while reusing the same group tables."""
    ids, groups, probabilities = _population(person_ids, groups, needs, qualification_probs)
    counts = list(counts)
    if any(isinstance(k, (bool, np.bool_)) for k in counts):
        raise ValueError("Admission counts must be integers")
    positions = [np.flatnonzero(groups == g).tolist() for g in (0, 1)]
    solved = solve_rates(positions, probabilities, needs, counts, allocation_eps=epsilon, min_selected_per_group=min_selected_per_group)
    return {k: _identified(result, ids) for k, result in solved.items()}


def _group_tables(indices, probabilities, needs, max_count):
    """Maximize utility for each (count, integer need sum), keeping first ties."""
    tables = [{} for _ in range(max_count + 1)]
    tables[0][0] = (0, 0)
    for processed, i in enumerate(indices, start=1):
        need, probability, bit = needs[i], probabilities[i], 1 << i
        for count in range(min(processed, max_count), 0, -1):
            current = tables[count]
            for previous_sum, (previous_utility, previous_mask) in tables[count - 1].items():
                need_sum = previous_sum + need
                utility = previous_utility + probability
                incumbent = current.get(need_sum)
                if incumbent is None or utility > incumbent[0]:
                    current[need_sum] = (utility, previous_mask | bit)
    return tables


def _best_mask(tables, group_sizes, k, utility_requirement, min_selected_per_group=1):
    """Exact rational disparity and utility comparisons in bounded NumPy blocks.

    Python integers are used whenever a fixed-width sum or product could overflow.
    Traversal order breaks complete ties identically in serial and parallel runs.
    """
    best, best_mask = None, None
    minimum = min_selected_per_group
    for count_0 in range(max(minimum, k - group_sizes[1]), min(group_sizes[0], k - minimum) + 1):
        count_1 = k - count_0
        table_0, table_1 = tables[0][count_0], tables[1][count_1]
        if not table_0 or not table_1:
            continue
        states_0, states_1 = list(table_0.values()), list(table_1.values())
        sums_0, sums_1 = list(table_0), list(table_1)
        limit = np.iinfo(np.int64).max
        need_dtype = (np.int64 if max(sums_0) * count_1 + max(sums_1) * count_0 <= limit else object)
        utility_bound = max(s[0] for s in states_0) + max(s[0] for s in states_1)
        utility_dtype = (np.int64 if utility_bound <= limit and -limit <= utility_requirement <= limit else object)
        sums_0, sums_1 = np.asarray(sums_0, dtype=need_dtype), np.asarray(sums_1, dtype=need_dtype)
        utilities_0 = np.asarray([s[0] for s in states_0], dtype=utility_dtype)
        utilities_1 = np.asarray([s[0] for s in states_1], dtype=utility_dtype)
        rows_per_block = max(1, _PAIR_BLOCK_ENTRIES // len(states_1))
        denominator = count_0 * count_1
        for start in range(0, len(states_0), rows_per_block):
            stop = min(start + rows_per_block, len(states_0))
            utilities = utilities_0[start:stop, None] + utilities_1[None, :]
            valid = utilities >= utility_requirement
            if not valid.any():
                continue
            gaps = np.abs(sums_0[start:stop, None] * count_1 - sums_1[None, :] * count_0)
            numerator = int(gaps[valid].min())
            tied = valid & (gaps == numerator)
            utility = int(utilities[tied].max())
            if better_gap(numerator, denominator, utility, best):
                flat_index = int(np.flatnonzero(tied & (utilities == utility))[0])
                row, column = divmod(flat_index, len(states_1))
                best = (numerator, denominator, utility)
                best_mask = states_0[start + row][1] | states_1[column][1]
    return best_mask


def _solve_dp(groups, probabilities, needs, k, *, allocation_eps, top_k, min_selected_per_group=1):
    """Return an optimal DPResult or explicit infeasibility; never substitute OPT."""
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= len(probabilities):
        raise ValueError("Selection count must be between one and the cohort size")
    minimum = _positive_int("min_selected_per_group", min_selected_per_group)
    needs = integer_needs(needs)
    utility = utility_inputs(probabilities, k, allocation_eps, top_k)
    requirement = utility.value(utility.requirement)
    if 2 * minimum > k or any(len(group) < minimum for group in groups):
        return DPResult("infeasible", None, "group_count_requirement", requirement)
    tables = [_group_tables(group, utility.weights, needs, min(len(group), k - minimum))
              for group in groups]
    mask = _best_mask(tables, [len(group) for group in groups], k, utility.requirement, minimum)
    if mask is None:
        return DPResult("infeasible", None, "utility_requirement", requirement)
    selected = []
    while mask:
        bit = mask & -mask
        selected.append(bit.bit_length() - 1)
        mask ^= bit
    selected_set = set(selected)
    parts = [[i for i in group if i in selected_set] for group in groups]
    gap = abs(Fraction(sum(needs[i] for i in parts[0]), len(parts[0]))
              - Fraction(sum(needs[i] for i in parts[1]), len(parts[1])))
    return DPResult("optimal", tuple(selected), "none", requirement,
                          utility.value(sum(utility.weights[i] for i in selected)), gap)


def _positive_int(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def solve_rates(groups, probabilities, needs, counts, *, allocation_eps, top_by_k=None, min_selected_per_group=1):
    counts = sorted(set(counts))
    if not counts or any(not isinstance(k, (int, np.integer)) or not 1 <= k <= len(probabilities)
                         for k in counts):
        raise ValueError("Admission counts must be integers between one and the cohort size")
    minimum = _positive_int("min_selected_per_group", min_selected_per_group)
    needs = integer_needs(needs)
    if top_by_k is None:
        order = _probability_order(probabilities).tolist()
        top_by_k = {k: order[:k] for k in counts}
    utilities = {k: utility_inputs(probabilities, k, allocation_eps, top_by_k[k]) for k in counts}
    feasible_counts = [k for k in counts if k >= 2 * minimum and all(len(g) >= minimum for g in groups)]
    tables = None
    if feasible_counts:
        largest = max(feasible_counts)
        tables = [_group_tables(group, utilities[largest].weights, needs,
                                min(len(group), largest - minimum)) for group in groups]
    results = {}
    for k in counts:
        utility = utilities[k]
        requirement = utility.value(utility.requirement)
        if k not in feasible_counts:
            results[k] = DPResult("infeasible", None, "group_count_requirement", requirement)
            continue
        mask = _best_mask(tables, [len(g) for g in groups], k, utility.requirement, minimum)
        if mask is None:
            results[k] = DPResult("infeasible", None, "utility_requirement", requirement)
            continue
        selected = []
        while mask:
            bit = mask & -mask
            selected.append(bit.bit_length() - 1)
            mask ^= bit
        selected_set = set(selected)
        parts = [[i for i in group if i in selected_set] for group in groups]
        gap = abs(Fraction(sum(needs[i] for i in parts[0]), len(parts[0]))
                  - Fraction(sum(needs[i] for i in parts[1]), len(parts[1])))
        results[k] = DPResult("optimal", tuple(selected), "none", requirement,
                                   utility.value(sum(utility.weights[i] for i in selected)), gap)
    return results
