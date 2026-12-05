"""Pure measurements of predictions, individual allocations, and allocation sets."""
import hashlib
import numpy as np
from .allocations import person_index, utility_inputs


def selection_positions(selected_ids, person_ids):
    """Resolve IDs against a cohort; never treat an ID as an array position."""
    return _selection_positions(selected_ids, person_index(person_ids))


def _selection_positions(selected_ids, positions):
    if selected_ids is None:
        return None
    selected = list(selected_ids)
    if len(set(selected)) != len(selected):
        raise ValueError("Selected IDs must be unique")
    try:
        return np.fromiter((positions[pid] for pid in selected), dtype=np.intp, count=len(selected))
    except KeyError:
        raise ValueError("Every selected ID must belong to the cohort") from None


def absolute_disparity(selected_ids, person_ids, groups, true_needs):
    """Absolute selected-group mean need difference, evaluated on the supplied truth."""
    if np.shape(groups) != (len(person_ids),) or np.shape(true_needs) != (len(person_ids),):
        raise ValueError("Provide one group and true need per person")
    if not np.isin(groups, [0, 1]).all():
        raise ValueError("Group labels must be 0 or 1")
    return disparity(true_needs, groups, selection_positions(selected_ids, person_ids))


def selection_disagreement(first, second, person_ids):
    """Fraction of the cohort whose allocation decision differs."""
    positions = person_index(person_ids)
    first = _selection_positions(first, positions)
    second = _selection_positions(second, positions)
    return disagreement(first, second, len(person_ids))


def replacement_fraction(first, second, k):
    """Fraction of selected slots replaced, for equal-size allocations."""
    if first is None or second is None:
        return np.nan
    if len(first) != k or len(second) != k or k <= 0:
        raise ValueError("Replacement fraction requires two allocations of size k > 0")
    return 1 - len(set(first) & set(second)) / k


def mean_selected(values, selected):
    if selected is None or not len(selected):
        return np.nan
    return float(np.asarray(values)[list(selected)].mean())


def selected_group_counts(groups, selected):
    if selected is None:
        return [None, None]
    selected_groups = np.asarray(groups)[list(selected)]
    return [int(np.count_nonzero(selected_groups == g)) for g in (0, 1)]


def rmse(predictions, truth):
    return root_mean_squared_error(np.asarray(predictions) - np.asarray(truth))


def mean_squared_error(errors):
    """Mean squared residual; errors are prediction minus truth."""
    return float(np.mean(np.asarray(errors) ** 2))


def root_mean_squared_error(errors):
    # Keep sqrt before float conversion to preserve float32 rounding.
    return float(np.sqrt(np.mean(np.asarray(errors) ** 2)))


def mean_absolute_error(errors):
    return float(np.mean(abs(np.asarray(errors))))


def mean_error(errors):
    return float(np.asarray(errors).mean())


def error_rate(errors):
    """Fraction of residuals (or error flags) that are nonzero."""
    return float(np.mean(np.asarray(errors) != 0))


def disparity(needs, groups, selected):
    if selected is None:
        return np.nan
    selected = list(selected)
    selected_needs, selected_groups = np.asarray(needs)[selected], np.asarray(groups)[selected]
    parts = [selected_needs[selected_groups == g] for g in (0, 1)]
    return float(abs(parts[0].mean() - parts[1].mean())) if all(len(p) for p in parts) else np.nan


def disagreement(selected, other, n):
    if selected is None or other is None:
        return np.nan
    return len(set(selected).symmetric_difference(other)) / n


def binary_entropy(p):
    """Shannon entropy in bits of a Bernoulli(p), vectorised, 0 at p in {0,1}."""
    p = np.clip(p, 0.0, 1.0)
    out = np.zeros_like(p, dtype=float)
    m = (p > 0) & (p < 1)
    q = p[m]
    out[m] = -q * np.log2(q) - (1 - q) * np.log2(1 - q)
    return out


def allocation_matrix(allocations, person_ids):
    """Rows are allocations, columns follow person_ids; repeated rows are retained."""
    person_ids = list(person_ids)
    pos = person_index(person_ids)
    if len(allocations):
        sizes = {len(s) for s in allocations if s is not None}
        if any(s is None for s in allocations) or len(sizes) != 1 or 0 in sizes:
            raise ValueError("Supply feasible, nonempty allocations with the same admission count")
    matrix = np.zeros((len(allocations), len(person_ids)), dtype=np.float64)
    for i, selected in enumerate(allocations):
        matrix[i, _selection_positions(selected, pos)] = 1.0
    return matrix


def selection_probabilities(matrix):
    """Per-person frequencies from allocation_matrix; no observations gives NaN."""
    matrix = np.asarray(matrix, dtype=np.float64)
    return matrix.mean(axis=0) if len(matrix) else np.full(matrix.shape[1], np.nan)


def pairwise_overlaps(matrix):
    """Intersection sizes for unordered pairs, excluding each row's self-pair."""
    matrix = np.asarray(matrix, dtype=np.float64)
    intersections = matrix @ matrix.T
    return intersections[np.triu_indices(len(matrix), k=1)]


def _pairwise_difference(overlaps, k):
    return float(np.mean(1.0 - overlaps / k)) if len(overlaps) else 0.0


def _pairwise_consistency(overlaps, n, k):
    return float(np.mean((n - 2 * k + 2 * overlaps) / n)) if len(overlaps) else 1.0


def pairwise_difference(allocations, person_ids):
    """Mean fraction of selected slots replaced between allocation pairs."""
    matrix = allocation_matrix(allocations, person_ids)
    return _pairwise_difference(pairwise_overlaps(matrix), int(matrix[0].sum())) if len(matrix) else np.nan


def pairwise_consistency(allocations, person_ids):
    """Mean fraction of people receiving the same decision across pairs."""
    matrix = allocation_matrix(allocations, person_ids)
    return _pairwise_consistency(pairwise_overlaps(matrix), matrix.shape[1], int(matrix[0].sum())) if len(matrix) else np.nan


def heterozygosity(probabilities):
    """Mean 2p(1-p) for per-person selection frequencies."""
    p = np.asarray(probabilities)
    return _mean(2 * p * (1 - p))


def selection_entropy(probabilities):
    p = np.asarray(probabilities)
    return np.nan if np.isnan(p).any() else _mean(binary_entropy(p))


def share_chance_ge_10pct(probabilities):
    p = np.asarray(probabilities)
    return np.nan if np.isnan(p).any() else _mean(p >= 0.10)


def _qualified_mask(mask, n):
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (n,):
        raise ValueError("Provide one qualification flag per person")
    return mask


def _exclusion_rate(never_selected, mask=None):
    return _mean(never_selected if mask is None else never_selected[mask])


def systemic_exclusion(allocations, person_ids, mask=None):
    """Fraction never selected, measured over all people or a population mask."""
    if mask is not None:
        mask = _qualified_mask(mask, len(person_ids))
    matrix = allocation_matrix(allocations, person_ids)
    return _exclusion_rate(~matrix.any(axis=0), mask) if len(matrix) else np.nan


def systemic_exclusion_all(allocations, person_ids):
    return systemic_exclusion(allocations, person_ids)


def systemic_exclusion_qualified(allocations, person_ids, qualified_mask):
    mask = _qualified_mask(qualified_mask, len(person_ids))
    return systemic_exclusion(allocations, person_ids, mask)


def num_unique_allocations(allocations):
    return len({frozenset(selected) for selected in allocations})


def cohort_metrics(selected_lists, people_ids, qualified_mask):
    """Collect metrics while preparing frequencies and pairwise overlaps once."""
    people_ids = list(people_ids)
    qualified_mask = _qualified_mask(qualified_mask, len(people_ids))
    matrix = allocation_matrix(selected_lists, people_ids)
    m, n = matrix.shape
    if m == 0:
        return {"num_models": 0, "num_unique_allocations": 0, "k": np.nan,
                **{name: np.nan for name in ("pairwise_difference", "pairwise_consistency", "heterozygosity",
                    "selection_entropy", "share_chance_ge_10pct", "systemic_exclusion_all",
                    "systemic_exclusion_qualified")}}
    k = int(matrix[0].sum())
    overlaps = pairwise_overlaps(matrix)
    p = selection_probabilities(matrix)
    never = p == 0
    return {
        "num_models": m, "num_unique_allocations": num_unique_allocations(selected_lists), "k": k,
        "pairwise_difference": _pairwise_difference(overlaps, k),
        "pairwise_consistency": _pairwise_consistency(overlaps, n, k),
        "heterozygosity": heterozygosity(p),
        "selection_entropy": selection_entropy(p),
        "share_chance_ge_10pct": share_chance_ge_10pct(p),
        "systemic_exclusion_all": _exclusion_rate(never),
        "systemic_exclusion_qualified": _exclusion_rate(never, qualified_mask),
    }


def replacement_error_metrics(raw, integer, truth, base_raw, base_integer, effective_q):
    row = {}
    for prefix, values, baseline in (("raw", raw, base_raw), ("dp", integer, base_integer)):
        error = values - truth
        mse = mean_squared_error(error)
        base_mse = mean_squared_error(baseline - truth)
        row.update({f"{prefix}_mse": mse, f"{prefix}_rmse": np.sqrt(mse),
                    f"{prefix}_mae": mean_absolute_error(error),
                    f"{prefix}_expected_mse": effective_q * base_mse,
                    f"{prefix}_rms_reference": np.sqrt(effective_q * base_mse)})
    return row


def structured_error_metrics(integer, truth, baseline, groups, scores, effective_q):
    error = integer - truth
    sse = sum(int(e) ** 2 for e in error)
    group_sse = [sum(int(e) ** 2 for e in error[groups == g]) for g in (0, 1)]
    return dict(dp_mse=sse / len(truth), dp_rmse=np.sqrt(sse / len(truth)),
                dp_mae=mean_absolute_error(error), mean_error=mean_error(error),
                squared_error=sse, n_changed=int(np.count_nonzero(error)),
                changed_fraction=float(np.mean(error != 0)),
                error_signature=hashlib.sha256(np.sort(error).tobytes()).hexdigest(),
                input_signature=hashlib.sha256(integer.tobytes()).hexdigest(),
                dp_expected_mse=effective_q * mean_squared_error(baseline - truth),
                group_0_mse=group_sse[0] / int(np.sum(groups == 0)),
                group_1_mse=group_sse[1] / int(np.sum(groups == 1)),
                group_1_error_share=group_sse[1] / sse if sse else np.nan,
                population_error_gap=float(error[groups == 1].mean() - error[groups == 0].mean()),
                error_weighted_score=float(np.dot(error.astype(float) ** 2, scores) / sse) if sse else np.nan)


def allocation_metrics(truth, groups, probabilities, needs, result, oracle, top, k, epsilon, qualifications):
    selected = result.selected 
    inputs = utility_inputs(probabilities, k, epsilon, top)
    counts = selected_group_counts(groups, selected)
    feasible = selected is not None
    utility = float(result.utility) / k if feasible else np.nan
    opt_utility = float(inputs.value(sum(inputs.weights[i] for i in top))) / k
    return dict(
        selected_count_0=counts[0], selected_count_1=counts[1],
        absolute_disparity=disparity(truth, groups, selected), 
        estimated_disparity=disparity(needs, groups, selected),
        selection_disagreement=replacement_fraction(selected, oracle.selected, k),
        expected_utility=utility, utility_loss=opt_utility - utility,
        realized_utility=mean_selected(qualifications, selected),
        utility_requirement=float(result.utility_requirement) / k,
        exact_utility_valid=bool(result.utility >= result.utility_requirement) if feasible else False,
    )


def selected_error_metrics(truth, groups, needs, selected, estimated_disparity):
    counts = selected_group_counts(groups, selected)
    error = np.asarray(needs) - truth
    fields = ("signed_error_gap", "absolute_error_gap", "input_signed_gap", "true_signed_gap",
              "admitted_rmse", "admitted_error_share", "rmse_amplification", "disparity_bound")
    row = {field: np.nan for field in fields}
    if selected is not None and all(counts):
        parts = [[i for i in selected if groups[i] == g] for g in (0, 1)]
        error_gap = float(error[parts[1]].mean() - error[parts[0]].mean())
        error_rmse = root_mean_squared_error(error.astype(float))
        coefficient = float(np.sqrt(len(truth) * (1 / counts[0] + 1 / counts[1])))
        sse = float(np.dot(error.astype(float), error))
        selected_error = error[list(selected)].astype(float)
        row.update(signed_error_gap=error_gap, absolute_error_gap=abs(error_gap),
                   input_signed_gap=float(np.asarray(needs)[parts[1]].mean() - np.asarray(needs)[parts[0]].mean()),
                   true_signed_gap=float(truth[parts[1]].mean() - truth[parts[0]].mean()),
                   admitted_rmse=root_mean_squared_error(selected_error),
                   admitted_error_share=float(np.dot(selected_error, selected_error) / sse) if sse else np.nan,
                   rmse_amplification=coefficient,
                   disparity_bound=estimated_disparity + error_rmse * coefficient)
    return row


def prediction_metrics(needs, probabilities):
    from sklearn.metrics import log_loss
    predicted = (probabilities > 0.5).astype(np.int8)
    errors = predicted != needs
    rate = error_rate(errors)
    positive, negative = needs == 1, needs == 0
    fp, fn = int((predicted[negative] == 1).sum()), int((predicted[positive] == 0).sum())
    return dict(n=len(needs), errors=int(errors.sum()), accuracy=1 - rate,
                error_rate=rate, binary_rmse=rmse(predicted, needs),
                probability_rmse=rmse(probabilities, needs),
                log_loss=float(log_loss(needs, probabilities, labels=[0, 1])),
                false_positives=fp, false_negatives=fn,
                false_positive_rate=fp / int(negative.sum()) if negative.any() else np.nan,
                false_negative_rate=fn / int(positive.sum()) if positive.any() else np.nan)


def multiclass_prediction_metrics(probabilities, true_needs, predictions):
    """Absolute predictive metrics; the probability loss is shared by both rules."""
    probabilities = np.asarray(probabilities, dtype=float)
    truth = np.asarray(true_needs)
    if truth.shape != (len(probabilities),) or not np.isin(truth, np.arange(probabilities.shape[1])).all():
        raise ValueError("Provide one integer true need from 0 through B per prediction")
    truth = truth.astype(int)
    loss = float(-np.log(np.maximum(probabilities[np.arange(len(truth)), truth], np.finfo(float).eps)).mean())
    raw_rmse = rmse(predictions["expected_need"], truth)
    rows = []
    for rule, column in [("rounded_mean", "rounded_expected_need"), ("argmax", "argmax_need")]:
        estimates = predictions[column]
        accuracy = float(np.mean(estimates == truth))
        rows.append(dict(prediction_rule=rule,
                         n_people=len(truth),
                         loss=loss,
                         accuracy=accuracy,
                         rmse=rmse(estimates, truth),
                         mismatch_rate=error_rate(estimates != truth),
                         raw_expected_need_rmse=raw_rmse
                         ))
    return rows


def _mean(values, *, skipna=False):
    values = np.asarray(values)
    if skipna:
        values = values[~np.isnan(values)]
    return float(values.mean()) if len(values) else np.nan


def need_allocation_metrics(people, pred, selected, oracle, feasible, *, need_bound, k):
    """Measure aligned arrays supplied as column-name mappings."""
    h = np.asarray(people["true_need"])
    g = np.asarray(people["group"])
    p = np.asarray(people["utility_score"])
    error = np.asarray(pred["final_error"])
    estimate = np.asarray(pred["estimated_need"])
    selected = np.asarray(selected, dtype=int)
    oracle_ids = oracle["selected"]
    true_d = disparity(h, g, selected)
    oracle_d = disparity(h, g, oracle_ids)
    utility = _mean(p[selected])
    out = dict(
        need_rmse=root_mean_squared_error(error), need_mae=mean_absolute_error(error),
        need_bias=mean_error(error), actual_error_rate=error_rate(error),
        attempted_error_rate=_mean(pred["attempted_error"], skipna=True),
        lower_clipped_rate=_mean(pred["lower_clipped"], skipna=True),
        upper_clipped_rate=_mean(pred["upper_clipped"], skipna=True),
        above_bound_rate=_mean(pred["above_bound"], skipna=True),
        effective_dp_bound=max(need_bound, int(estimate.max())),
        true_disparity=true_d, estimated_disparity=disparity(estimate, g, selected),
        oracle_disparity=oracle_d, excess_true_disparity=true_d-oracle_d,
        true_disparity_minus_opt=true_d-disparity(h, g, oracle["top_k_selected"]),
        replaced_fraction=(1 - len(set(selected) & set(oracle_ids))/k if feasible and oracle["feasible"] else np.nan),
        utility=utility,
        utility_loss_vs_top_k=oracle["top_k_utility"]-utility,
        need_bias_at_zero=_mean(error[h == 0]),
        need_bias_at_bound=_mean(error[h == need_bound]),
        zero_true_disparity=float(true_d == 0) if np.isfinite(true_d) else np.nan,
    )
    for group in (0, 1):
        ids = selected[g[selected] == group]
        out[f"selected_count_{group}"] = len(ids) if feasible else np.nan
        out[f"need_bias_group_{group}"] = _mean(error[g == group])
        out[f"selected_bias_group_{group}"] = _mean(error[ids])
    return out


def synthetic_allocation_metrics(truth, groups, needs, result, opt, oracle, k):
    selected = result.selected
    counts = selected_group_counts(groups, selected)
    return dict(absolute_disparity=disparity(truth, groups, selected),
                estimated_disparity=disparity(needs, groups, selected),
                mean_utility=float(result.utility / k), utility_loss=float((opt.utility - result.utility) / k),
                selected_true_need=mean_selected(truth, selected),
                selected_count_0=counts[0], selected_count_1=counts[1],
                disagreement_with_opt=disagreement(selected, opt.selected, len(truth)),
                disagreement_with_oracle=disagreement(selected, oracle, len(truth)),
                same_as_opt=float(set(selected) == set(opt.selected)))


def binary_group_metrics(truth, groups, predicted):
    errors = predicted != truth
    rows = []
    for g in (0, 1):
        mask = groups == g
        neg, pos = mask & (truth == 0), mask & (truth == 1)
        rows.append(dict(group=g, n=int(mask.sum()), true_need_rate=float(truth[mask].mean()),
                         binary_rmse=float(np.sqrt(errors[mask].mean())),
                         false_positive_rate=float(predicted[neg].mean()) if neg.any() else np.nan,
                         false_negative_rate=float((1 - predicted[pos]).mean()) if pos.any() else np.nan))
    return rows
