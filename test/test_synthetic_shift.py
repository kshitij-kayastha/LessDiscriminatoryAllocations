"""The shift rule: one linear need function, groups differing in feature mean and sd; regression models."""
import numpy as np
import pytest

from src.synthetic import CONTINUOUS_RULES, Setting, fit_models, generate, noisy_labels, observe, predict_needs


def test_group_moments_and_floor():
    rng = np.random.default_rng(0)
    st = Setting(rule="shift", need_means=(3.0, 2.0), need_sds=(1.0, 0.5))
    f = generate(st, 100_000, rng)
    mu, g = f["expected_need"].to_numpy(), f["group"].to_numpy()
    assert abs(mu[g == 0].mean() - 3.0) < 0.03 and abs(mu[g == 1].mean() - 2.0) < 0.02
    assert abs(mu[g == 0].std() - 1.0) < 0.03 and abs(mu[g == 1].std() - 0.5) < 0.02
    assert mu.min() >= 0.0 and (mu == 0.0).mean() < 0.01            # the rare negative value is floored
    assert np.array_equal(f["true_need"].to_numpy(), mu)            # observed exactly without outcome noise
    assert np.array_equal(f["p_true"].to_numpy(), mu)               # utility = need
    assert f["true_need"].dtype == float
    assert st.tag() == "shift_d-2_q-0.5_means-3-2_sds-1-0.5"
    assert "shift" in CONTINUOUS_RULES


def test_outcome_noise_and_quadratic():
    rng = np.random.default_rng(1)
    st = Setting(rule="shift", outcome_sd=0.3, quad=0.1)
    f = generate(st, 50_000, rng)
    mu, h = f["expected_need"].to_numpy(), f["true_need"].to_numpy()
    assert not np.array_equal(h, mu) and h.min() >= 0.0
    assert abs(np.std(h - mu) - 0.3) < 0.03
    assert "quad-0.1" in st.tag() and "osd-0.3" in st.tag()


def test_regression_exact_without_noise_and_biased_with_it():
    st = Setting(rule="shift", need_means=(3.0, 2.0), need_sds=(1.0, 0.5))
    rng = np.random.default_rng(2)
    train, pool = generate(st, 2000, rng), generate(st, 3000, rng)
    models, levels = fit_models(train, st, 4, rng)
    assert levels is None and len(models) == 4
    P, MU = predict_needs(models, levels, pool, st)
    assert P.shape == (4, 3000) and np.array_equal(P, MU) and not np.shares_memory(P, MU)
    err = MU - pool["expected_need"].to_numpy()                          # a linear model on a linear truth:
    assert np.sqrt((err ** 2).mean()) < 0.01 and np.abs(err).max() < 0.05   # exact up to the few floored training points
    noisy = Setting(**{**st.__dict__, "feature_noise": 1.0})
    rng = np.random.default_rng(3)
    train = observe(generate(noisy, 2000, rng), noisy, rng)
    pool = observe(generate(noisy, 3000, rng), noisy, rng)
    models, levels = fit_models(train, noisy, 3, rng)
    _, MU = predict_needs(models, levels, pool, noisy)
    err = MU - pool["expected_need"].to_numpy()
    g = pool["group"].to_numpy()
    assert err[:, g == 0].mean() < -0.1 and err[:, g == 1].mean() > 0.1    # shrinkage: group-correlated bias
    assert MU.min() >= 0.0


def test_label_noise_resamples_and_other_methods_refused():
    st = Setting(rule="shift", label_noise=0.5)
    rng = np.random.default_rng(4)
    y = rng.normal(2, 0.5, 1000)
    z = noisy_labels(y, st, rng)
    assert (z != y).mean() > 0.4 and set(z) <= set(y)
    with pytest.raises(ValueError):
        fit_models(generate(st, 200, rng), Setting(rule="shift", model_method="sgd"), 2, rng)
