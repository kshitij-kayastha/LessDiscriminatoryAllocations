"""Simple synthetic populations for the allocation experiments (plan of 4 Dec 2026).

Every person has d standard-normal features x, a group drawn with P(group 1) = q,
a true expected need mu (known, because we generate it) and a realised integer
need h. Need rules, from simplest up:

  feature      binary, h = 1[x_0 > c] with c set so the positive rate is `rate`
  linear       binary, h = 1[x_0 + x_1 > c], same rate knob
  coin         binary, coin with P(1) = rate, independent of x (not learnable)
  group_shift  binary, h = 1[x_0 > c_g] with c_g chosen so group g has positive
               rate rates[g] (default 0.3 / 0.7: group 1 needs more)
  noisy        binary, the linear rule with each label flipped w.p. eta
  logit        binary, P(h = 1 | x) = sigmoid(a + scale * (x_0 + x_1) / sqrt 2) with
               a set so the positive rate is `rate`; `scale` is the signal
               strength (small = noisy labels, large = the linear step rule),
               and a logistic regression on x is well specified, unlike noisy

With binary need and an accurate model, disparity is zero whenever both groups
have more needy people than the resource reaches (everyone selected has need
1), so the informative binary settings have rate near k/n or label noise.
  count        integer 0..bound, h ~ Binomial(bound, sigmoid(x_0 + x_1 + shift_g)),
               mu = bound * sigmoid(...) is fractional (the DP needs rounding)

Models: logistic regression on the features (never the group unless asked) fit
on a training sample, then refit on `models` bootstrap resamples to give a
Rashomon-style set of predictions. For binary need the qualification
probability p = P(h >= 1) and the expected need mu coincide; for counts a
multinomial logistic regression gives both.

    from src.synthetic import generate, fit_bootstrap_models
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

RULES = ("feature", "linear", "coin", "group_shift", "noisy", "logit", "count")


@dataclass
class Setting:
    rule: str = "linear"
    d: int = 2
    q: float = 0.5                 # P(group = 1)
    rate: float = 0.5              # feature / linear / noisy / coin: positive rate
    rates: tuple = (0.3, 0.7)      # group_shift: positive rate per group
    eta: float = 0.0               # noisy: label flip probability
    scale: float = 1.0             # logit: slope on the standardised index
    bound: int = 5                 # count: maximum need
    shift: tuple = (0.0, 0.0)      # count: added to the linear index per group
    include_group: bool = False    # give the model the group as a feature

    def tag(self):
        parts = [self.rule, f"d-{self.d}", f"q-{self.q:g}"]
        if self.rule in ("feature", "linear", "noisy", "coin", "logit"):
            parts.append(f"rate-{self.rate:g}")
        if self.rule == "group_shift":
            parts.append(f"rates-{self.rates[0]:g}-{self.rates[1]:g}")
        if self.rule == "noisy":
            parts.append(f"eta-{self.eta:g}")
        if self.rule == "logit":
            parts.append(f"scale-{self.scale:g}")
        if self.rule == "count":
            parts.append(f"bound-{self.bound}_shift-{self.shift[0]:g}-{self.shift[1]:g}")
        if self.include_group:
            parts.append("withgroup")
        return "_".join(parts)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def logit_intercept(rate, scale):
    """a such that E[sigmoid(a + scale * Z)] = rate for Z standard normal."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    weights = weights / weights.sum()
    return brentq(lambda a: weights @ _sigmoid(a + scale * nodes) - rate, -30, 30)


def generate(setting, n, rng):
    """One population of n people as a DataFrame: person_id, x_0..x_{d-1},
    group, expected_need (true mu), true_need (realised h), p_true (P(h >= 1))."""
    if setting.rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    x = rng.standard_normal((n, setting.d))
    group = (rng.random(n) < setting.q).astype(int)
    r = setting.rule
    cut1 = -norm.ppf(setting.rate)                 # P(x_0 > cut1) = rate
    cut2 = -np.sqrt(2.0) * norm.ppf(setting.rate)  # x_0 + x_1 ~ N(0, 2)
    if r == "feature":
        mu = (x[:, 0] > cut1).astype(float)
    elif r == "linear":
        mu = (x[:, 0] + x[:, 1] > cut2).astype(float)
    elif r == "coin":
        mu = np.full(n, setting.rate)
    elif r == "group_shift":
        cut = -norm.ppf(np.asarray(setting.rates, float))      # P(x_0 > cut_g) = rates[g]
        mu = (x[:, 0] > cut[group]).astype(float)
    elif r == "noisy":
        clean = (x[:, 0] + x[:, 1] > cut2).astype(float)
        mu = (1 - setting.eta) * clean + setting.eta * (1 - clean)
    elif r == "logit":
        a = logit_intercept(setting.rate, setting.scale)
        mu = _sigmoid(a + setting.scale * (x[:, 0] + x[:, 1]) / np.sqrt(2.0))
    else:  # count
        prob = _sigmoid(x[:, 0] + x[:, 1] + np.asarray(setting.shift, float)[group])
        mu = setting.bound * prob
    if r == "count":
        h = rng.binomial(setting.bound, mu / setting.bound)
        p_true = 1 - (1 - mu / setting.bound) ** setting.bound
    else:
        h = (rng.random(n) < mu).astype(int)
        p_true = mu
    frame = pd.DataFrame(x, columns=[f"x_{j}" for j in range(setting.d)])
    frame.insert(0, "person_id", np.arange(n))
    frame["group"] = group
    frame["expected_need"] = mu
    frame["true_need"] = h.astype(int)
    frame["p_true"] = p_true
    return frame


def feature_matrix(frame, setting):
    cols = [c for c in frame.columns if c.startswith("x_")]
    X = frame[cols].to_numpy(float)
    if setting.include_group:
        X = np.column_stack([X, frame["group"].to_numpy(float)])
    return X


def fit_bootstrap_models(train, setting, models, rng, C=1.0):
    """Fit `models` logistic regressions on bootstrap resamples of `train`.
    Returns a list of fitted sklearn models and the integer need levels they
    predict over (0/1 for binary rules, 0..bound for counts)."""
    X = feature_matrix(train, setting)
    y = train["true_need"].to_numpy(int)
    levels = np.arange(setting.bound + 1) if setting.rule == "count" else np.array([0, 1])
    fitted = []
    for _ in range(models):
        idx = rng.integers(0, len(train), len(train))
        Xb, yb = X[idx], y[idx]
        if len(np.unique(yb)) < 2:               # degenerate resample; draw again
            continue
        clf = LogisticRegression(C=C, max_iter=1000)
        clf.fit(Xb, yb)
        fitted.append(clf)
    return fitted, levels


def predict_needs(models, levels, frame, setting):
    """(M, n) arrays: qualification probability P(h >= 1) and expected need."""
    X = feature_matrix(frame, setting)
    P, MU = [], []
    for clf in models:
        proba = np.zeros((len(frame), len(levels)))
        proba[:, np.searchsorted(levels, clf.classes_)] = clf.predict_proba(X)
        P.append(1.0 - proba[:, 0])
        MU.append(proba @ levels)
    return np.vstack(P), np.vstack(MU)
