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
  group_logit  binary, like logit but each group has its own sigmoid:
               P(h = 1 | x, g) = sigmoid(a_g + scales[g] * (x_0 + x_1) / sqrt 2) with a_g
               set so group g has positive rate rates[g] (same features for both
               groups, group-specific labelling function)
  group_count  integer 0..bound from the same group-specific sigmoid: h ~ Binomial(bound,
               prob_g(x)), mu = bound * prob_g(x), p = P(h >= 1) = 1 - (1 - prob_g)^bound;
               with bound 2 the realised need is 0, 1 or 2 with probabilities
               (1-prob)^2, 2 prob (1-prob), prob^2

Noise knobs (Kshitij, 8 Dec): `feature_noise` adds N(0, sigma^2) measurement
error to every feature the MODEL sees (training and evaluation; the true need
still follows the clean features), `label_noise` flips (binary) or resamples
(count) a share of the training labels. Both make the predictions worse in a
controlled way.

`cap` (Shahin, 11 Dec): with cap = m at most m people of group 1 have any need
(the m highest mu are kept, the rest set to 0), whatever n and k are. The fair
optimum then gives group 1 a constant m slots however large k gets: the
"unnatural" instance where one rounding mistake costs 1/m for good. cap = 0 is
the default rule, where the needy count grows with n; a cap growing like sqrt n
sits in between. `generate_pool` draws each cohort separately so the cap holds
per cohort.

Models: logistic regression on the features (never the group unless asked) fit
on a training sample, then a Rashomon-style set of `models` predictions made
by one of the four model-generation methods of the allocation-multiplicity
paper (`model_method`):
  bootstrap  refit on bootstrap resamples of the training sample (default)
  perturb    perturb the fitted coefficients with Gaussian noise and keep the
             models whose validation log-loss is within 0.01 of the fit
  sgd        stochastic gradient descent with a different data order per
             seed, one model per epoch after a burn-in, 0.01 filter measured
             from the best SGD model (the paper's per-method reference)
  subsets    refit on random feature subsets, same 0.01 filter (only
             meaningful with d > 2; with d = 2 nearly every subset fails) For binary need the qualification
probability p = P(h >= 1) and the expected need mu coincide; for counts a
multinomial logistic regression gives both.

    from src.synthetic import generate, fit_bootstrap_models
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import log_loss

RULES = ("feature", "linear", "coin", "group_shift", "noisy", "logit", "count", "group_logit", "group_count", "shift")
COUNT_RULES = ("count", "group_count")   # integer need 0..bound, multinomial models
CONTINUOUS_RULES = ("shift",)             # real-valued need, regression models, need = utility
MODEL_METHODS = ("bootstrap", "perturb", "sgd", "subsets")
RASHOMON_EPS = 0.01   # validation log-loss slack of the paper


@dataclass
class Setting:
    rule: str = "linear"
    d: int = 2
    q: float = 0.5                 # P(group = 1)
    rate: float = 0.5              # feature / linear / noisy / coin: positive rate
    rates: tuple = (0.3, 0.7)      # group_shift / group_logit / group_count: positive rate per group
    eta: float = 0.0               # noisy: label flip probability
    scale: float = 1.0             # logit: slope on the standardised index
    scales: tuple = (1.0, 1.0)     # group_logit / group_count: slope per group
    bound: int = 5                 # count: maximum need
    shift: tuple = (0.0, 0.0)      # count: added to the linear index per group
    include_group: bool = False    # give the model the group as a feature
    feature_noise: float = 0.0     # sd of measurement error on the model's features
    label_noise: float = 0.0       # share of training labels flipped / resampled
    model_method: str = "bootstrap"
    cap: int = 0                   # > 0: at most this many group-1 people have need (the "unnatural" instance)
    need_means: tuple = (2.0, 2.0)  # shift: mean of the need per group (sets the feature mean)
    need_sds: tuple = (0.5, 0.5)    # shift: sd of the need per group (sets the feature sd)
    quad: float = 0.0              # shift: need = z + quad * z^2 on the standardised index z (0 = linear)
    outcome_sd: float = 0.0        # shift: realised need = expected need + N(0, outcome_sd^2), floored at 0
    model_degree: int = 1          # shift: polynomial degree of the regression model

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
        if self.rule in ("group_logit", "group_count"):
            parts.append(f"rates-{self.rates[0]:g}-{self.rates[1]:g}_scales-{self.scales[0]:g}-{self.scales[1]:g}")
        if self.rule == "group_count":
            parts.append(f"bound-{self.bound}")
        if self.rule == "shift":
            parts.append(f"means-{self.need_means[0]:g}-{self.need_means[1]:g}_sds-{self.need_sds[0]:g}-{self.need_sds[1]:g}")
            if self.quad:
                parts.append(f"quad-{self.quad:g}")
            if self.outcome_sd:
                parts.append(f"osd-{self.outcome_sd:g}")
            if self.model_degree != 1:
                parts.append(f"mdeg-{self.model_degree}")
        if self.include_group:
            parts.append("withgroup")
        if self.feature_noise:
            parts.append(f"noise-{self.feature_noise:g}")
        if self.label_noise:
            parts.append(f"lnoise-{self.label_noise:g}")
        if self.model_method != "bootstrap":
            parts.append(f"method-{self.model_method}")
        if self.cap:
            parts.append(f"cap-{self.cap}")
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
    if r == "shift":   # groups differ only in their features; one need function for everyone
        # x_j ~ N(m_g, s_g^2) per feature, z = (x_0 + x_1) / sqrt 2 ~ N(sqrt2 m_g, s_g^2), need = z + quad z^2:
        # with quad = 0 the need of group g has mean need_means[g] and sd need_sds[g] exactly
        means = np.asarray(setting.need_means, float) / np.sqrt(2.0)
        sds = np.asarray(setting.need_sds, float)
        x = means[group][:, None] + sds[group][:, None] * x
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
    elif r in ("group_logit", "group_count"):   # same features, group-specific sigmoid
        a = np.array([logit_intercept(setting.rates[g], setting.scales[g]) for g in (0, 1)])
        sc = np.asarray(setting.scales, float)
        prob = _sigmoid(a[group] + sc[group] * (x[:, 0] + x[:, 1]) / np.sqrt(2.0))
        mu = prob if r == "group_logit" else setting.bound * prob
    elif r == "shift":
        z = (x[:, 0] + x[:, 1]) / np.sqrt(2.0)
        mu = np.maximum(z + setting.quad * z ** 2, 0.0)   # the rare negative value is floored at 0
    else:  # count
        prob = _sigmoid(x[:, 0] + x[:, 1] + np.asarray(setting.shift, float)[group])
        mu = setting.bound * prob
    if setting.cap:   # keep the cap highest-mu people of group 1 (random among ties); the rest get no need
        g1 = np.flatnonzero(group == 1)
        order = g1[np.lexsort((rng.random(len(g1)), -mu[g1]))]
        mu[order[setting.cap:]] = 0.0
    if r in COUNT_RULES:
        h = rng.binomial(setting.bound, mu / setting.bound)
        p_true = 1 - (1 - mu / setting.bound) ** setting.bound
    elif r == "shift":   # the need is observed as is (plus optional outcome noise); utility = need
        h = mu if not setting.outcome_sd else np.maximum(mu + setting.outcome_sd * rng.standard_normal(n), 0.0)
        p_true = mu
    else:
        h = (rng.random(n) < mu).astype(int)
        p_true = mu
    frame = pd.DataFrame(x, columns=[f"x_{j}" for j in range(setting.d)])
    frame.insert(0, "person_id", np.arange(n))
    frame["group"] = group
    frame["expected_need"] = mu
    frame["true_need"] = h.astype(float) if r == "shift" else h.astype(int)
    frame["p_true"] = p_true
    return frame


def generate_pool(setting, n, cohorts, rng):
    """cohorts x n people. Without a cap this is one draw of cohorts * n (same random
    stream as before); with a cap each cohort is drawn on its own so the cap holds per cohort."""
    if not setting.cap:
        return generate(setting, cohorts * n, rng)
    frames = [generate(setting, n, rng) for _ in range(cohorts)]
    pool = pd.concat(frames, ignore_index=True)
    pool["person_id"] = np.arange(len(pool))
    return pool


def feature_matrix(frame, setting):
    cols = [c for c in frame.columns if c.startswith("x_")]
    X = frame[cols].to_numpy(float)
    if setting.include_group:
        X = np.column_stack([X, frame["group"].to_numpy(float)])
    return X


def observe(frame, setting, rng):
    """The frame as the MODEL sees it: features with measurement error added
    (expected_need, true_need and p_true untouched)."""
    if not setting.feature_noise:
        return frame
    out = frame.copy()
    cols = [c for c in frame.columns if c.startswith("x_")]
    out[cols] = frame[cols].to_numpy(float) + setting.feature_noise * rng.standard_normal((len(frame), len(cols)))
    return out


def noisy_labels(y, setting, rng):
    """Training labels with a share `label_noise` flipped (binary) or redrawn uniformly (count)."""
    if not setting.label_noise:
        return y
    y = y.copy()
    hit = rng.random(len(y)) < setting.label_noise
    if setting.rule in COUNT_RULES:
        y[hit] = rng.integers(0, setting.bound + 1, hit.sum())
    elif setting.rule in CONTINUOUS_RULES:
        y[hit] = rng.choice(y, hit.sum())
    else:
        y[hit] = 1 - y[hit]
    return y


def _levels(setting):
    return np.arange(setting.bound + 1) if setting.rule in COUNT_RULES else np.array([0, 1])


class SubsetModel:
    """A fitted classifier on a subset of the feature columns."""

    def __init__(self, clf, columns):
        self.clf, self.columns = clf, list(columns)
        self.classes_ = clf.classes_

    def predict_proba(self, X):
        return self.clf.predict_proba(X[:, self.columns])


def _val_loss(clf, X, y, levels):
    proba = np.zeros((len(y), len(levels)))
    proba[:, np.searchsorted(levels, clf.classes_)] = clf.predict_proba(X)
    return log_loss(y, np.clip(proba, 1e-12, 1), labels=levels)


def fit_models(train, setting, models, rng, C=1.0):
    """`models` fitted classifiers by setting.model_method (see module doc) and
    the integer need levels they predict over. Label noise is applied to the
    training labels here."""
    X = feature_matrix(train, setting)
    if setting.rule in CONTINUOUS_RULES:   # real-valued need: bootstrapped polynomial regression, no levels
        if setting.model_method != "bootstrap":
            raise ValueError("continuous need: only the bootstrap model method is implemented")
        y = noisy_labels(train["true_need"].to_numpy(float), setting, rng)
        return _bootstrap_regression(X, y, models, rng, setting.model_degree), None
    y = noisy_labels(train["true_need"].to_numpy(int), setting, rng)
    levels = _levels(setting)
    method = setting.model_method
    if method == "bootstrap":
        return _bootstrap(X, y, models, rng, C), levels
    # the other three need a validation split for the Rashomon filter
    perm = rng.permutation(len(y))
    cut = int(0.8 * len(y))
    Xf, yf, Xv, yv = X[perm[:cut]], y[perm[:cut]], X[perm[cut:]], y[perm[cut:]]
    base = LogisticRegression(C=C, max_iter=1000).fit(Xf, yf)
    best = _val_loss(base, Xv, yv, levels)
    if method == "perturb":
        fitted = _perturb(base, Xv, yv, levels, best, models, rng)
    elif method == "sgd":
        fitted = _sgd(Xf, yf, Xv, yv, levels, best, models, rng, C)
    elif method == "subsets":
        fitted = _subsets(Xf, yf, Xv, yv, levels, best, models, rng, C, setting)
    else:
        raise ValueError(f"model_method must be one of {MODEL_METHODS}")
    return fitted, levels


def fit_bootstrap_models(train, setting, models, rng, C=1.0):
    """Kept for the older callers: the bootstrap method."""
    return fit_models(train, Setting(**{**setting.__dict__, "model_method": "bootstrap"}), models, rng, C)


def _bootstrap(X, y, models, rng, C):
    fitted = []
    for _ in range(models):
        idx = rng.integers(0, len(y), len(y))
        Xb, yb = X[idx], y[idx]
        if len(np.unique(yb)) < 2:               # degenerate resample; draw again
            continue
        clf = LogisticRegression(C=C, max_iter=1000)
        clf.fit(Xb, yb)
        fitted.append(clf)
    return fitted


def _bootstrap_regression(X, y, models, rng, degree):
    """`models` least-squares polynomial regressions of the need on the features, each on a bootstrap resample."""
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures
    fitted = []
    for _ in range(models):
        idx = rng.integers(0, len(y), len(y))
        reg = make_pipeline(PolynomialFeatures(degree, include_bias=False), LinearRegression())
        fitted.append(reg.fit(X[idx], y[idx]))
    return fitted


def _perturb(base, Xv, yv, levels, best, models, rng):
    """Gaussian noise on the coefficients, scale halved until enough perturbed
    models pass the validation filter (the paper's weight-perturbation method,
    without the adversarial direction)."""
    from copy import deepcopy
    scale = 1.0
    for _ in range(8):
        fitted = []
        for _ in range(10 * models):
            clf = deepcopy(base)
            clf.coef_ = base.coef_ + scale * np.abs(base.coef_).mean() * rng.standard_normal(base.coef_.shape)
            clf.intercept_ = base.intercept_ + scale * np.abs(base.coef_).mean() * rng.standard_normal(base.intercept_.shape)
            if _val_loss(clf, Xv, yv, levels) <= best + RASHOMON_EPS:
                fitted.append(clf)
            if len(fitted) >= models:
                return fitted
        if len(fitted) >= models // 2:   # acceptance is fine, just unlucky
            return fitted
        scale /= 2                        # too wide: shrink and retry
    return fitted


def _sgd(Xf, yf, Xv, yv, levels, best, models, rng, C, epochs=40, burn_in=10):
    """One SGD run per seed with its own shuffling; the model after each epoch
    past the burn-in is a candidate (the paper's shuffled-data-order method).
    As in the paper the slack is measured from the best model OF THIS METHOD:
    on sharp rules the near-separable logistic fit is out of SGD's reach."""
    from copy import deepcopy
    candidates = []
    for _ in range(max(5, -(-models // (epochs - burn_in)) * 2)):
        clf = SGDClassifier(loss="log_loss", alpha=1.0 / (C * len(yf)), max_iter=1, tol=None, learning_rate="constant",
                            eta0=0.1, shuffle=True, random_state=int(rng.integers(0, 2**31)), warm_start=True)
        for epoch in range(epochs):
            clf.fit(Xf, yf)
            if epoch >= burn_in:
                candidates.append((_val_loss(clf, Xv, yv, levels), deepcopy(clf)))
    reference = min(loss for loss, _ in candidates)
    kept = [clf for loss, clf in candidates if loss <= reference + RASHOMON_EPS]
    if len(kept) > models:
        kept = [kept[i] for i in sorted(rng.choice(len(kept), models, replace=False))]
    return kept


def _subsets(Xf, yf, Xv, yv, levels, best, models, rng, C, setting):
    """Random feature subsets (the group column, if given, is always kept);
    refit and keep those within the validation slack."""
    d = Xf.shape[1] - (1 if setting.include_group else 0)
    fixed = [d] if setting.include_group else []
    fitted = []
    for _ in range(20 * models):
        size = int(rng.integers(max(1, d // 2), d + 1))
        cols = sorted(rng.choice(d, size, replace=False).tolist()) + fixed
        clf = LogisticRegression(C=C, max_iter=1000).fit(Xf[:, cols], yf)
        model = SubsetModel(clf, cols)
        if _val_loss(model, Xv, yv, levels) <= best + RASHOMON_EPS:
            fitted.append(model)
        if len(fitted) >= models:
            break
    return fitted


def predict_needs(models, levels, frame, setting):
    """(M, n) arrays: qualification probability P(h >= 1) and expected need.
    Continuous need (levels None): the predicted need, floored at 0, in both slots (utility = need)."""
    X = feature_matrix(frame, setting)
    if levels is None:
        MU = np.vstack([np.maximum(reg.predict(X), 0.0) for reg in models])
        return MU.copy(), MU
    P, MU = [], []
    for clf in models:
        proba = np.zeros((len(frame), len(levels)))
        proba[:, np.searchsorted(levels, clf.classes_)] = clf.predict_proba(X)
        P.append(1.0 - proba[:, 0])
        MU.append(proba @ levels)
    return np.vstack(P), np.vstack(MU)
