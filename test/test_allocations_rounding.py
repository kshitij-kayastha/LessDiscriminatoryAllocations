"""Run: uv run --with pytest python -m pytest test/test_allocations_rounding.py -q

Interval rounding (Algorithm 2 of the monotone-rounding note) must return a
feasible allocation whose disparity lies between the brute-force optimum and
optimum + bound, with the LP certificate below the optimum, and must reproduce
the note's worked examples (pages 1 and 11).
"""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.allocations_rounding import solve_interval  # noqa: E402
from src.allocations_approx import solve_approx  # noqa: E402
from test.test_allocations_milp import brute_force, evaluate, floor_and_topk  # noqa: E402


def random_binary_cohort(rng, n, levels=None):
    group = np.array([0] * (n // 2) + [1] * (n - n // 2))
    rng.shuffle(group)
    groups = [np.flatnonzero(group == g).tolist() for g in (0, 1)]
    p = rng.uniform(0.01, 0.99, n) if levels is None else rng.choice(levels, n)
    return groups, p


class IntervalTests(unittest.TestCase):
    def test_two_seat_example(self):
        # page 1: scores {0.25, 0.40} and {0.20, 0.50}, one seat each, eps = 0.225: best integral disparity 0.05
        p = np.array([0.25, 0.40, 0.20, 0.50])
        groups = [[0, 1], [2, 3]]
        floor = 2 * (0.45 - 0.225)
        sel, info = solve_interval(groups, p, p, 2, floor)
        self.assertEqual(sel, [0, 2])
        self.assertAlmostEqual(info["disparity"], 0.05)
        d_bf, _ = brute_force(groups, p, p, 2, floor)
        self.assertAlmostEqual(d_bf, 0.05)

    def test_page_11_example(self):
        # k = m = 2, scores {0.18} and {0.10, 0.18, 0.26, 0.90}: the three lowest scores share a grid
        # cell, so the plain rule picks 0.26 (excess 0.08) at eps = 0.40; the exchange rule repairs it.
        p = np.array([0.18, 0.10, 0.18, 0.26, 0.90])
        groups = [[0], [1, 2, 3, 4]]
        floor = 2 * (0.54 - 0.40)
        sel, info = solve_interval(groups, p, p, 2, floor, resolution=2, exchange=False)
        self.assertEqual(sel, [0, 3])
        self.assertAlmostEqual(info["disparity"], 0.08)
        sel, info = solve_interval(groups, p, p, 2, floor, resolution=2)
        self.assertEqual(sel, [0, 2])
        self.assertAlmostEqual(info["disparity"], 0.0)
        self.assertTrue(info["exchange_improved"])
        floor = 2 * (0.54 - 0.04)                       # only 0.90 is feasible: exact
        sel, info = solve_interval(groups, p, p, 2, floor, resolution=2)
        self.assertEqual(sel, [0, 4])
        self.assertAlmostEqual(info["disparity"], 0.72)

    def test_between_optimum_and_bound(self):
        rng = np.random.default_rng(3)
        for trial in range(60):
            n = int(rng.integers(6, 13))
            k = int(rng.integers(2, n))
            eps = float(rng.choice([0.0, 0.05, 0.1, 0.3]))
            groups, p = random_binary_cohort(rng, n, levels=None if trial % 3 else np.arange(0.1, 1.0, 0.1))
            floor, _ = floor_and_topk(p, k, eps)
            d_bf, u_bf = brute_force(groups, p, p, k, floor)
            for res in ("k", 2, "sqrt"):
                for exchange in (True, False):
                    with self.subTest(trial=trial, n=n, k=k, eps=eps, resolution=res, exchange=exchange):
                        sel, info = solve_interval(groups, p, p, k, floor, resolution=res, exchange=exchange)
                        if sel is None:
                            self.assertTrue(np.isinf(d_bf))
                            continue
                        self.assertFalse(np.isinf(d_bf))
                        self.assertEqual(len(sel), k)
                        self.assertEqual(len(set(sel)), k)
                        self.assertTrue(all(any(i in g for i in sel) for g in groups))
                        d, u = evaluate(sel, groups, p, p)
                        self.assertGreaterEqual(u, floor - 1e-9)
                        self.assertAlmostEqual(d, info["disparity"], places=9)
                        self.assertAlmostEqual(u, info["utility"], places=9)
                        self.assertGreaterEqual(d, d_bf - 1e-9)
                        self.assertLessEqual(d - d_bf, info["bound"] + 1e-9)
                        self.assertLessEqual(info["certificate"], d_bf + 1e-9)
                        self.assertLessEqual(info["certificate"], d + 1e-9)

    def test_path_counts_are_used_and_valid(self):
        # m = 1 makes every count >= 2 a path count
        rng = np.random.default_rng(4)
        for trial in range(20):
            n = int(rng.integers(8, 13))
            k = int(rng.integers(4, n))
            groups, p = random_binary_cohort(rng, n)
            floor, _ = floor_and_topk(p, k, 0.1)
            d_bf, _ = brute_force(groups, p, p, k, floor)
            sel, info = solve_interval(groups, p, p, k, floor, resolution=1)
            if sel is None:
                self.assertTrue(np.isinf(d_bf)); continue
            d, u = evaluate(sel, groups, p, p)
            self.assertGreaterEqual(u, floor - 1e-9)
            self.assertLessEqual(d - d_bf, info["bound"] + 1e-9)

    def test_constant_scores(self):
        p = np.full(8, 0.4)
        groups = [[0, 1, 2, 3], [4, 5, 6, 7]]
        sel, info = solve_interval(groups, p, p, 4, 1.6)
        self.assertEqual(len(sel), 4)
        self.assertAlmostEqual(info["disparity"], 0.0)

    def test_separate_needs_feasible_and_above_optimum(self):
        # needs in [0, 2] with their own qualification probability: tables on the need, floor on p;
        # the answer must meet the floor, have k people, report its own numbers, and lie at or above
        # the brute-force optimum. Also: the penalised pick (M = 2) meets the floor too.
        rng = np.random.default_rng(11)
        for trial in range(6):
            n, k = 12, 4
            groups, prob = random_binary_cohort(rng, n)
            mu = 2.0 * prob + 0.1 * rng.standard_normal(n)
            prob = np.clip(prob + 0.1 * rng.standard_normal(n), 0.01, 0.99)
            floor, _ = floor_and_topk(prob, k, 0.1)
            sel, info = solve_interval(groups, prob, mu, k, floor, penalties=[{"name": "v", "b": (0.3, 0.2), "M": 2.0, "w": 1.0}])
            with self.subTest(trial=trial):
                self.assertTrue(info["separate"])
                self.assertEqual(len(sel), k)
                d, u = evaluate(sel, groups, prob, mu)
                self.assertGreaterEqual(u, floor - 1e-9)
                self.assertAlmostEqual(d, info["disparity"], places=9)
                self.assertAlmostEqual(u, info["utility"], places=9)
                self.assertTrue(np.isnan(info["certificate"]))
                opt_d, _ = brute_force(groups, prob, mu, k, floor)
                self.assertGreaterEqual(d, opt_d - 1e-9)
                pen = info["penalised"][0]
                self.assertGreaterEqual(evaluate(pen["selected"], groups, prob, mu)[1], floor - 1e-9)

    def test_same_needs_unchanged_by_separate_mode(self):
        # when needs equal probabilities the separate-mode code path is off and info says so
        rng = np.random.default_rng(12)
        groups, p = random_binary_cohort(rng, 40)
        floor, _ = floor_and_topk(p, 6, 0.1)
        _, info = solve_interval(groups, p, p, 6, floor)
        self.assertFalse(info["separate"])
        self.assertTrue(np.isfinite(info["certificate"]))

    def test_medium_instance_against_approx(self):
        rng = np.random.default_rng(5)
        n, k = 200, 25
        groups, p = random_binary_cohort(rng, n)
        floor, _ = floor_and_topk(p, k, 0.1)
        sel, info = solve_interval(groups, p, p, k, floor)
        d, u = evaluate(sel, groups, p, p)
        self.assertGreaterEqual(u, floor - 1e-9)
        sel_a, info_a = solve_approx(groups, p, p, k, floor)
        d_a, _ = evaluate(sel_a, groups, p, p)
        self.assertLessEqual(d - info["certificate"], info["bound"] + 1e-9)
        print(f"\nn={n} k={k}: interval {d:.5f} (certificate {info['certificate']:.5f}, bound {info['bound']:.4f}, "
              f"{info['seconds']:.2f}s, {info['states']} states) vs approx {d_a:.5f} ({info_a['seconds']:.2f}s)")


if __name__ == "__main__":
    unittest.main()


import pytest
from contextlib import nullcontext


def subtests_or_plain(*args):
    return nullcontext()


# ---- learned-needs note: the penalised split choice (Algorithm 2) -------------------------

def test_split_penalty_formula():
    from src.allocations_rounding import split_penalty
    P, B = split_penalty(5, 20, 50, 200, (0.1, 0.2), M=1.0, w=0.0)
    assert B == pytest.approx(0.1 * np.sqrt(10) + 0.2 * np.sqrt(10)) and P == B
    P, B = split_penalty(5, 20, 50, 200, (0.5, 0.5), M=1.0, w=2.0)
    assert B == 1.0 and P == pytest.approx(1.0 + 2.0 * np.sqrt(1 / 5 + 1 / 20))


def test_penalised_choice_matches_theory():
    """Zero bounds reproduce the plain answer; otherwise the penalised list is a feasible
    candidate of its split, d_Z + P(c_Z) is the smallest penalised value over the splits,
    and the note's (1) gives d_Z + P(c_Z) <= L_P + rho."""
    rng = np.random.default_rng(7)
    for trial in range(40):
        n, k = int(rng.integers(12, 40)), int(rng.integers(4, 12))
        p = np.round(rng.random(n), 3)
        group = rng.integers(0, 2, n)
        if group.sum() < 2 or (1 - group).sum() < 2:
            continue
        groups = [np.flatnonzero(group == g).tolist() for g in (0, 1)]
        F = float(np.sort(p)[::-1][:k].sum() - k * 0.1)
        b = (float(rng.random() * 0.3), float(rng.random() * 0.3))
        pens = [{"name": "zero", "b": (0.0, 0.0), "M": 1.0, "w": 0.0},
                {"name": "b", "b": b, "M": 1.0, "w": 0.0},
                {"name": "bw", "b": b, "M": 1.0, "w": 0.7}]
        sel, info = solve_interval(groups, p, p, k, F, resolution="k", penalties=pens)
        if sel is None:
            assert all(o["selected"] is None for o in info["penalised"])
            continue
        zero, with_b, with_bw = info["penalised"]
        assert zero["selected"] == sel and zero["split"] == info["split"]
        table = {t["split"]: t for t in info["table"]}
        for out in (with_b, with_bw):
            with subtests_or_plain(trial, out["name"]):
                s = out["selected"]
                assert len(s) == k and p[s].sum() >= F - 1e-9
                assert 0 < group[s].sum() < k
                assert int((group[s] == 0).sum()) == out["split"]
                row = table[out["split"]]
                assert out["disparity"] == pytest.approx(row["disparity"]) and out["utility"] == pytest.approx(row["utility"])
                from src.allocations_rounding import split_penalty
                vals = [t["disparity"] + split_penalty(a, k - a, len(groups[0]), len(groups[1]), out["b"], out["M"], out["w"])[0]
                        for a, t in table.items()]
                assert out["disparity"] + out["penalty"] == pytest.approx(min(vals))
                assert out["lower"] <= out["disparity"] + out["penalty"] + 1e-9
                assert out["disparity"] + out["penalty"] <= out["lower"] + info["bound"] + 1e-9
                assert out["penalty_at_plain"] == pytest.approx(
                    split_penalty(info["split"], k - info["split"], len(groups[0]), len(groups[1]), out["b"], out["M"], out["w"])[0])


def test_split_table_brackets_bruteforce():
    """Per split: L_c <= brute-force optimum at that split <= d_c <= L_c + rho."""
    from itertools import combinations
    rng = np.random.default_rng(3)
    for trial in range(25):
        n, k = int(rng.integers(8, 14)), int(rng.integers(3, 6))
        p = np.round(rng.random(n), 3)
        group = rng.integers(0, 2, n)
        if group.sum() < 2 or (1 - group).sum() < 2:
            continue
        groups = [np.flatnonzero(group == g).tolist() for g in (0, 1)]
        F = float(np.sort(p)[::-1][:k].sum() - k * 0.1)
        sel, info = solve_interval(groups, p, p, k, F, resolution="k")
        best = {}
        for S in combinations(range(n), k):
            S = list(S)
            a = int((group[S] == 0).sum())
            if 0 < a < k and p[S].sum() >= F - 1e-9:
                d = abs(p[S][group[S] == 0].mean() - p[S][group[S] == 1].mean())
                best[a] = min(best.get(a, np.inf), d)
        for t in info["table"]:
            a = t["split"]
            assert a in best
            assert t["lower"] <= best[a] + 1e-9
            assert best[a] <= t["disparity"] + 1e-9
            assert t["disparity"] <= t["lower"] + info["bound"] + 1e-9
        assert set(best) == {t["split"] for t in info["table"]}

