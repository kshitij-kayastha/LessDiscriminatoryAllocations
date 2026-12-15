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

    def test_rejects_separate_needs(self):
        p = np.array([0.2, 0.4, 0.6, 0.8])
        with self.assertRaises(ValueError):
            solve_interval([[0, 1], [2, 3]], p, p * 2, 2, 1.0)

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
