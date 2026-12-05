"""Run: python -B -m unittest discover -s test -p 'test_kk.py'.

Kshitij's reference code (src/kk) against ours on small random cohorts:
his dp must match allocations_parallel._solve_dp on integer needs, and his
approximation and ours must both be feasible and sit between the brute-force
optimum and the additive bound on fractional needs.
"""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.allocations_parallel import _solve_dp  # noqa: E402
from src.allocations_approx import solve_approx  # noqa: E402
from src.kk.allocations import dp as kk_dp  # noqa: E402
from src.kk.approximation import approximate as kk_approximate  # noqa: E402
from test.test_allocations_milp import brute_force, evaluate, floor_and_topk, random_cohort  # noqa: E402

EPS = 0.1


class KshitijCodeTests(unittest.TestCase):
    def test_his_dp_matches_ours(self):
        rng = np.random.default_rng(3)
        for trial in range(40):
            n = int(rng.integers(6, 13))
            k = int(rng.integers(2, n))
            groups, p, needs = random_cohort(rng, n)
            floor, top_k = floor_and_topk(p, k, EPS)
            group = np.zeros(n, int); group[groups[1]] = 1
            with self.subTest(trial=trial, n=n, k=k):
                ours, fallback = _solve_dp(groups, p.tolist(), [int(v) for v in needs], k, floor, top_k)
                his = kk_dp(list(range(n)), group, needs, p, k=k, epsilon=EPS)
                if fallback:
                    continue
                self.assertEqual(his.status, "optimal")
                d_ours, u_ours = evaluate(ours, groups, p, needs)
                self.assertAlmostEqual(float(his.disparity), d_ours, places=9)
                self.assertAlmostEqual(float(his.utility), u_ours, places=9)

    def test_both_approximations_feasible_and_near_optimal(self):
        rng = np.random.default_rng(4)
        hits = {"kk": 0, "ours": 0, "trials": 0}
        for trial in range(40):
            n = int(rng.integers(6, 12))
            k = int(rng.integers(2, n))
            groups, p, needs = random_cohort(rng, n, integer_needs=False)
            floor, _ = floor_and_topk(p, k, EPS)
            group = np.zeros(n, int); group[groups[1]] = 1
            d_bf, _ = brute_force(groups, p, needs, k, floor)
            with self.subTest(trial=trial, n=n, k=k):
                his = kk_approximate(list(range(n)), group, needs, p, k=k, epsilon=EPS)
                sel_ours, info = solve_approx(groups, p, needs, k, floor)
                if np.isinf(d_bf):
                    self.assertFalse(his.feasible)
                    self.assertIsNone(sel_ours)
                    continue
                hits["trials"] += 1
                for name, sel in (("kk", list(his.selected)), ("ours", sel_ours)):
                    self.assertEqual(len(sel), k)
                    d, u = evaluate(sel, groups, p, needs)
                    self.assertGreaterEqual(u, floor - 1e-9)
                    self.assertGreaterEqual(d, d_bf - 1e-9)
                    self.assertLessEqual(d - d_bf, needs.max() - needs.min() + 1e-9)
                    hits[name] += d <= d_bf + 1e-9
                self.assertAlmostEqual(float(his.disparity), evaluate(list(his.selected), groups, p, needs)[0], places=9)
        print(f"\noptimum reached: his {hits['kk']}/{hits['trials']}, ours {hits['ours']}/{hits['trials']}")


if __name__ == "__main__":
    unittest.main()
