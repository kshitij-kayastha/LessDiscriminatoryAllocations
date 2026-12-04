"""Run: python -B -m unittest discover -s test -p 'test_allocations_approx.py'.

The approximation must return a feasible allocation (k people, both groups
represented, utility at or above the floor), its disparity must lie between
the brute-force optimum and the certificate bound, and the rounding loop must
reproduce the worked example in Kshitij's document (Section 2.2.3).
"""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.allocations_approx import round_weights, solve_approx  # noqa: E402
from test.test_allocations_milp import brute_force, evaluate, floor_and_topk, random_cohort  # noqa: E402


class ApproxTests(unittest.TestCase):
    def test_worked_example(self):
        # needs (3, 2, 2, 5), p (1, .8, .6, .4), one resource per group,
        # LP optimum w = (1/2, 1/2, 5/6, 1/6) with zero disparity.
        p = np.array([1.0, 0.8, 0.6, 0.4])
        mu = np.array([3.0, 2.0, 2.0, 5.0])
        g0, g1 = np.array([0, 1]), np.array([2, 3])
        w = np.array([0.5, 0.5, 5 / 6, 1 / 6])
        z, n_frac, steps, final_pair = round_weights(w, g0, g1, p, mu, k=2, t=1, B=1.4)
        self.assertEqual(n_frac, 4)
        self.assertEqual(steps, 1)
        self.assertTrue(final_pair)
        self.assertEqual(np.flatnonzero(z).tolist(), [0, 2])      # disparity 1, utility 1.6
        z, *_ = round_weights(w, g0, g1, p, mu, k=2, t=1, B=1.4, final="disparity")
        self.assertEqual(np.flatnonzero(z).tolist(), [0, 2])      # {0, 3} would be worse (gap 2)

    def test_feasible_and_between_optimum_and_bound(self):
        rng = np.random.default_rng(2)
        for trial in range(40):
            n = int(rng.integers(6, 12))
            k = int(rng.integers(2, n))
            groups, p, needs = random_cohort(rng, n, integer_needs=bool(trial % 2))
            floor, _ = floor_and_topk(p, k, 0.1)
            for order, final in (("input", "probability"), ("need", "disparity")):
                with self.subTest(trial=trial, n=n, k=k, order=order, final=final):
                    sel, info = solve_approx(groups, p, needs, k, floor, order=order, final=final)
                    d_bf, _ = brute_force(groups, p, needs, k, floor)
                    if sel is None:
                        self.assertTrue(np.isinf(d_bf))
                        continue
                    self.assertEqual(len(sel), k)
                    self.assertTrue(all(any(i in g for i in sel) for g in groups))
                    d, u = evaluate(sel, groups, p, needs)
                    self.assertGreaterEqual(u, floor - 1e-9)
                    self.assertAlmostEqual(d, info["disparity"], places=9)
                    self.assertGreaterEqual(d, d_bf - 1e-9)
                    self.assertLessEqual(info["certificate"], d_bf + 1e-7)
                    self.assertLessEqual(d - d_bf, needs.max() - needs.min() + 1e-9)


if __name__ == "__main__":
    unittest.main()
