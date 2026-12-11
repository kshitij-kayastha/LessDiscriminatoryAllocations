"""Run: uv run python -m unittest discover -s test -p 'test_allocations_binary.py'.

The Proposition 2 allocator against brute force (every k-subset with maximum
utility, smallest gap of mean p) on small cohorts with heavy ties, and against
Kshitij's DP at epsilon = 0 when p is 0/1 (then p is an integer need).
"""

from itertools import combinations
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.allocations_binary import binary_zero_tolerance  # noqa: E402
from src.kk.allocations import dp as kk_dp  # noqa: E402


def brute(group, p, k):
    """Smallest gap among k-subsets with the unconstrained maximum utility
    (the top-k sum) and at least one person per group; None if there is none."""
    top = round(float(np.sort(p)[::-1][:k].sum()), 9)
    best = None
    for sel in combinations(range(len(p)), k):
        sel = np.array(sel)
        if round(float(p[sel].sum()), 9) < top:
            continue
        if not ((group[sel] == 0).any() and (group[sel] == 1).any()):
            continue
        gap = abs(p[sel][group[sel] == 0].mean() - p[sel][group[sel] == 1].mean())
        if best is None or gap < best - 1e-12:
            best = gap
    return top, best


class BinaryZeroToleranceTests(unittest.TestCase):
    def test_matches_brute_force_with_ties(self):
        rng = np.random.default_rng(0)
        for trial in range(60):
            n, k = int(rng.integers(5, 11)), 0
            k = int(rng.integers(2, n))
            group = rng.integers(0, 2, n)
            group[:2] = [0, 1]
            p = rng.choice([0.0, 0.2, 0.5, 0.8, 1.0], n)      # many ties
            with self.subTest(trial=trial):
                res = binary_zero_tolerance(np.arange(n), group, p, k=k)
                u_b, gap_b = brute(group, p, k)
                if gap_b is None:
                    self.assertEqual(res.status, "infeasible")
                    continue
                self.assertEqual(res.status, "optimal")
                sel = np.array(res.selected)
                self.assertEqual(len(sel), k)
                self.assertAlmostEqual(float(p[sel].sum()), u_b, places=9)
                gap = abs(p[sel][group[sel] == 0].mean() - p[sel][group[sel] == 1].mean())
                self.assertAlmostEqual(gap, gap_b, places=9)
                self.assertAlmostEqual(float(res.disparity), gap_b, places=9)

    def test_no_ties_is_top_k(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            n, k = 40, 8
            group = rng.integers(0, 2, n)
            p = rng.random(n)
            res = binary_zero_tolerance(np.arange(n), group, p, k=k, min_selected_per_group=0)
            self.assertEqual(sorted(res.selected), sorted(np.argsort(-p)[:k].tolist()))

    def test_matches_dp_on_zero_one_needs(self):
        rng = np.random.default_rng(2)
        for trial in range(40):
            n, k = int(rng.integers(8, 30)), int(rng.integers(2, 8))
            group = rng.integers(0, 2, n)
            group[:2] = [0, 1]
            need = (rng.random(n) < 0.3).astype(int)
            p = need.astype(float)
            with self.subTest(trial=trial):
                ours = binary_zero_tolerance(np.arange(n), group, p, k=k)
                his = kk_dp(np.arange(n), group, need, p, k=k, epsilon=0)
                self.assertEqual(ours.status == "optimal", his.feasible)
                if his.feasible:
                    self.assertEqual(ours.utility, his.utility)
                    self.assertEqual(ours.disparity, his.disparity)


if __name__ == "__main__":
    unittest.main()
