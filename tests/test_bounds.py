"""Independent exhaustive checks on small integer domains."""

import unittest
from itertools import product

from clinical_ai.bounds import SiteCounts, conservative_difference, exact_match_bounds


def enumerate_allocations(row, k):
    p, a = row.positive, row.negative
    extra = row.labels - p - a
    return {
        (u, v)
        for u, v, s in product(range(p + 1), range(a + 1), range(extra + 1))
        if u + v + s == row.matched_labels
        and s <= (k - 1) * u and extra - s <= (k - 1) * (p - u)
    }


class BoundTests(unittest.TestCase):
    def check_bounds(self, rows, k):
        feasible = {(0, 0)}
        for row in rows:
            feasible = {
                (i + u, j + v)
                for i, j in feasible for u, v in enumerate_allocations(row, k)
            }
        if not feasible:
            with self.assertRaises(ValueError):
                exact_match_bounds(rows, max_labels=k)
            return
        actual = exact_match_bounds(iter(rows), max_labels=k)
        for fn, interval in (
            (lambda u, v: u, actual.positive),
            (lambda u, v: v, actual.negative),
            (lambda u, v: u + v, actual.total),
        ):
            values = [fn(*pair) for pair in feasible]
            self.assertEqual(interval, (min(values), max(values)))
        p = sum(row.positive for row in rows)
        a = sum(row.negative for row in rows)
        if p and a:
            def rate(u, v):
                return (u / p + v / a) / 2

            values = [rate(*pair) for pair in feasible]
            for i, endpoint in enumerate((min(values), max(values))):
                pair = actual.equal_group_witnesses[i]
                self.assertIn(pair, feasible)
                self.assertAlmostEqual(rate(*pair), endpoint)
                self.assertAlmostEqual(actual.equal_group_rate[i], endpoint)
        else:
            self.assertIsNone(actual.equal_group_rate)
            self.assertIsNone(actual.equal_group_witnesses)

    def test_exhaustive_single_site(self):
        for p, a, k in product(range(5), range(4), range(1, 5)):
            if not (p or a):
                continue
            for labels in range(p + a, p * k + a + 1):
                for x in range(labels + 1):
                    self.check_bounds([SiteCounts(p, a, labels, x)], k)

    def test_joint_rate_uses_global_group_sizes(self):
        for i, j in product(range(6), range(5)):
            self.check_bounds([SiteCounts(3, 0, 5, i), SiteCounts(1, 2, 4, j)], 3)

    def test_large_integer_endpoints(self):
        n = 10**20 + 1
        bounds = exact_match_bounds([SiteCounts(n, 0, 3 * n, 3 * n)], max_labels=3)
        self.assertEqual(bounds.total, (n, n))

    def test_invalid_inputs(self):
        with self.assertRaises(TypeError):
            SiteCounts(True, 0, 1, 0)
        with self.assertRaises(ValueError):
            SiteCounts(0, 0, 0, 0)
        with self.assertRaises(ValueError):
            exact_match_bounds([], max_labels=1)
        with self.assertRaises(ValueError):
            exact_match_bounds([SiteCounts(0, 1, 2, 1)], max_labels=2)

    def test_difference(self):
        for a, b in product(range(3), repeat=2):
            self.assertEqual(conservative_difference((a, a), (b, b)), (a - b, a - b))
        with self.assertRaises(ValueError):
            conservative_difference((0, 1), (1, 0))
