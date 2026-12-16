"""Arithmetic invariants on small artificial inputs created in memory."""
import unittest
from itertools import product

import numpy as np

from clinical_ai.metrics import (
    binary_metrics, cluster_bootstrap, grouped_scores, holm, paired_outcomes,
    retrieval_metrics, site_counts, site_summary,
)


class GroupedScoresTests(unittest.TestCase):
    def test_direct_pair_count_and_reliability(self):
        # Deliberately split one tie into multiple entries and insert an empty bin.
        scores = [0.5, 1, 0, 0.5, 0.75]
        p = [1, 1, 0, 0, 0]
        q = [0, 0, 1, 1, 0]
        stats = grouped_scores(scores, p, q)
        a = np.repeat(scores, p)
        b = np.repeat(scores, q)
        pairs = [int(x > y) + 0.5 * int(x == y) for x, y in product(a, b)]
        self.assertEqual(stats["roc_auc"], np.mean(pairs))
        self.assertEqual(stats["ap"], (1 + 2 / 3) / 2)
        self.assertEqual(stats["ece"], 0)
        self.assertEqual(stats["brier"], (0.5**2 + 0.5**2) / 4)
        self.assertEqual((stats["tp"], stats["fp"]), (2, 1))
        self.assertEqual(grouped_scores([1, 0.5, 0], [1, 1, 0], [0, 1, 1]), stats)

    def test_single_score_and_one_class(self):
        tied = grouped_scores([0.5], [1], [3])
        self.assertEqual(tied["roc_auc"], 0.5)
        self.assertEqual(tied["ap"], tied["prevalence"])
        self.assertEqual(tied["ece"], 0.25)
        self.assertIsNone(tied["npv"])
        only_negative = grouped_scores([0], [0], [1])
        for key in ("roc_auc", "ap", "sensitivity", "ppv"):
            self.assertIsNone(only_negative[key])
        self.assertEqual(grouped_scores([1], [1], [0])["ap"], 1)

    def test_invalid_input(self):
        for args in (
            ([0], [1], []), ([1], [0], [0]), ([1], [-1], [2]),
            ([1], [0.5], [1]), ([np.nan], [1], [1]), ([2], [1], [1]),
            ([0], [1], [0], np.inf),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                grouped_scores(*args)
        with self.assertRaises(ValueError):
            binary_metrics(0, 0, 0, 0)


class PairedAnalysisTests(unittest.TestCase):
    def test_exact_sets_and_denominators(self):
        single, multiple = {"u"}, {"u", "v"}
        counts = site_counts(
            ["x", "y"], [multiple, single],
            [[single, multiple, single, multiple], [single] * 4],
        )
        summary = site_summary(*counts)
        self.assertEqual(summary["rates"]["C0"]["mean"], 1 / 2)
        self.assertEqual(summary["rates"]["C0"]["pooled"], 1 / 3)
        self.assertEqual(summary["average_template"]["mean"], 1 / 2)
        self.assertEqual(summary["comparisons"]["interaction"]["ties"], 2)
        self.assertEqual(summary["comparisons"]["interaction"]["p_exact"], 1)
        self.assertEqual(len(summary["comparisons"]), 6)

    def test_sign_test_and_interaction(self):
        counts = [[1, 2, 2, 3], [0, 1, 2, 4]]
        stats = site_summary([5, 5], counts)
        comp = stats["comparisons"]
        self.assertEqual(comp["interaction"]["ties"], 1)
        self.assertEqual(comp["interaction"]["mean"], 1 / 10)
        self.assertEqual(comp["C2-C0"]["p_exact"], 2 / 2**2)
        self.assertGreaterEqual(comp["C2-C0"]["p_holm"], comp["C2-C0"]["p_exact"])
        self.assertIsNone(site_summary([5], counts[:1])["rates"]["C1"]["ci95"])
        self.assertTrue(comp["interaction"]["ci95"][0] < comp["interaction"]["mean"])

    def test_invalid_records(self):
        for bad in [None, set(), "u", {"A", "u"}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                site_counts(["x"], [{"u"}], [[bad] * 4])
        with self.assertRaises(ValueError):
            site_summary([1], [[2] * 4])
        with self.assertRaises(ValueError):
            site_summary([1], [[1] * 3])

    def test_transitions_and_multiplicity(self):
        r = paired_outcomes([0, 0, 1, 0], [1, 1, 1, 0])
        self.assertEqual((r["gains"], r["losses"], r["both"], r["neither"]), (2, 0, 1, 1))
        self.assertEqual(r["p_exact"], 1 / 2)
        self.assertEqual(r["change"], 1 / 2)
        self.assertEqual(holm([0.5, 0.25, 0.25]), [0.75] * 3)
        self.assertEqual(paired_outcomes([1], [1])["p_exact"], 1)
        with self.assertRaises(ValueError):
            paired_outcomes([0, 1], [1])

    def test_bootstrap_preserves_ratio(self):
        equal = cluster_bootstrap([1, 2], [2, 4], replicates=16, seed=0)
        self.assertEqual(equal, (0.5, 0.5))
        with self.assertRaises(ValueError):
            cluster_bootstrap([0, 1], [1, 0], replicates=16, seed=0)


class RetrievalTests(unittest.TestCase):
    def test_denominators(self):
        r = retrieval_metrics([1, 1, 0, 1], [[1, 0], [1], [0], []], other_returned=[0, 1, 0, 1])
        self.assertEqual(r["hit_at_2"], 2 / 3)
        self.assertEqual(r["effective_hit_rate"], 2 / 4)
        self.assertEqual(r["fully_applicable_given_target"], 1 / 3)
        self.assertEqual(r["fragment_applicability"], 2 / 4)
        self.assertEqual(r["risk_all"], 2 / 4)
        self.assertEqual(r["risk_given_return"], 2 / 3)
        self.assertEqual(r["risk_common"], 0)

    def test_no_available_target(self):
        r = retrieval_metrics([False], [[]])
        self.assertIsNone(r["hit_at_2"])
        self.assertIsNone(r["risk_given_return"])
        self.assertIsNone(r["fragment_applicability"])
        self.assertEqual(r["fully_applicable_all"], 0)
        with self.assertRaises(ValueError):
            retrieval_metrics([False], [[True]])
        with self.assertRaises(ValueError):
            retrieval_metrics([True], [[0, 0, 0]])


if __name__ == "__main__":
    unittest.main()
