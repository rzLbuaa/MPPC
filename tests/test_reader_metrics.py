"""Synthetic tables for three distinct review and reader outcomes."""

import unittest
from statistics import stdev

from clinical_ai.reader_metrics import claim_error_rate, cohen_kappa, paired_reader_change


class ReviewerTests(unittest.TestCase):
    def test_kappa_uses_both_margins(self):
        table = [[3, 1, 0], [0, 2, 1], [1, 1, 1]]
        expected = (10 * 6 - (4 * 4 + 3 * 4 + 3 * 2)) / (100 - 34)
        self.assertAlmostEqual(cohen_kappa(table), expected)
        self.assertEqual(cohen_kappa([[0, 2], [2, 0]]), -1)
        self.assertEqual(cohen_kappa([[2, 0], [0, 3]]), 1)
        self.assertIsNone(cohen_kappa([[2, 0], [0, 0]]))

    def test_reject_invalid_rating_tables_and_marginal_counts(self):
        for table in ([], [1, 2], [[1], [2]], [[0, 0], [0, 0]],
                      [[1, 2], [3, -1]], [[True, 1], [1, 2]]):
            with self.subTest(table=table), self.assertRaises(ValueError):
                cohen_kappa(table)

    def test_claim_rate_has_its_own_denominator(self):
        self.assertEqual(claim_error_rate(incorrect=1, reviewed=8), 0.125)
        for counts in ((1, 0), (3, 2), (-1, 4), (True, 4), (1, 2.5)):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                claim_error_rate(incorrect=counts[0], reviewed=counts[1])


class ReaderTests(unittest.TestCase):
    def test_paired_interval_against_individual_differences(self):
        summary = paired_reader_change(both_correct=4, corrected=3, new_errors=1,
                                       both_incorrect=2)
        differences = [0] * 4 + [1] * 3 + [-1] + [0] * 2
        width = 1.96 * stdev(differences) / len(differences) ** 0.5
        self.assertEqual(summary["n"], len(differences))
        self.assertEqual(summary["initial_rate"], 0.5)
        self.assertEqual(summary["final_rate"], 0.3)
        self.assertEqual(summary["correction_rate"], 0.6)
        self.assertEqual(summary["new_error_rate"], 0.2)
        self.assertEqual(summary["reduction"], 0.2)
        self.assertAlmostEqual(summary["ci95"][0], 0.2 - width)
        self.assertAlmostEqual(summary["ci95"][1], 0.2 + width)

    def test_empty_conditional_groups_and_negative_change(self):
        worse = paired_reader_change(both_correct=1, corrected=0, new_errors=2,
                                     both_incorrect=0)
        self.assertIsNone(worse["correction_rate"])
        self.assertLess(worse["reduction"], 0)
        same = paired_reader_change(both_correct=0, corrected=0, new_errors=0,
                                    both_incorrect=3)
        self.assertIsNone(same["new_error_rate"])
        self.assertEqual(same["ci95"], (0, 0))

    def test_invalid_pairs(self):
        for corrected in (-1, True, 1.5, 0, 1):
            with self.subTest(corrected=corrected), self.assertRaises(ValueError):
                paired_reader_change(both_correct=0, corrected=corrected,
                                     new_errors=0, both_incorrect=0)


if __name__ == "__main__":
    unittest.main()
