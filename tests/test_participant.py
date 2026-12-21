"""Artificial label sets only. No patient records or clinical identifiers."""
import json
import unittest

import numpy as np

from clinical_ai.participant import (
    common_detection, multicentre_comparison, participant_metrics, retrieval_comparison,
)


class ParticipantTests(unittest.TestCase):
    def test_binary_and_exact_denominators(self):
        # Omission, addition and substitution are detections but fail set equality.
        result = participant_metrics(
            [{"x", "y"}, {"x"}, {"x"}, {"x"}, {"x", "y"}, {"A"}, set()],
            [{"x"}, {"x", "z"}, {"y"}, set(), frozenset({"y", "x"}), set(), {"x"}],
        )
        self.assertEqual([result[k] for k in ("tp", "fn", "fp", "tn")], [4, 1, 1, 1])
        self.assertEqual(result["n"], 7)
        self.assertEqual(result["accuracy"], 5 / 7)
        self.assertEqual(result["exact"], 2 / 7)
        self.assertEqual(result["exact_positive"], 1 / 5)
        self.assertEqual(result["ppv"], 4 / 5)
        self.assertEqual(result["npv"], 1 / 2)
        self.assertEqual(result["balanced_accuracy"], (4 / 5 + 1 / 2) / 2)

    def test_no_abnormalities(self):
        result = participant_metrics([set(), {"A"}], [{"A"}, set()])
        self.assertEqual(result["n_exact"], 2)
        self.assertEqual(result["specificity"], 1)
        for name in ("sensitivity", "ppv", "exact_positive", "balanced_accuracy"):
            self.assertIsNone(result[name])
        json.dumps(result, allow_nan=False)

    def test_invalid_decisions_and_alignment(self):
        for pred in (None, "x", {""}, {"x "}, {"A", "x"}, {None}, []):
            with self.subTest(pred=pred), self.assertRaises(ValueError):
                participant_metrics([{"x"}], [pred])
        with self.assertRaises(ValueError):
            participant_metrics([], [])
        with self.assertRaises(ValueError):
            participant_metrics([set()], [])
        with self.assertRaises(ValueError):
            common_detection([set()], [None], [set()])

    def test_common_detection_keeps_wrong_lesions_and_excludes_negatives(self):
        result = common_detection(
            [{"x"}] * 7 + [set()],
            [{"y"}, {"y"}, {"x"}, {"x"}, set(), {"x"}, set(), {"x"}],
            [{"x"}, {"y"}, {"x"}, {"y"}, {"x"}, set(), set(), {"x"}],
        )
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["n_exact_before"], 2)
        self.assertEqual(result["n_exact_after"], 2)
        for key in ("gains", "losses", "neither", "both", "exact_among_new_detections",
                    "exact_among_lost_detections"):
            self.assertEqual(result[key], 1)
        self.assertEqual(result["change"], 0)
        empty = common_detection([{"x"}], [set()], [{"x"}])
        self.assertEqual(empty["n"], 0)
        self.assertIsNone(empty["change"])
        self.assertIsNone(empty["p_exact"])


class RetrievalTests(unittest.TestCase):
    family = ("accuracy", "sensitivity", "specificity", "exact_positive")

    def test_four_tests_for_one_comparator(self):
        reference = [{"x"}] * 8 + [set()] * 8
        before = [set()] * 8 + [{"x"}] * 8
        after = [{"x"}] * 4 + [{"y"}] * 4 + [set()] * 6 + [{"y"}] * 2
        r = retrieval_comparison(reference, before, after, holm_outcomes=self.family)
        # All discordances favour the second method in this example.
        for key, improved, factor in zip(self.family, (14, 8, 6, 4), (4, 3, 2, 1)):
            row = r[key]
            self.assertEqual(row["n"], 16 if key == "accuracy" else 8)
            self.assertEqual(row["gains"], improved)
            self.assertEqual(row["losses"], 0)
            self.assertEqual(row["p_exact"], 2 / 2**improved)
            self.assertEqual(row["p_holm"], factor * 2 / 2**improved)
        self.assertEqual(r["exact"]["after"], 10 / 16)
        self.assertFalse(r["exact"]["in_family"])
        self.assertIsNone(r["exact"]["p_exact"])
        self.assertIsNone(r["exact"]["p_holm"])
        json.dumps(r, allow_nan=False)

    def test_paired_variance_uses_individual_changes(self):
        reference = [{"x", "y"}, {"x"}, {"x"}, set(), set()]
        before = [{"x"}, {"x"}, {"y"}, set(), {"x"}]
        after = [{"x", "y"}, set(), {"z"}, {"A"}, set()]
        family = ("exact", "specificity", "sensitivity", "accuracy")
        r = retrieval_comparison(reference, before, after, holm_outcomes=family)
        self.assertEqual(r["exact_positive"]["n"], 3)
        self.assertEqual(r["exact_positive"]["losses"], 1)
        self.assertIsNone(r["exact_positive"]["p_holm"])
        self.assertAlmostEqual(r["exact"]["p_exact"], 1)
        d = np.array([1, -1, 0, 0, 1])
        se = np.std(d, ddof=1) / np.sqrt(len(d))
        self.assertAlmostEqual(r["exact"]["se"], se)
        np.testing.assert_allclose(r["exact"]["ci95"], d.mean() + np.array([-1.96, 1.96]) * se)
        self.assertEqual(r["accuracy"]["change"], 0)
        self.assertGreater(r["accuracy"]["se"], 0)

    def test_singleton_and_absent_strata(self):
        r = retrieval_comparison([set()], [{"x"}], [set()], holm_outcomes=self.family)
        self.assertIsNone(r["accuracy"]["ci95"])
        self.assertEqual(r["specificity"]["p_exact"], 1)
        self.assertEqual(r["sensitivity"]["n"], 0)
        for key in ("change", "se", "ci95", "p_exact", "p_holm"):
            self.assertIsNone(r["sensitivity"][key])
        json.dumps(r, allow_nan=False)

    def test_explicit_family_and_alignment(self):
        for f in (self.family[:3], self.family + ("exact",), self.family[:3] + ("accuracy",),
                  self.family[:3] + ("unknown",)):
            with self.subTest(f=f), self.assertRaises(ValueError):
                retrieval_comparison([set()], [set()], [set()], holm_outcomes=f)
        for args in (([], [], []), ([set()], [], [set()]), ([set()], [None], [set()])):
            with self.assertRaises(ValueError):
                retrieval_comparison(*args, holm_outcomes=self.family)


class HospitalTests(unittest.TestCase):
    def test_strata_pooled_rates_and_leave_one_out(self):
        # One hospital per stratum makes all draws identical. Hospital sizes differ.
        args = (["d", "v", "v", "v"], [{"x"}, set(), set(), {"x"}],
                [set(), set(), set(), {"y"}], [{"x"}, set(), {"x"}, {"x"}])
        r = multicentre_comparison(*args, development_sites={"d"}, replicates=99)
        self.assertEqual(r["before"]["accuracy"], 3 / 4)
        self.assertEqual(r["after"]["exact"], 3 / 4)
        self.assertEqual(r["change"]["exact_positive"], 1)
        self.assertEqual(r["bootstrap"]["change"]["accuracy"]["ci95"], [0, 0])
        self.assertEqual(r["bootstrap"]["after"]["ppv"]["ci95"], [2 / 3] * 2)
        self.assertEqual(r["leave_one_out"]["d"]["before"]["accuracy"], 1)
        self.assertEqual(r["leave_one_out"]["v"]["after"]["n"], 1)
        self.assertEqual(r["sign_tests"]["specificity"]["undefined"], 1)
        self.assertEqual(r["sign_tests"]["accuracy"]["gains"], 1)
        self.assertEqual(r["sign_tests"]["accuracy"]["losses"], 1)
        json.dumps(r, allow_nan=False)

    def test_paired_draws_linear_limits_and_reproducible_order(self):
        # Verify the interval directly from one site's multiplicity in each draw.
        rows = (["a", "b", "b"], [{"x"}, set(), set()],
                [{"x"}, {"x"}, {"x"}], [set(), set(), set()])
        kwargs = dict(development_sites=set(), seed=11, replicates=13)
        r = multicentre_comparison(*rows, **kwargs)
        self.assertEqual(r, multicentre_comparison(*(x[::-1] for x in rows), **kwargs))
        w = np.random.default_rng(11).multinomial(2, [0.5, 0.5], size=13)
        delta = (2 * w[:, 1] - w[:, 0]) / (2 * w[:, 1] + w[:, 0])
        np.testing.assert_allclose(r["bootstrap"]["change"]["accuracy"]["ci95"],
                                   np.percentile(delta, [2.5, 97.5], method="linear"))
        self.assertIsNone(r["bootstrap"]["before"]["exact_positive"]["ci95"])
        self.assertEqual(r["bootstrap"]["before"]["exact_positive"]["n_defined"],
                         int((w[:, 0] > 0).sum()))

    def test_holm_family_and_default_draw_count(self):
        sites = [f"s{j}" for j in range(39)]
        ref = [{"x"}, set()] * len(sites)
        result = multicentre_comparison(
            [s for s in sites for _ in range(2)], ref, [set(), {"y"}] * len(sites),
            ref, development_sites=sites[:5],
        )
        self.assertEqual(result["replicates"], 100_000)
        self.assertEqual(result["n_development"], 5)
        self.assertEqual(len(result["sign_tests"]), 5)
        for test in result["sign_tests"].values():
            self.assertEqual(test["gains"], 39)
            self.assertEqual(test["p_exact"], 2 / 2**39)
            self.assertEqual(test["p_holm"], 5 * 2 / 2**39)

    def test_undefined_sites_and_ties(self):
        result = multicentre_comparison(
            ["one", "two"], [set()] * 2, [set()] * 2, [set()] * 2,
            development_sites=[], replicates=5,
        )
        self.assertEqual(result["sign_tests"]["exact"]["ties"], 2)
        self.assertEqual(result["sign_tests"]["exact"]["p_exact"], 1)
        self.assertIsNone(result["sign_tests"]["exact_positive"]["p_holm"])
        self.assertIsNone(result["bootstrap"]["change"]["ppv"]["ci95"])
        self.assertIsNone(result["change"]["balanced_accuracy"])
        json.dumps(result, allow_nan=False)

    def test_reject_invalid_sites_and_options(self):
        for option in ({"development_sites": {"unknown"}}, {"replicates": 0},
                       {"replicates": True}, {"seed": -1}, {"development_sites": "s"}):
            with self.subTest(option=option), self.assertRaises(ValueError):
                multicentre_comparison(["s"], [set()], [set()], [set()],
                                       **{"development_sites": set(), **option})
        with self.assertRaises(ValueError):
            multicentre_comparison(["s"], [set()], [set()], [], development_sites=set())


if __name__ == "__main__":
    unittest.main()
