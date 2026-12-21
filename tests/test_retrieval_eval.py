"""Synthetic target ranks, reference comparisons and release outcomes."""
import unittest
from itertools import product

from clinical_ai.retrieval_eval import case_sign_flip, disclosure_family, query_summary, request_flow


class RetrievalEvaluationTests(unittest.TestCase):
    def test_joint_is_an_observed_intersection(self):
        a = query_summary([1, 5, 6, None], [1, 0, 1, 0])
        b = query_summary([1, 5, 6, None], [1, 1, 0, 0])
        self.assertEqual(a["queries"], 4)
        self.assertEqual(a["counts"], dict(top5=2, primary_agreement=2, joint=1))
        self.assertEqual(a["rates"]["joint"], 0.25)
        self.assertEqual(b["rates"]["joint"], 0.5)

    def test_bad_queries(self):
        for ranks, flags in [([], []), ([1], []), ([0], [0]), ([True], [0]),
                             ([-1], [0]), ([1.2], [0]), ([None], [None])]:
            with self.subTest(ranks=ranks, flags=flags), self.assertRaises(ValueError):
                query_summary(ranks, flags)

    def test_authorised_stages_and_denominators(self):
        result = request_flow([0, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1],
                              [None, None, None, None, "fully_applicable", "mixed"])
        self.assertEqual(result["requests"], 6)
        self.assertEqual(result["authorised"], 5)
        self.assertEqual(result["unauthorised"], 1)
        self.assertEqual(result["counts"], dict(top20=3, returned=2, outside_top20=2,
                                               excluded_later=1, fully_applicable=1, mixed=1))
        self.assertEqual(result["rates_among_authorised"]["mixed"], 1 / 5)
        self.assertEqual(result["outside_top20_among_misses"], 2 / 3)
        self.assertEqual(result["fully_applicable_among_returns"], 1 / 2)

    def test_undefined_fractions(self):
        denied = request_flow([False], [False], [None])
        self.assertTrue(all(x is None for x in denied["rates_among_authorised"].values()))
        self.assertIsNone(denied["fully_applicable_among_returns"])
        found = request_flow([True], [True], ["mixed"])
        self.assertIsNone(found["outside_top20_among_misses"])
        self.assertEqual(found["fully_applicable_among_returns"], 0)

    def test_impossible_flow(self):
        for args in [([], [], []), ([1], [1], []), ([0], [1], [None]), ([0], [0], ["mixed"]),
                     ([1], [0], ["fully_applicable"]), ([1], [1], ["unknown"]), ([1], [2], [None])]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                request_flow(*args)


class CaseSignTests(unittest.TestCase):
    def test_exact_against_small_enumeration(self):
        for deltas in ((0, 0), (1, -1, 1, 0), (-2, 0, -2, 1), (3, 2, 1, -1, 2)):
            observed = abs(sum(deltas))
            exceed = sum(abs(sum(s * d for s, d in zip(signs, deltas))) >= observed
                         for signs in product((-1, 1), repeat=len(deltas)))
            r = case_sign_flip(deltas)
            self.assertEqual(r["p_exact"], exceed / 2**len(deltas))
            self.assertEqual(r["assignments"], 2**sum(d != 0 for d in deltas))
        self.assertEqual(case_sign_flip([1] * 80)["tail"], 2)

    def test_pooled_case_first_and_family(self):
        inputs = {k: [0] * 6 for k in "abcdefg"}
        inputs["a"] = [1] * 6
        inputs["b"] = [-1] * 6
        results = disclosure_family(inputs, [("a", "b"), ("c", "d"), ("e", "g")])
        self.assertEqual(len(results), 11)
        self.assertEqual(results["pooled",]["nonzero"], 0)
        self.assertEqual(results["pooled",]["p_holm"], 1)
        self.assertEqual(results["contrast", "a", "b"]["net"], 12)
        self.assertEqual(results["contrast", "a", "b"]["p_holm"], 11 * 2 / 64)

    def test_invalid_cases_and_contrasts(self):
        for values in ([], [True], [8], [-2.5]):
            with self.assertRaises(ValueError):
                case_sign_flip(values)
        columns = {k: [0] for k in "abcdefg"}
        pairs = [("a", "b"), ("a", "c")]
        for bad in ([], [("b", "a")], [("c", "c")], [("a", "x")]):
            with self.assertRaises(ValueError):
                disclosure_family(columns, pairs + bad)
        for bad in ([0, 0], [2]):
            with self.assertRaises(ValueError):
                disclosure_family({**columns, "a": bad}, pairs + [("a", "d")])
