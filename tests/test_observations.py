import itertools
import unittest
from dataclasses import replace

import numpy as np

from clinical_ai.observations import (
    Finding, Relation, State, UnitSource, View, annotate, encode, normalise, relation_features
)


class ObservationTests(unittest.TestCase):
    def test_unit_provenance(self):
        def resolve(unit, bounds):
            return normalise("symbol", "q", 2, unit, {"x": 1, "y": 10}, bounds)
        self.assertEqual(resolve("x", (1, 3)).source, UnitSource.EXPLICIT)
        self.assertEqual(resolve(None, (1, 3)).source, UnitSource.INFERRED)
        ambiguity = resolve(None, (0, 30))
        self.assertIsNone(ambiguity.value)
        self.assertIsNone(ambiguity.consensus(lambda x: x < 3))
        self.assertTrue(ambiguity.consensus(lambda x: x > 0))
        self.assertIsNone(resolve(None, (3, 4)).consensus(lambda x: True))
        with self.assertRaises(ValueError):
            resolve("other", (0, 3))
        for value, factor in ((True, 1), (1, False), (1, True), ("2", 1)):
            with self.subTest(value=value, factor=factor), self.assertRaises(ValueError):
                normalise("symbol", "q", value, None, {"x": factor}, (0, 3))

    def test_masking_and_permutations(self):
        items = tuple(Finding(k, "region", state) for k, state in zip("abc", State))
        relation = Relation("a", "to", "c")
        edges = (relation, Relation("b", "from", "a"))
        query = View(items, edges)
        self.assertEqual(encode(query).shape, (117,))
        for order in itertools.permutations(items):
            shuffled = View(order, edges[::-1])
            np.testing.assert_array_equal(encode(query), encode(shuffled))
            np.testing.assert_array_equal(relation_features(query, query, "target"),
                                          relation_features(shuffled, query, "target"))
        self.assertEqual(query.subset(["a", "b"]).relations, edges[1:])
        self.assertEqual(relation_features(query, query, "target").shape, (50,))
        with self.assertRaises(ValueError):
            View((items[0], replace(items[1], time="other")))

    def test_one_or_two_findings_and_undocumented_endpoints(self):
        first, second = (Finding(k, "region", State.PRESENT) for k in "ab")
        edge = Relation("a", "to", "b")
        full = View((first, second), (edge,))
        partial = View((first, replace(second, state=State.MISSING)), (edge,))
        single = View((first,))
        np.testing.assert_array_equal(encode(partial), encode(View(partial.findings)))
        np.testing.assert_array_equal(relation_features(partial, full, "h"),
                                      relation_features(single, full, "h"))
        np.testing.assert_array_equal(relation_features(partial, full, "h")[:4],
                                      [0.5, 0.5, 0.5, 0])
        self.assertEqual(relation_features(full, full, "h")[3], 1)
        self.assertEqual(relation_features(full, partial, "h")[3], 0)

    def test_contradiction_requires_an_explicit_negative_in_the_same_context(self):
        finding = Finding("x", "region", State.PRESENT)
        absent = replace(finding, state=State.ABSENT)
        for other in (absent, replace(absent, subject="other"), replace(absent, time="prior"),
                      replace(absent, anatomy="elsewhere"), replace(absent, state=State.MISSING),
                      replace(absent, state=State.LIMITED), replace(absent, state=State.SUSPECTED)):
            with self.subTest(other=other):
                x = relation_features(View((finding,)), View((other,)), "h")
                self.assertEqual(x[8], float(other == absent))
                self.assertEqual(x[9], float(other.state is State.LIMITED))
                self.assertEqual(x[12], float(other == absent))  # present × absent
                self.assertAlmostEqual(x[10:35].sum(), 1.)

    def test_longest_literal_and_distinct_states(self):
        base = Finding("key", "part", State.PRESENT)
        negative = replace(base, state=State.ABSENT)
        view = annotate("xyz", {"x": base, "xyz": negative})
        self.assertEqual(view.findings, (replace(negative, span=(0, 3)),))
        self.assertEqual(len({encode(View((replace(base, state=s),))).tobytes() for s in State}), 5)
        with self.assertRaises(ValueError):
            annotate("xx", {"x": base})


if __name__ == "__main__":
    unittest.main()
