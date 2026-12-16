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

    def test_masking_and_permutations(self):
        items = tuple(Finding(k, "region", state) for k, state in zip("abc", State))
        relation = Relation("a", "to", "c")
        query = View(items, (relation,))
        self.assertEqual(encode(query).shape, (117,))
        for order in itertools.permutations(items):
            np.testing.assert_array_equal(encode(query), encode(View(order, (relation,))))
        self.assertEqual(query.subset(["a", "b"]).relations, ())
        self.assertEqual(relation_features(query, query, "target").shape, (50,))
        with self.assertRaises(ValueError):
            View((items[0], replace(items[1], time="other")))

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
