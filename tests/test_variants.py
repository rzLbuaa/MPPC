"""Source grouping and eligibility checks with disposable symbolic tokens."""

from dataclasses import replace
import unittest

from clinical_ai.observations import Finding, Measurement, Relation, State, UnitSource, View
from clinical_ai.variants import (
    Variant, change_relation, counterfactual, make_pair, mask, mask_measurements, split_by_source,
)


class VariantTests(unittest.TestCase):
    def setUp(self):
        self.a = Finding("x", "p", State.PRESENT, span=(0, 1))
        self.b = Finding("y", "p", State.LIMITED)
        self.view = View((self.a, self.b), (Relation("x", "r", "y"),))
        self.sample = Variant("source", self.view)
        self.other = replace(self.a, state=State.ABSENT)

    def test_splits_never_separate_views(self):
        originals = [Variant(str(i), self.view) for i in range(7)]
        rows = originals + [mask(x, ["x"]) for x in originals]
        rows += [Variant(x.source, self.view, "paraphrase") for x in originals]
        rows += [counterfactual(x, self.other, action="retain", approved=True)
                 for x in originals]

        def source_sets(items):
            parts = split_by_source(items, development=2, test=1)
            return {name: {row.source for row in group} for name, group in parts.items()}

        parts = source_sets(rows)
        self.assertEqual(parts, source_sets(reversed(originals)))
        self.assertEqual(sum(map(len, parts.values())), len(originals))
        self.assertEqual(len(set.union(*parts.values())), len(originals))
        self.assertEqual(len(parts["test"]), 1)
        self.assertEqual(len(parts["development"]), 2)
        with self.assertRaises(ValueError):
            split_by_source(rows, development=6, test=1)

    def test_mask_clears_private_content_and_edges(self):
        m = Measurement("opaque", "k", (1.0,), UnitSource.EXPLICIT)
        original = Variant("key", View((replace(self.a, measurement=m), self.b),
                                      self.view.relations))
        result = mask(original, ["x"])
        self.assertEqual(result.source, original.source)
        self.assertEqual(result.view.findings[0], Finding("x", "p", State.MISSING))
        self.assertEqual(result.view.relations, ())
        self.assertEqual(original.view.documented()["x"].measurement, m)
        with self.assertRaises(ValueError):
            mask(original, ["unknown"])

    def test_mask_measurements_preserves_qualitative_findings(self):
        m = Measurement("opaque", "q", (1.0,), UnitSource.INFERRED)
        original = Variant("key", View((replace(self.a, measurement=m), self.b),
                                      self.view.relations))
        changed = mask_measurements(original, ["x"])
        self.assertEqual(changed.kind, "masked")
        self.assertEqual(changed.source, original.source)
        self.assertEqual(changed.view.documented()["x"], replace(self.a, span=None))
        self.assertEqual(changed.view.relations, original.view.relations)
        self.assertEqual(original.view.documented()["x"].measurement, m)
        with self.assertRaises(ValueError):
            mask_measurements(original, ["y"])

    def test_relationship_intervention_preserves_endpoints_and_facts(self):
        edge, = self.view.relations
        new = replace(edge, kind="other")
        with self.assertRaises(PermissionError):
            change_relation(self.sample, edge, new, action="retain")
        changed = change_relation(self.sample, edge, new, action="retain", approved=True)
        self.assertEqual(changed.view.findings, self.view.findings)
        self.assertEqual(changed.view.relations, (new,))
        pair = make_pair(self.sample, changed, self.view, View((self.a,)), "h",
                         authorised=True, reachable=True)
        self.assertEqual(pair.original_a.relations[0, 3], 1.)
        self.assertEqual(pair.modified_a.relations[0, 3], 0.)
        hidden = View((self.a, replace(self.b, state=State.MISSING)), (edge,))
        with self.assertRaises(ValueError):
            change_relation(Variant("key", hidden), edge, new, action="retain", approved=True)

    def test_handmade_variants_cannot_hide_omissions_or_cite_synthetic_spans(self):
        for first in (replace(self.a, state=State.MISSING, span=None),
                      self.other, replace(self.a, span=None)):
            view = View((first, self.b), self.view.relations)
            changed = Variant(self.sample.source, view, "counterfactual", "retain")
            with self.subTest(first=first), self.assertRaises(ValueError):
                make_pair(self.sample, changed, self.view, View((self.other,)), "h",
                          authorised=True, reachable=True)

    def test_approval_subject_and_time(self):
        with self.assertRaises(PermissionError):
            counterfactual(self.sample, self.other, action="retain")
        for invalid in (replace(self.other, time="other"), replace(self.other, subject="other"),
                        replace(self.other, anatomy="other")):
            with self.assertRaises(ValueError):
                counterfactual(self.sample, invalid, action="reverse", approved=True)

    def test_reversal_excludes_invisible_change(self):
        a = Measurement("alpha", "k", (1.0,), UnitSource.EXPLICIT)
        old = replace(self.a, measurement=a)
        new = replace(old, measurement=replace(a, raw="beta"))
        with self.assertRaisesRegex(ValueError, "encoded"):
            counterfactual(Variant("key", View((old,))), new, action="reverse", approved=True)

    def test_pair_requires_authorisation_and_reachability(self):
        changed = counterfactual(self.sample, self.other, action="reverse", approved=True)
        self.assertIsNone(changed.view.documented()["x"].span)
        args = (self.sample, changed, View((self.a,)), View((self.other,)), "h")
        with self.assertRaises(PermissionError):
            make_pair(*args, reachable=True)
        with self.assertRaises(ValueError):
            make_pair(*args, authorised=True)
        with self.assertRaises(ValueError):
            make_pair(self.sample, replace(changed, source="other"), *args[2:],
                      authorised=True, reachable=True)
        pair = make_pair(*args, authorised=True, reachable=True)
        self.assertEqual(pair.action.tolist(), ["reverse"])
        self.assertEqual(pair.modified_a.q.shape, (1, 117))


if __name__ == "__main__":
    unittest.main()
