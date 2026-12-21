"""Synthetic checks for the staged clinical panel simulation."""

from dataclasses import replace
import unittest

from clinical_ai.panel import PanelReview
from clinical_ai.review import Fact, Origin, Role, Source, Stage


def item():
    return Fact("s", "t", "k", "asserted", "v", "rule", "why", Role.SUPPORT,
                Source("f", "revision", "span", Origin.RETRIEVED))


def ready(authorize=lambda source: True):
    panel = PanelReview(authorize)
    panel.observe("r1", {"x"})
    claim, = panel.guide([item()])
    panel.verify(claim.claim_id, "r1", correct=True)
    return panel


def disclose(panel, system="x", before="x", after="x", physician="t"):
    return panel.reveal(system={system}, before={before}, after={after}, physician=physician)


class PanelTests(unittest.TestCase):
    def test_concordance_requires_distinct_second_review(self):
        panel = ready()
        with self.assertRaises(RuntimeError):
            panel.check("r2", {"x"})
        with self.assertRaises(ValueError):
            disclose(panel, physician="r1")
        disclose(panel)
        with self.assertRaises(RuntimeError):
            disclose(panel)
        with self.assertRaises(RuntimeError):
            panel.sign("r1", {"x"})
        for actor in ("r1", "t"):
            with self.assertRaises(ValueError):
                panel.check(actor, {"x"})
        panel.check("r2", {"x"})
        with self.assertRaises(ValueError):
            panel.check("r2", {"x"})
        with self.assertRaises(ValueError):
            panel.sign("t", {"x"})
        result = panel.sign("r2", {"x"})
        self.assertEqual(result.initial, result.reference)
        self.assertIsNone(result.adjudicator)
        self.assertEqual(panel.stage, Stage.COMPLETE)
        with self.assertRaises(RuntimeError):
            panel.sign("r2", {"x"})

    def test_immutable_first_assessment_and_evidence_order(self):
        first = {"x"}
        panel = PanelReview(lambda s: True)
        panel.observe("r1", first)
        first.clear()
        with self.assertRaises(RuntimeError):
            panel.observe("r2", {"y"})
        with self.assertRaises(ValueError):
            panel.guide([])
        missing = replace(item(), source=None, role=Role.INSUFFICIENT, assertion="missing")
        a, b = panel.guide([item(), missing])
        with self.assertRaises(PermissionError):
            panel.verify(a.claim_id, "r2", correct=True)
        with self.assertRaises(TypeError):
            panel.verify(a.claim_id, "r1", correct=1)
        panel.verify(b.claim_id, "r1", correct=True)
        with self.assertRaises(ValueError):
            panel.verify(b.claim_id, "r1", correct=False)
        with self.assertRaises(RuntimeError):
            disclose(panel)
        panel.verify(a.claim_id, "r1", correct=False, reason="scope")
        disclose(panel)
        panel.check("r2", {"x"})
        final = panel.sign("r1", {"x"})
        self.assertEqual(final.initial, {"x"})
        self.assertEqual(final.judgements[0].reason, "scope")
        self.assertTrue(final.judgements[1].correct)

    def test_disagreement_requires_third_review_and_explicit_adjudication(self):
        for field in ("system", "before", "after", "second", "reference"):
            with self.subTest(field=field):
                panel = ready()
                disclose(panel, **({field: "y"} if field in ("system", "before", "after") else {}))
                panel.check("r2", {"y" if field == "second" else "x"})
                final = {"y" if field == "reference" else "x"}
                with self.assertRaises(ValueError):
                    panel.sign("r2", final)
                with self.assertRaises(RuntimeError):
                    panel.sign("r2", final, adjudicated=True)
                panel.check("r3", final)
                with self.assertRaises(ValueError):
                    panel.sign("r3", final)
                signed = panel.sign("r3", final, adjudicated=True)
                self.assertEqual(signed.reference, final)
                self.assertEqual(signed.initial, {"x"})
                self.assertEqual(signed.adjudicator, "r3")
                self.assertEqual(len(signed.checks), 2)

    def test_source_check_on_every_access(self):
        allowed = {item().source}
        panel = PanelReview(allowed.__contains__)
        panel.observe("r1", {"x"})
        other = replace(item(), source=replace(item().source, version="other"))
        with self.assertRaises(PermissionError):
            panel.guide([item(), other])
        claim, = panel.guide([item()])
        steps = (lambda: panel.verify(claim.claim_id, "r1", correct=True),
                 lambda: disclose(panel), lambda: panel.check("r2", {"x"}),
                 lambda: panel.sign("r2", {"x"}))
        for step in steps:
            allowed.clear()
            with self.assertRaises(PermissionError):
                step()
            allowed.add(item().source)
            step()
        self.assertEqual(panel.stage, Stage.COMPLETE)


if __name__ == "__main__":
    unittest.main()
