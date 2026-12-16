"""Protocol invariants on ephemeral symbolic tokens."""

from dataclasses import replace
import unittest

from clinical_ai.review import Fact, Origin, Review, Role, Source, Stage


def symbolic_fact(origin=Origin.CURRENT):
    return Fact("s", "t", "k", "asserted", "v", "rule", "why", Role.SUPPORT,
                Source("f", "revision", "span", origin))


def prepared(authorize=lambda ref: True):
    review = Review(authorize)
    for reviewer in ("u", "v", "w"):
        review.observe(reviewer, {"x"})
    review.lock()
    return review


def decide(review):
    return review.decide(system={"z"}, before={"y"}, after={"x"}, physician="p")


class ReviewTests(unittest.TestCase):
    def test_disagreement_requires_adjudication(self):
        review = Review(lambda ref: True)
        review.observe("u", {"y"})
        with self.assertRaises(ValueError):
            review.observe("u", {"x"})
        review.observe("v", {"x"})
        with self.assertRaises(RuntimeError):
            review.lock()
        review.observe("w", {"x"})
        with self.assertRaises(ValueError):
            review.lock()
        with self.assertRaises(RuntimeError):
            review.guide([symbolic_fact()])
        final = {"x"}
        review.lock(adjudicated=final, adjudicator="panel")
        final.clear()
        with self.assertRaises(RuntimeError):
            review.lock(adjudicated={"z"}, adjudicator="panel")
        claim, = review.guide([symbolic_fact()])
        review.verify(claim.claim_id, "u", correct=False, reason="scope")
        decision = decide(review)
        self.assertEqual(decision.reference, {"x"})
        self.assertEqual(decision.adjudicator, "panel")
        self.assertEqual(decision.observations[0], ("u", {"y"}))
        self.assertEqual(decision.judgements[0].reason, "scope")

    def test_every_claim_requires_verification_before_reveal(self):
        review = prepared()
        with self.assertRaises(ValueError):
            review.guide([])
        a = symbolic_fact()
        b = replace(symbolic_fact(Origin.RETRIEVED), role=Role.COUNTER)
        c = replace(a, assertion="missing", source=None, role=Role.INSUFFICIENT)
        claims = review.guide([a, b, c])
        self.assertEqual([claim.fact.origin for claim in claims], list(Origin))
        with self.assertRaises(PermissionError):
            review.verify(claims[0].claim_id, "other", correct=True)
        review.verify(claims[0].claim_id, "u", correct=True)
        with self.assertRaises(ValueError):
            review.verify(claims[0].claim_id, "v", correct=False)
        review.verify(claims[1].claim_id, "v", correct=False)
        with self.assertRaises(RuntimeError):
            decide(review)
        review.verify(claims[2].claim_id, "w", correct=True)
        with self.assertRaises(ValueError):
            review.decide(system=set(), before={"y"}, after={"x"}, physician="p")
        with self.assertRaises(ValueError):
            review.decide(system={"z"}, before={"y"}, after={"x"}, physician="w")
        decision = decide(review)
        self.assertEqual(decision.omissions, {"x"})
        self.assertEqual(decision.extras, {"z"})
        self.assertEqual(decision.physician_agreement, (False, True))
        self.assertEqual(decision.judgements[1].claim.fact.source, b.source)
        self.assertEqual(review.stage, Stage.COMPLETE)
        with self.assertRaises(RuntimeError):
            decide(review)

    def test_revocation_and_exact_version_checks(self):
        fact = symbolic_fact(Origin.RETRIEVED)
        allowed = {fact.source}
        review = prepared(allowed.__contains__)
        with self.assertRaises(PermissionError):
            review.guide([fact, replace(fact, source=replace(fact.source, version="other"))])
        self.assertEqual(review.stage, Stage.GUIDANCE)
        claim, = review.guide([fact])
        allowed.clear()
        with self.assertRaises(PermissionError):
            review.verify(claim.claim_id, "u", correct=True)
        allowed.add(fact.source)
        review.verify(claim.claim_id, "u", correct=True)
        allowed.clear()
        with self.assertRaises(PermissionError):
            decide(review)
        self.assertEqual(review.stage, Stage.DECISION)

    def test_missingness_is_not_a_documented_fact(self):
        with self.assertRaises(ValueError):
            replace(symbolic_fact(), source=None)
        with self.assertRaises(ValueError):
            replace(symbolic_fact(), assertion="missing")
        with self.assertRaises(ValueError):
            symbolic_fact(Origin.MISSING)
        with self.assertRaises(PermissionError):
            prepared(lambda ref: None).guide([symbolic_fact()])
