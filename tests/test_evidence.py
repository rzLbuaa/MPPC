"""Check disclosure, projection, provenance, revocation and scope invariants."""
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np

from clinical_ai.evidence import Access, Evidence, EvidenceGraph, Grant, Policy, Shard
from clinical_ai.federation import Version
from clinical_ai.observations import Finding, Relation, State, View, normalise
from clinical_ai.ranker import Ranker


class Recorder:
    def __init__(self, during=lambda: None):
        self.during = during
        self.seen = 0

    def predict(self, q, z, relations):
        self.seen = len(q)
        self.during()
        return np.ones(len(q)), np.tile([0., 0., 1.], (len(q), 1))


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.v = Version("model", "index", "policy")
        self.who = Access("org", "reader", "purpose")
        self.now = datetime.now(timezone.utc)
        self.grant = Grant(self.who, self.v, "item", "v", self.now + timedelta(minutes=5),
                           match=True, fields=frozenset({"left"}))
        self.policy = Policy(self.v, [self.grant], clock=lambda: self.now)
        self.left = Finding("left", "unit", State.PRESENT, span=(0, 3),
                            measurement=normalise("private", "m", 2., "u", {"u": 1.}, (0, 3)))
        self.right = Finding("right", "unit", State.ABSENT)
        self.view = View((self.left, self.right), (Relation("left", "edge", "right"),))
        self.source = Evidence("item", "v", "exam", "entity", "topic", self.view)
        self.q = View((replace(self.left, measurement=None, span=None),))

    def graph(self, *sources):
        return EvidenceGraph(self.v, [Shard(self.v, sources or [self.source])])

    def search(self, scorer=None, **changes):
        args = dict(query=self.q, hypothesis="topic", access=self.who, policy=self.policy,
                    scorer=scorer or Ranker(), threshold=0.)
        args.update(changes)
        return self.graph().retrieve(**args)

    def test_only_permitted_semantics_reach_ranking(self):
        visible, = self.search()
        self.assertEqual(visible.visible, self.q)
        self.assertTrue(self.policy.allows(self.who, self.v, visible))
        other = replace(self.right, state=State.SUSPECTED)
        changed = replace(self.source, observations=View((replace(self.left, span=None), other)))
        hidden, = self.graph(changed).retrieve(self.q, "topic", self.who, self.policy,
                                              Ranker(), threshold=0.)
        self.assertEqual(visible, hidden)
        self.policy.put(replace(self.grant, measurements=True, locations=True))
        published, = self.search()
        item, = published.visible.findings
        self.assertEqual(item.span, self.left.span)
        self.assertEqual(item.measurement.raw, "")
        self.assertEqual(item.measurement.value, self.left.measurement.value)
        self.assertFalse(self.policy.allows(self.who, self.v, visible))

    def test_access_checks_and_stale_handles(self):
        self.assertFalse(self.search(access=replace(self.who, recipient="other")))
        self.assertFalse(self.search(access=replace(self.who, purpose="other")))
        self.assertFalse(self.search(access=replace(self.who, institution="other")))
        for changes in [dict(match=False), dict(fields=frozenset()), dict(revision="old")]:
            self.policy.put(replace(self.grant, **changes))
            self.assertFalse(self.search())
        with self.assertRaises(PermissionError):
            self.search(policy=Policy(replace(self.v, index="other")))
        self.policy.put(self.grant)
        previous, = self.search()
        self.policy.revoke(self.who, "item")
        self.assertFalse(self.policy.allows(self.who, self.v, previous))
        self.assertFalse(self.search())

    def test_revoked_or_expired_while_ranking(self):
        with self.assertRaises(PermissionError):
            self.search(Recorder(lambda: self.policy.revoke(self.who, "item")))
        self.policy.put(self.grant)
        with self.assertRaises(PermissionError):
            self.search(Recorder(lambda: setattr(self, "now", self.grant.expires)))
        self.assertFalse(self.search())

    def test_candidate_and_release_caps(self):
        records = [replace(self.source, handle=str(i)) for i in range(9)]
        policy = Policy(self.v, [replace(self.grant, handle=e.handle) for e in records])
        scorer = Recorder()
        shards = [Shard(self.v, records[:3]), Shard(self.v, records[3:])]
        result = EvidenceGraph(self.v, shards).retrieve(
            self.q, "topic", self.who, policy, scorer, threshold=1.)
        self.assertEqual(scorer.seen, 5)
        self.assertEqual([r.handle for r in result], ["0", "1"])
        self.assertFalse(self.search(threshold=1.))
        self.assertFalse(self.search(query=View(())))
        self.assertFalse(self.search(query=View((replace(self.left, time="else"),))))

    def test_top_20_does_not_enlarge_release(self):
        records = [replace(self.source, handle=f"unit-{i:02d}") for i in range(24)]
        policy = Policy(self.v, [replace(self.grant, handle=e.handle) for e in records])
        scorer = Recorder()
        result = self.graph(*records).retrieve(
            self.q, "topic", self.who, policy, scorer, threshold=0., candidate_limit=20)
        self.assertEqual(scorer.seen, 20)
        self.assertEqual(len(result), 2)
        for value in [True, 2.5, 0, -2]:
            with self.assertRaises(ValueError):
                self.search(candidate_limit=value)

    def test_field_scope_rechecked_on_reuse(self):
        fragment, = self.search()
        self.assertNotIn("left", repr(fragment))
        for expanded in [self.view, View((self.left,)), View(()), View((self.right,))]:
            self.assertFalse(self.policy.allows(
                self.who, self.v, replace(fragment, visible=expanded)))

    def test_combination_requires_one_exam_and_one_subject(self):
        a = replace(self.source, observations=self.q)
        b = replace(self.source, observations=View((self.right,)), handle="second")
        self.policy.put(replace(self.grant, handle=b.handle, fields=frozenset({"right"})))

        def count(another):
            return self.graph(a, another).count_support(
                self.who, self.policy, "topic", {"left": State.PRESENT, "right": State.ABSENT})
        self.assertEqual(count(b), 1)
        self.assertEqual(count(replace(b, exam="different")), 0)
        self.assertEqual(count(replace(b, subject="different")), 0)
        with self.assertRaises(ValueError):
            replace(b, original=False)
        with self.assertRaises(ValueError):
            self.graph(a, a)


if __name__ == "__main__":
    unittest.main()
