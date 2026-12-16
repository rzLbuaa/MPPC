import contextlib
import io
from datetime import datetime, timedelta, timezone
import unittest
from unittest.mock import patch

from clinical_ai.__main__ import main
from clinical_ai.evidence import Access, EvidenceGraph, Evidence, Grant, Policy, Shard
from clinical_ai.federation import Version
from clinical_ai.observations import Finding, State, View
from clinical_ai.ranker import Ranker
from clinical_ai.workflow import evaluate_inputs, Prediction


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.ver = Version("model", "index", "policy")
        self.who = Access("facility", "user", "purpose")
        self.q = View((Finding("key", "part", State.SUSPECTED),))
        source = Evidence("first", "v", "object", "item", "token", self.q)
        self.graph = EvidenceGraph(self.ver, (Shard(self.ver, [source]),))
        grant = Grant(self.who, self.ver, "first", "v",
                      datetime.now(timezone.utc) + timedelta(seconds=60),
                      match=True, fields=frozenset({"key"}))
        self.policy = Policy(self.ver, [grant])

    def evaluate(self, callback, **kwargs):
        return evaluate_inputs("text", self.q, "token", self.graph, self.who, self.policy,
                               Ranker(), callback, threshold=0., **kwargs)

    def test_no_result_is_never_negative(self):
        def timeout(_):
            raise TimeoutError
        result = self.evaluate(timeout)
        self.assertTrue(all(x.manual_required and x.attempts == 6 for x in result.values()))

    def test_manual_after_retry_and_condition_isolation(self):
        requests = []

        def attempt(req):
            requests.append((bool(req.original_text), bool(req.template), bool(req.evidence)))
            if len(requests) % 2:
                return None
            return Prediction({"symbol"})

        result = self.evaluate(attempt, retries=1)
        self.assertEqual(requests[1::2], [(True, False, False), (False, True, False),
                                          (True, False, True), (False, True, True)])
        self.assertTrue(all(x.attempts == 2 and not x.manual_required for x in result.values()))

    def test_unavailable_citation_and_revocation(self):
        with self.assertRaises(PermissionError):
            self.evaluate(lambda _: Prediction({"symbol"}, {"invalid"}))

        def revoke(req):
            if req.evidence:
                self.policy.revoke(self.who, "first")
            return Prediction({"symbol"})
        with self.assertRaises(PermissionError):
            self.evaluate(revoke)

    def test_no_output_without_flag(self):
        with patch("clinical_ai.supplement.analyse_supplement", return_value={"private": 1}):
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                self.assertEqual(main(["supplement", "unused"]), 0)
            self.assertNotIn("private", text.getvalue())

    def test_self_check(self):
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            self.assertEqual(main(["check"]), 0)
        self.assertEqual(text.getvalue(), "Offline self-check passed.\n")


if __name__ == "__main__":
    unittest.main()
