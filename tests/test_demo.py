"""The public example discloses only a fixed synthetic trace."""
import contextlib
import io
import json
import unittest
from unittest.mock import patch

from clinical_ai.__main__ import main
from clinical_ai.demo import run
from clinical_ai.preview import render


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace = run()

    def test_policy(self):
        t = self.trace
        self.assertEqual(t["selection"]["match_only"], ["S3"])
        self.assertEqual(t["selection"]["no_match"], ["S4"])
        self.assertEqual(t["selection"]["expired"], ["S5"])
        self.assertEqual(t["selection"]["fields"], ["marker"])
        self.assertEqual(t["unit_source_before_projection"], "inferred")
        self.assertTrue(t["selection"]["hidden_edit_unchanged"])
        self.assertTrue(t["private_adapter_absent_and_blocked"])
        self.assertEqual(t["after_revocation"], {"cached_source_denied": True,
                                               "fresh_citations": ["S2"]})

    def test_review_and_input_separation(self):
        c = self.trace["conditions"]
        self.assertEqual([r["citations"] for r in c.values()],
                         [[], [], ["S1", "S2"], ["S1", "S2"]])
        self.assertEqual([r["input"] for r in c.values()], ["Free text", "Template"] * 2)
        self.assertEqual([r["role"] for r in self.trace["claims"]], ["support", "counter"])
        r = self.trace["review"]
        self.assertEqual(r["checked"], 2)
        self.assertNotEqual(r["initial"], r["signed"])
        self.assertEqual(r["reviewers"], 3)

    def test_repeatable_offline_cli(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["demo", "--json"]), 0)
        self.assertEqual(json.loads(out.getvalue()), self.trace)

    def test_html_is_self_contained(self):
        page = render(self.trace)
        self.assertIn("SYNTHETIC", page)
        self.assertEqual(page.count('type="radio"'), 4)
        for i in range(4):
            self.assertIn(f'label for="case{i}"', page)
            self.assertIn(f'section class="case{i}"', page)
        for marker in ("<script", "http:", "https:", "local-string", "local_only", "exam-S"):
            self.assertNotIn(marker, page)
            self.assertNotIn(marker, json.dumps(self.trace))

    def test_no_aggregate_echo_by_default(self):
        with patch("clinical_ai.verify_aggregates.verify", return_value={"table": "sentinel"}):
            for args in ([], ["--tables-only"], ["--json"]):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(main(["verify-manuscript", "unused", *args]), 0)
                self.assertEqual("sentinel" in out.getvalue(), "--json" in args)


if __name__ == "__main__":
    unittest.main()
