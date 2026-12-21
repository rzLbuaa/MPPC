"""Synthetic fixtures exercise the arithmetic and the supported Word layout."""

import io
import unittest
from contextlib import redirect_stderr
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from clinical_ai import verify_aggregates as checks


def mock_docx(replace=None):
    """Tiny, invented examples. Use no participant records or manuscript files."""
    w = checks.W
    root = ET.Element(w + "document")
    body = ET.SubElement(root, w + "body")

    def paragraph(parent, text):
        p = ET.SubElement(parent, w + "p")
        ET.SubElement(ET.SubElement(p, w + "r"), w + "t").text = text

    def table(rows):
        tab = ET.SubElement(body, w + "tbl")
        for row in rows:
            tr = ET.SubElement(tab, w + "tr")
            for v in row:
                paragraph(ET.SubElement(tr, w + "tc"), v)

    table([["Unrelated table"]])
    values = [
        ("6 (60.00)", "7 (70.00)", "10.00"),
        ("2 (50.00)", "3 (75.00)", "25.00"),
        ("4 (66.67)", "4 (66.67)", "0.00"),
        ("2 (50.00)", "3 (60.00)", "10.00"),
        ("4 (66.67)", "4 (80.00)", "13.33"),
        ("5 (50.00)", "7 (70.00)", "20.00"),
    ]
    table([checks.HEADERS[0]] + [
        (m, a, b, f"{d} (unused interval)") for m, (a, b, d) in zip(checks.MEASURES, values)])
    paragraph(body, "Denominators were 10 for accuracy and exact agreement, 4 for sensitivity and "
              "6 for specificity. The denominators were 4 and 5 positive predictions for positive "
              "predictive value and 6 and 5 negative predictions.")
    table([checks.HEADERS[1]] + [
        (m, "3 (50.00)", "1 (50.00)", "2 (50.00)", "1 (50.00)", "3 (50.00)")
        for m in checks.METHODS[:-1]] + [
        (checks.METHODS[-1], "5 (83.33)", "2 (100.00)", "1 (25.00)", "2 (100.00)", "5 (83.33)")])
    paragraph(body, "All five workflows used the same 6 women for comparison. The two counts use "
              "the 2 reference-positive women as the denominator. The denominator for false "
              "positives is the 4 reference-negative women.")
    paragraph(body, "Scores rose, outperforming local retrieval by 33.33 percentage points "
              "(paired 95% CI -7.99–74.65). Cross-hospital retrieval alone classified 2 women correctly "
              "and local retrieval alone classified 0 correctly, a net gain of 2.")
    paragraph(body, "Among 1 cases detected by both local and cross-hospital retrieval, exact matches "
              "increased from 1 (100.00%) to 1 (100.00%).")
    paragraph(body, "Among 1 cases detected by both our method and federated BM25, our method yielded "
              "1 exact matches (100.00%) and BM25 yielded 1 (100.00%). For 1 cases detected by both "
              "our method and federated dense retrieval, the counts were 1 (100.00%) and 1 (100.00%).")
    paragraph(body, "Across 10 paired readings, errors fell from 4 (40.00%) to 3 (30.00%) with "
              "assistance, a reduction of 10.00 percentage points (paired 95% CI -25.18–45.18). "
              "Clinicians corrected 2 of the 4 initial errors (50.00%) and introduced 1 errors among "
              "6 initially correct readings (16.67%). Both readings were correct in 5 cases and "
              "incorrect in 2.")
    paragraph(body, "Unassisted clinicians had a final error rate of 40.00% (4/10). The final error "
              "rate was 10.00 percentage points lower in the assisted group.")
    xml = ET.tostring(root, encoding="unicode")
    if replace:
        old, new = replace
        if old not in xml:
            raise ValueError("Bad test fixture substitution")
        xml = xml.replace(old, new, 1)
    file = io.BytesIO()
    with ZipFile(file, "w") as z:
        z.writestr("word/document.xml", xml)
    return file


class VerifyAggregateTests(unittest.TestCase):
    def test_synthetic_manuscript(self):
        result = checks.verify(mock_docx())
        self.assertEqual(result["table_1"]["confusion"]["template"]["exact_positive"], 1)
        self.assertEqual(result["paired_external_accuracy"]["difference_pp"], "33.33")
        self.assertEqual(result["reader_study"]["descriptive_final_gap_pp"], "10.00")
        self.assertEqual(result["shared_positive_cases"]["Federated BM25"]["n"], 1)

    def test_reject_inconsistencies(self):
        for change in [
            ("6 (60.00)", "6 (61.00)"), ("13.33 (unused", "13.34 (unused"),
            ("1 (25.00)", "0 (0.00)"), ("5 (83.33)", "4 (66.67)"),
            ("Both readings were correct in 5", "Both readings were correct in 4"),
            ("1 exact matches (100.00%)", "0 exact matches (0.00%)"),
            ("33.33 percentage points", "33.32 percentage points"),
            ("the same 6 women", "the same 7 women"), ("Specificity", "Unknown field"),
        ]:
            with self.subTest(change=change), self.assertRaises(checks.CheckError):
                checks.verify(mock_docx(change))

    def test_missing_prose_requires_explicit_opt_out(self):
        change = ("Across 10 paired", "Other 10 paired")
        with self.assertRaises(checks.CheckError):
            checks.verify(mock_docx(change))
        self.assertEqual(set(checks.verify(mock_docx(change), tables_only=True)), {"table_1", "table_2"})

    def test_invalid_pairs(self):
        for a, b in ((3, 3), (-1, 2)):
            with self.assertRaises(checks.CheckError):
                checks.paired_effect(5, a, b)

    def test_bad_file(self):
        with redirect_stderr(io.StringIO()):
            self.assertEqual(checks.main(["missing-case-free-document.docx"]), 1)


if __name__ == "__main__":
    unittest.main()
