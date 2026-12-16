"""Exercise schema checks entirely in memory, without any study fixtures."""
import json
import unittest
from importlib.util import find_spec

from clinical_ai.supplement import _HEADERS, _analyse


def _mock_document(lang):
    from docx import Document

    doc = Document()
    body = {}
    # Two anonymous rows with identical rates exercise the two site blocks.
    unit = [2, 1, 1, 2] + [2] * 4 + [0]
    for i, k in enumerate((15, 16)):
        body[k] = [[str(i), *unit], [("Subtotal", "小计")[lang], *unit]]
    body[16].append([("All", "全部")[lang], *(2 * x for x in unit)])
    group_names = (["Overall", "Contributors", "Non-contributors"],
                   ["全体", "数据提供", "未提供数据"])[lang]
    body[19] = [
        [name, size, 2 * size, size, *([100] * 4), 0, 0]
        for name, size in zip(group_names, [2, 1, 1])
    ]
    for k, labels, total in (
        (83, (["Exact match", "Mismatch"], ["完全匹配", "失配"]), 2),
        (86, (["Correct", "Incorrect"], ["正确", "错误"]), 4),
    ):
        body[k] = [
            [labels[lang][0], total, 0, total], [labels[lang][1], 0, 0, 0],
            [("Total", "合计")[lang], total, 0, total],
        ]
    body[88] = []
    for i in range(8):
        probability = (7 - i) / 7
        cell = f"{2 * int(i == 0)} / {2 * int(i == 7)}"
        body[88].append([i + 1, probability, cell, cell, cell, probability, cell])
    for k in range(1, 90):
        if k not in body:
            doc.add_table(rows=1, cols=1)
            continue
        doc.add_paragraph(("Supplementary Table", "补充表")[lang] + f" S{k} | Test")
        header = _HEADERS[k][lang].split("|")
        t = doc.add_table(rows=0, cols=len(header))
        for values in [header, *body[k]]:
            for cell, value in zip(t.add_row().cells, values, strict=True):
                cell.text = str(value)
    return doc


@unittest.skipUnless(find_spec("docx"), "optional python-docx missing")
class SupplementTests(unittest.TestCase):
    def test_both_languages(self):
        result = _analyse(_mock_document(0))
        self.assertEqual(result, _analyse(_mock_document(1)))
        self.assertEqual(result["grouped_scores"]["C0"]["roc_auc"], 1)
        self.assertEqual(result["positive_pairs"]["change"], 0)
        json.dumps(result, allow_nan=False)

    def test_no_echo_on_bad_cells(self):
        doc = _mock_document(0)
        for k, i, j in [(15, 0, 1), (16, 2, 0), (19, 1, 2), (83, 1, 1), (86, 2, 0), (88, 1, 2)]:
            cell = doc.tables[k - 1].cell(i, j)
            old = cell.text
            cell.text = "unprintable"
            with self.subTest(k=k):
                with self.assertRaises(ValueError) as error:
                    _analyse(doc)
                self.assertNotIn("unprintable", str(error.exception))
            cell.text = old

    def test_wrong_margins_and_captions(self):
        doc = _mock_document(1)
        doc.tables[82].cell(1, 2).text = "1"
        with self.assertRaisesRegex(ValueError, "margins"):
            _analyse(doc)
        doc.paragraphs[0].text = "Wrong"
        with self.assertRaisesRegex(ValueError, "position"):
            _analyse(doc)
