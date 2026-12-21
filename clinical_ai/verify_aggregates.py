"""Check selected aggregate identities in a local English main manuscript (DOCX)."""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from decimal import Decimal
from math import sqrt
from zipfile import BadZipFile, ZipFile

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
COUNT = r"([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
RATE = r"(-?[0-9]+\.[0-9]{2})"
MEASURES = (
    "Patient-level accuracy", "Sensitivity", "Specificity",
    "Positive predictive value", "Negative predictive value", "Exact diagnostic agreement",
)
METHODS = (
    "Standard template alone", "Local retrieval", "Federated BM25",
    "Federated dense retrieval", "Cross-hospital retrieval (our method)",
)
HEADERS = (
    ("Measure", "Template alone", "Template with cross-hospital evidence", "Difference (95% CI)"),
    ("Workflow", "Correct binary classification", "True positives", "False positives",
     "Exact matches in positive cases", "Exact matches overall"),
)


class CheckError(ValueError):
    """Either a changed source layout or an inconsistent aggregate."""


def check(condition, where):
    if not condition:
        raise CheckError(where)


def number(string):
    return int(string.replace(",", ""))


def ratio(a, n):
    check(0 <= a <= n and n > 0, "Invalid numerator or denominator")
    return Decimal(100 * a) / n


def same(value, shown, where):
    check(f"{value:.2f}" == shown, f"{where}: percentage or percentage-point mismatch")


def capture(text, pattern, where):
    matches = list(re.finditer(pattern, text))
    check(len(matches) == 1, f"{where}: missing or ambiguous field, check document layout")
    return matches[0].groups()


def read_source(path):
    # Read Word text only. Never expand the archive on disk or follow external relationships.
    with ZipFile(path) as z:
        check(z.getinfo("word/document.xml").file_size <= 16 * 1024**2, "Oversized Word XML")
        xml = z.read("word/document.xml")
    check(b"<!DOCTYPE" not in xml and b"<!ENTITY" not in xml, "Unsupported XML declarations")
    body = ET.fromstring(xml).find(W + "body")
    check(body is not None, "Missing Word document body")

    def text(node):
        return " ".join("".join(t.text or "" for t in node.iter(W + "t")).split())

    tables = {}
    for table in body.findall(W + "tbl"):
        rows = [tuple(text(cell) for cell in row.findall(W + "tc"))
                for row in table.findall(W + "tr")]
        if rows and rows[0] in HEADERS:
            header = rows[0]
            check(header not in tables, "Duplicate table")
            check(all(len(row) == len(header) for row in rows), "Unexpected table width")
            data = {row[0]: row[1:] for row in rows[1:]}
            check(len(data) == len(rows) - 1, "Duplicate row label")
            tables[header] = data
    check(set(tables) == set(HEADERS), "Missing Table 1 or Table 2, check headers")
    return tables[HEADERS[0]], tables[HEADERS[1]], "\n".join(map(text, body.findall(W + "p")))


def cell(value, denominator, where):
    m = re.fullmatch(COUNT + r" \(" + RATE + r"%?\)", value)
    check(m, f"{where}: expected count (percentage)")
    count = number(m[1])
    same(ratio(count, denominator), m[2], where)
    return count


@dataclass(frozen=True)
class Counts:
    tp: int
    fn: int
    tn: int
    fp: int
    exact_positive: int

    def __post_init__(self):
        check(min(self.tp, self.fn, self.tn, self.fp) >= 0, "Negative confusion count")
        check(0 <= self.exact_positive <= self.tp, "Infeasible exact matches in positive cases")

    @property
    def correct(self):
        return self.tp + self.tn


def table_one(rows, text):
    check(set(rows) == set(MEASURES), "Unexpected Table 1 measures")
    n, pos, neg = map(number, capture(text,
        rf"Denominators were {COUNT} for accuracy and exact agreement, {COUNT} "
        rf"for sensitivity and {COUNT} for specificity", "Table 1 reference totals"))
    p0, p1, m0, m1 = map(number, capture(text,
        rf"denominators were {COUNT} and {COUNT} positive predictions for positive "
        rf"predictive value and {COUNT} and {COUNT} negative predictions", "Table 1 predictive totals"))
    check(n == pos + neg == p0 + m0 == p1 + m1, "Table 1 totals")
    diffs, counts = {}, {}
    for name, denominators in zip(MEASURES, [(n, n), (pos, pos), (neg, neg), (p0, p1), (m0, m1), (n, n)]):
        a, b = [cell(rows[name][i], d, f"Table 1 {name}, column {i+2}") for i, d in enumerate(denominators)]
        counts[name] = (a, b)
        delta = ratio(b, denominators[1]) - ratio(a, denominators[0])
        shown, = capture(rows[name][2], rf"^{RATE} \(", f"Table 1 {name} difference")
        same(delta, shown, name)
        diffs[name] = shown
    matrices = {}
    for i, model in enumerate(("template", "template_with_evidence")):
        acc, tp, tn, ppv, npv, exact = [counts[k][i] for k in MEASURES]
        c = Counts(tp, pos - tp, tn, neg - tn, exact - tn)
        check((acc, ppv, npv) == (c.correct, tp, tn), f"Table 1 {model} numerators")
        check(tp + c.fp == (p0, p1)[i] and tn + c.fn == (m0, m1)[i], "Predictive denominators")
        matrices[model] = asdict(c)
    return {"n": n, "reference_positive": pos, "confusion": matrices, "differences_pp": diffs}


def table_two(rows, text):
    check(set(rows) == set(METHODS), "Unexpected Table 2 workflows")
    n, pos, neg = map(number, capture(text,
        rf"All five workflows used the same {COUNT} women .*?use the {COUNT} reference-positive "
        rf"women as the denominator\. The denominator for false positives is the {COUNT} reference-negative",
        "Table 2 totals"))
    check(pos + neg == n, "Table 2 totals")
    matrices = {}
    for method in METHODS:
        acc, tp, fp, exact_pos, exact_all = [
            cell(v, d, f"Table 2 {method}, column {i+2}")
            for i, (v, d) in enumerate(zip(rows[method], [n, pos, neg, pos, n]))]
        c = Counts(tp, pos - tp, neg - fp, fp, exact_pos)
        check((acc, exact_all) == (c.correct, c.tn + exact_pos), f"Table 2 {method} identities")
        matrices[method] = c
    cross = matrices[METHODS[-1]]
    gains = {name: {"accuracy_pp": f"{ratio(cross.correct, n)-ratio(c.correct, n):.2f}",
                    "exact_positive_pp": f"{ratio(cross.exact_positive, pos)-ratio(c.exact_positive, pos):.2f}"}
             for name, c in matrices.items() if name != METHODS[-1]}
    return {"n": n, "reference_positive": pos, "confusion": {k: asdict(v) for k, v in matrices.items()},
            "differences_vs_comparators": gains}


def paired_effect(n, improved, worsened):
    """Paired change using sample variance of indicators in {-1, 0, 1}."""
    check(n > 1 and min(improved, worsened) >= 0 and improved + worsened <= n, "Impossible paired counts")
    net = improved - worsened
    half_width = 100 * 1.96 * sqrt((n * (improved + worsened) - net * net) / (n * n * (n - 1)))
    effect = 100 * net / n
    return tuple(f"{x:.2f}" for x in (effect, effect - half_width, effect + half_width))


def paired_accuracy(text, external):
    m = external["confusion"]
    ref, new = (m[METHODS[i]] for i in (1, -1))
    n = external["n"]
    gain, lo, hi, a, b, diff = capture(text,
        rf"outperforming local retrieval by {RATE} percentage points \(paired 95% CI {RATE}[–-]{RATE}\)\. "
        rf"Cross-hospital retrieval alone classified {COUNT} women correctly and local retrieval alone "
        rf"classified {COUNT} correctly, a net gain of {COUNT}", "Paired accuracy")
    a, b, diff = map(number, (a, b, diff))
    common = ref["tp"] + ref["tn"] - b
    check(0 <= common == new["tp"] + new["tn"] - a and common + a + b <= n and a - b == diff,
          "External paired margins")
    check(paired_effect(n, a, b) == (gain, lo, hi), "External accuracy difference or interval")
    return {"difference_pp": gain, "ci95_pp": [lo, hi], "net_correct": diff}


def shared_positive_cases(text, external):
    """Read the common-positive counts from prose. They are not identifiable from margins."""
    matrices = external["confusion"]
    cross = matrices[METHODS[-1]]
    check(cross["fn"] == 0, "Shared-positive check requires complete detection by cross-hospital retrieval")
    rows = (
        capture(text, rf"Among {COUNT} cases detected by both local and cross-hospital retrieval, "
                rf"exact matches increased from {COUNT} \({RATE}%\) to {COUNT} \({RATE}%\)", "Local subset"),
        capture(text, rf"Among {COUNT} cases detected by both our method and federated BM25, "
                rf"our method yielded {COUNT} exact matches \({RATE}%\) and BM25 yielded {COUNT} "
                rf"\({RATE}%\)", "BM25 subset"),
        capture(text, rf"For {COUNT} cases detected by both our method and federated dense retrieval, "
                rf"the counts were {COUNT} \({RATE}%\) and {COUNT} \({RATE}%\)", "Dense subset"),
    )
    result = {}
    for i, (n, a, ra, b, rb) in enumerate(rows, 1):
        other = matrices[METHODS[i]]
        if i == 1:
            a, ra, b, rb = b, rb, a, ra
        n, a, b = map(number, (n, a, b))
        check(n == other["tp"] and b == other["exact_positive"], "Common detections vs Table 2")
        check(0 <= cross["exact_positive"] - a <= other["fn"], "Infeasible matches outside common subset")
        same(ratio(a, n), ra, "Cross-hospital exact rate within subset")
        same(ratio(b, n), rb, "Comparator exact rate within subset")
        result[METHODS[i]] = {"n": n, "cross_exact": a, "comparator_exact": b,
                              "difference_pp": f"{ratio(a, n)-ratio(b, n):.2f}"}
    return result


def reader_study(text):
    vals = capture(text,
        rf"Across {COUNT} paired readings, errors fell from {COUNT} \({RATE}%\) to {COUNT} "
        rf"\({RATE}%\) with assistance, a reduction of {RATE} percentage points \(paired 95% CI {RATE}[–-]{RATE}\)\. "
        rf"Clinicians corrected {COUNT} of the {COUNT} initial errors \({RATE}%\) and introduced {COUNT} errors "
        rf"among {COUNT} initially correct readings \({RATE}%\)\. Both readings were correct in {COUNT} cases "
        rf"and incorrect in {COUNT}", "Assisted reader counts")
    n, pre, r0, post, r1, gain, lo, hi, a, base, ra, b, valid, rb, both_ok, both_bad = vals
    n, pre, post, a, b, base, valid, both_ok, both_bad = map(number,
        (n, pre, post, a, b, base, valid, both_ok, both_bad))
    check(pre == base == a + both_bad and post == b + both_bad and valid == both_ok + b == n - pre,
          "Assisted reader paired counts")
    for count, den, rate in ((pre, n, r0), (post, n, r1), (a, pre, ra), (b, valid, rb)):
        same(ratio(count, den), rate, "Reader rates")
    check(paired_effect(n, a, b) == (gain, lo, hi), "Paired reader difference or interval")
    ru, other, total, gap = capture(text,
        rf"final error rate of {RATE}% \({COUNT}/{COUNT}\).*?final error rate was {RATE} percentage "
        "points lower in the assisted group", "Unassisted reader rate")
    check(n == number(total), "Unequal reader denominators")
    same(ratio(number(other), n), ru, "Unassisted reader rate")
    same(ratio(number(other), n) - ratio(post, n), gap, "Descriptive reader contrast")
    return {"n_pairs": n, "assisted_reduction_pp": gain, "ci95_pp": [lo, hi],
            "descriptive_final_gap_pp": gap}


def verify(path, *, tables_only=False):
    t1, t2, text = read_source(path)
    all_sites, external = table_one(t1, text), table_two(t2, text)
    result = {"table_1": all_sites, "table_2": external}
    if not tables_only:
        result["paired_external_accuracy"] = paired_accuracy(text, external)
        result["shared_positive_cases"] = shared_positive_cases(text, external)
        result["reader_study"] = reader_study(text)
        check(result["reader_study"]["n_pairs"] == all_sites["n"], "Reader study size vs legend")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", help="Local DOCX with the expected aggregate tables and legends")
    parser.add_argument("--tables-only", action="store_true", help="Skip Results prose checks")
    parser.add_argument("--json", action="store_true", help="Print recalculated aggregates as JSON")
    args = parser.parse_args(argv)
    try:
        out = verify(args.document, tables_only=args.tables_only)
    except (CheckError, BadZipFile, ET.ParseError, KeyError, OSError, RuntimeError, ValueError) as exc:
        # Do not echo untrusted document text or absolute paths into logs.
        msg = str(exc) if isinstance(exc, CheckError) else "Cannot parse DOCX or unsupported file"
        print("FAIL:", msg, file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(out, indent=2, sort_keys=True))
    else:
        print("PASS:", ", ".join(out), "(aggregate arithmetic only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
