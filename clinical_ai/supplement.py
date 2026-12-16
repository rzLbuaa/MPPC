"""Read selected aggregate tables from a separate, trusted v52 supplement."""
from __future__ import annotations

from math import isfinite
from pathlib import Path
import re

from .metrics import CONDITIONS, grouped_scores, site_summary


# Header signatures are schema, not row-level measurements. Each pair gives the
# English and Chinese column sequences, in precisely the same order.
_SITE = (
    "Centre|Participants|A|Positive|Labels|C0|C1|C2|C3|Unmatched in C3",
    "中心|人数|A类|阳性|标签数|C0|C1|C2|C3|C3未匹配",
)
_HEADERS = {
    15: _SITE,
    16: _SITE,
    19: (
        "Group|Centres|Participants|Positive|C0|C1|C2|C3|C2−C0|C3−C1",
        "分组|中心|人数|阳性人数|C0|C1|C2|C3|C2−C0|C3−C1",
    ),
    83: (
        "C0 versus reference|C3 exact match|C3 mismatch|Total",
        "C0 与参考集合的关系|C3 完全匹配|C3 失配|合计",
    ),
    86: (
        "Before assistance|Correct after assistance|Incorrect after assistance|Total",
        "辅助前判读|辅助后正确|辅助后错误|合计",
    ),
    88: (
        "Bin|C0–C2 score|C0 pos. / neg.|C1 pos. / neg.|C2 pos. / neg.|C3 score|C3 pos. / neg.",
        "档次|C0–C2 分值|C0 阳 / 阴|C1 阳 / 阴|C2 阳 / 阴|C3 分值|C3 阳 / 阴",
    ),
}


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _count(text):
    text = text.strip()
    _check(re.fullmatch(r"[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+", text), "Invalid integer cell")
    return int(text.replace(",", ""))


def _decimal(text):
    text = text.strip().replace("−", "-")
    _check(re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?", text), "Invalid decimal cell")
    x = float(text)
    _check(isfinite(x), "Non-finite cell")
    return x


def _read(document):
    """Validate document layout before interpreting any count columns."""
    from docx.text.paragraph import Paragraph
    from docx.oxml.ns import qn

    tables = document.tables
    _check(len(tables) == 89, "Expected the v52 supplement table sequence")
    rows, lang = {}, None
    for k, versions in _HEADERS.items():
        table = tables[k - 1]
        previous = table._tbl.getprevious()
        _check(previous is not None and previous.tag == qn("w:p"), f"Missing caption S{k}")
        caption = Paragraph(previous, table._parent).text.strip()
        _check(re.match(rf"^(Supplementary Table|补充表)\s*S{k}\s*[|｜]\s*\S", caption),
               f"Incorrect table position S{k}")
        matrix = [[c.text.strip() for c in row.cells] for row in table.rows]
        _check(len(matrix) >= 2, f"Empty table S{k}")
        header = matrix[0]
        if lang is None:
            lang = 0 if header == versions[0].split("|") else 1
        _check(header == versions[lang].split("|") and all(len(r) == len(header) for r in matrix),
               f"Incompatible header or row width in S{k}")
        rows[k] = matrix[1:]
    return rows, lang


def _sum_rows(rows):
    return [sum(column) for column in zip(*rows, strict=True)]


def _sites(tables, lang):
    keys, rows = set(), []
    for k in (15, 16):
        block = tables[k] if k == 15 else tables[k][:-1]
        _check(len(block) > 1 and block[-1][0] == ("Subtotal", "小计")[lang],
               f"Missing subtotal in S{k}")
        local = []
        for key, *values in block[:-1]:
            _check(key and key not in keys, f"Empty or repeated site key in S{k}")
            keys.add(key)
            nums = list(map(_count, values))
            n, neg, pos, labels, *matched, unmatched = nums
            _check(n > 0 and n == neg + pos and labels >= n and
                   all(m <= labels for m in matched) and matched[-1] + unmatched == labels,
                   f"Inconsistent site counts in S{k}")
            local.append(nums)
        _check(_sum_rows(local) == list(map(_count, block[-1][1:])), f"Subtotal mismatch in S{k}")
        rows.extend(local)
    totals = _sum_rows(rows)
    last = tables[16][-1]
    _check(last[0] == ("All", "全部")[lang] and list(map(_count, last[1:])) == totals,
           "Grand total mismatch in S16")
    stats = site_summary([r[3] for r in rows], [r[4:8] for r in rows])
    return stats, totals


def _groups(rows, lang, stats, totals):
    """Check role-specific summaries from S19 at their printed precision."""
    expected = (
        ["Overall", "Contributors", "Non-contributors"],
        ["全体", "数据提供", "未提供数据"],
    )[lang]
    _check([row[0] for row in rows[:3]] == expected, "Unexpected group order in S19")
    sizes, rates = [], []
    for row in rows[:3]:
        centres, participants, positives = map(_count, row[1:4])
        _check(0 < centres <= participants and positives <= participants, "Invalid S19 counts")
        sizes.append([centres, participants, positives])
        values = [_decimal(x) / 100 for x in row[4:]]
        _check(all(0 <= v <= 1 for v in values[:4]) and
               all(abs(values[j + 2] - values[j] - values[j + 4]) <= 0.000151
                   for j in range(2)), "Inconsistent S19 differences")
        rates.append(values)
    _check(sizes[0] == _sum_rows(sizes[1:]) == [stats["n_sites"], totals[0], totals[2]],
           "S19 and site totals disagree")
    names = (*CONDITIONS, "C2-C0", "C3-C1")
    exact = [stats["rates"][c]["mean"] for c in CONDITIONS]
    exact += [stats["comparisons"][c]["mean"] for c in names[4:]]
    for j, mean in enumerate(exact):
        combined = sum(rates[i][j] * sizes[i][0] for i in (1, 2)) / sizes[0][0]
        _check(max(abs(mean - rates[0][j]), abs(mean - combined)) <= 0.0000501,
               "S19 means disagree with S15 and S16")
    return {name: dict(zip(names, rates[i])) for i, name in
            enumerate(("contributors", "non_contributors"), 1)}


def _paired(rows, labels, n):
    _check([r[0] for r in rows] == labels, "Invalid paired-table row order")
    counts = [list(map(_count, row[1:])) for row in rows]
    _check(all(a + b == total for a, b, total in counts) and
           counts[2] == _sum_rows(counts[:2]) and counts[2][2] == n and n > 0,
           "Inconsistent paired-table margins")
    both, losses, before = counts[0]
    gains, neither, _ = counts[1]
    return dict(both=both, losses=losses, gains=gains, neither=neither,
                before=before / n, after=counts[2][0] / n, change=(gains - losses) / n)


def _scores(rows, totals):
    _check(len(rows) == 8 and [_count(row[0]) for row in rows] == list(range(1, 9)),
           "Expected eight ordered bins in S88")
    result = {}
    for condition, column in zip(CONDITIONS, (2, 3, 4, 6), strict=True):
        scores = [_decimal(r[5 if condition == "C3" else 1]) for r in rows]
        _check(all(a >= b for a, b in zip(scores, scores[1:])), "Unordered S88 scores")
        pos, neg = [], []
        for row in rows:
            fields = row[column].split("/")
            _check(len(fields) == 2, "Invalid S88 class counts")
            pos.append(_count(fields[0]))
            neg.append(_count(fields[1]))
        _check([sum(neg), sum(pos)] == totals[1:3], "S88 and site class totals disagree")
        result[condition] = grouped_scores(scores, pos, neg)
    return result


def _analyse(document):
    rows, lang = _read(document)
    sites, totals = _sites(rows, lang)
    positive = _paired(rows[83], (["Exact match", "Mismatch", "Total"],
                                  ["完全匹配", "失配", "合计"])[lang], totals[2])
    physicians = _paired(rows[86], (["Correct", "Incorrect", "Total"],
                                   ["正确", "错误", "合计"])[lang], totals[0])
    return {
        "sites": sites,
        "groups": _groups(rows[19], lang, sites, totals),
        "positive_pairs": positive,
        "physician_pairs": physicians,
        "grouped_scores": _scores(rows[88], totals),
    }


def analyse_supplement(path: str | Path) -> dict:
    """Return anonymous numeric summaries from a local English or Chinese DOCX."""
    try:
        from docx import Document
    except ImportError:
        raise ImportError("The supplement reader requires python-docx") from None
    source = Path(path)
    _check(source.suffix.lower() == ".docx" and source.is_file(), "Expected a local DOCX file")
    try:
        document = Document(source)
    except Exception:
        raise ValueError("Cannot read the supplied DOCX file") from None
    return _analyse(document)
