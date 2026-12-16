"""Aggregate evaluation of diagnosis sets, paired outcomes, scores and retrieval.

All rates are fractions. An undefined proportion is None. Nothing is read,
printed or persisted by these functions.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from math import fsum, isfinite, sqrt
from numbers import Integral, Real

import numpy as np
from scipy.stats import binomtest, t

CONDITIONS = ("C0", "C1", "C2", "C3")


def _count(x: Integral) -> int:
    if isinstance(x, bool) or not isinstance(x, Integral) or x < 0:
        raise ValueError("Counts must be non-negative integers")
    return int(x)


def _unit(x: Real) -> float:
    if isinstance(x, bool) or not isinstance(x, Real) or not 0 <= x <= 1:
        raise ValueError("Expected a finite number in [0, 1]")
    return float(x)


def _flag(x: object) -> bool:
    if not isinstance(x, (Integral, np.bool_)) or x not in (0, 1):
        raise ValueError("Expected a boolean or binary integer")
    return bool(x)


def _ratio(a, b):
    return a / b if b else None


def binary_metrics(tp: int, fn: int, fp: int, tn: int) -> dict:
    """Binary contingency counts in reference-positive, reference-negative order."""
    tp, fn, fp, tn = map(_count, (tp, fn, fp, tn))
    n = tp + fn + fp + tn
    if not n:
        raise ValueError("Empty contingency table")
    return dict(
        tp=tp, fn=fn, fp=fp, tn=tn,
        sensitivity=_ratio(tp, tp + fn),
        specificity=_ratio(tn, tn + fp),
        ppv=_ratio(tp, tp + fp),
        npv=_ratio(tn, tn + fn),
        f1=_ratio(2 * tp, 2 * tp + fp + fn),
        accuracy=(tp + tn) / n,
    )


def grouped_scores(scores, positives, negatives, threshold=0.5) -> dict:
    """Group equal-valued probabilities before accumulating ROC and PR statistics.

    Positive and negative counts refer to true outcomes in each bin. The
    threshold is inclusive and affects only the binary classification metrics.
    """
    threshold = _unit(threshold)
    bins = defaultdict(lambda: [0, 0])
    for score, p, q in zip(scores, positives, negatives, strict=True):
        score, p, q = _unit(score), _count(p), _count(q)
        if p + q:
            bins[score][0] += p
            bins[score][1] += q
    total_p = sum(p for p, _ in bins.values())
    total_q = sum(q for _, q in bins.values())
    n = total_p + total_q
    if not n:
        raise ValueError("At least one bin must contain an observation")

    seen_p = seen_q = tp = fp = twice_concordant = 0
    precision_increments, squared, calibration, predicted = [], [], [], []
    for score in sorted(bins, reverse=True):
        p, q = bins[score]
        seen_p += p
        seen_q += q
        # Keep twice the pair count as an exact integer until the final division.
        twice_concordant += p * (2 * (total_q - seen_q) + q)
        precision_increments.append(p * seen_p / (seen_p + seen_q))
        squared.append(p * (1 - score) ** 2 + q * score ** 2)
        calibration.append(abs((p + q) * score - p))
        predicted.append((p + q) * score)
        if score >= threshold:
            tp, fp = seen_p, seen_q
    return {
        **binary_metrics(tp, total_p - tp, fp, total_q - fp),
        "roc_auc": _ratio(twice_concordant, 2 * total_p * total_q),
        "ap": _ratio(fsum(precision_increments), total_p),
        "brier": fsum(squared) / n,
        "ece": fsum(calibration) / n,
        "mean_score": fsum(predicted) / n,
        "prevalence": total_p / n,
    }


def holm(p_values: Iterable[float]) -> list[float]:
    """Holm-adjusted two-sided P values in input order."""
    p = [_unit(x) for x in p_values]
    adjusted = [0.0] * len(p)
    running = 0.0
    for rank, index in enumerate(sorted(range(len(p)), key=p.__getitem__)):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(running, 1.0)
    return adjusted


def _two_sided(gains, losses):
    if not gains + losses:
        return 1.0
    return float(binomtest(gains, gains + losses, 0.5, alternative="two-sided").pvalue)


def paired_outcomes(before, after) -> dict:
    """Binary success transitions for aligned units, with exact McNemar P."""
    cells = [0, 0, 0, 0]
    for x, y in zip(before, after, strict=True):
        cells[2 * _flag(x) + _flag(y)] += 1
    neither, gains, losses, both = cells
    n = sum(cells)
    if not n:
        raise ValueError("No paired outcomes")
    return dict(
        neither=neither, gains=gains, losses=losses, both=both,
        change=(gains - losses) / n, p_exact=_two_sided(gains, losses),
    )


def _label_set(items, negative_label):
    if isinstance(items, (str, bytes)) or items is None:
        raise ValueError("Each diagnosis must be an explicit set of labels")
    labels = frozenset(items)
    if not labels or None in labels or "" in labels:
        raise ValueError("A missing decision cannot be treated as a negative prediction")
    if negative_label in labels and len(labels) > 1:
        raise ValueError("The negative label is mutually exclusive with all others")
    return labels


def site_counts(sites, references, predictions, *, negative_label="A") -> tuple:
    """Reduce aligned participants to total and exactly matched label counts per site.

    predictions[i] contains four predicted sets in C0, C1, C2, C3 order.
    The tuple contains one vector and one four-column matrix in first-seen site order.
    """
    grouped = {}
    for site, ref, row in zip(sites, references, predictions, strict=True):
        if not isinstance(site, str) or not site.strip():
            raise ValueError("Use non-empty opaque string keys for sites")
        ref = _label_set(ref, negative_label)
        counts = grouped.setdefault(site, [0] * 5)
        counts[0] += len(ref)
        for j, pred in zip(range(1, 5), row, strict=True):
            if ref == _label_set(pred, negative_label):
                counts[j] += len(ref)
    if not grouped:
        raise ValueError("No participant records")
    return [r[0] for r in grouped.values()], [r[1:] for r in grouped.values()]


def _estimate(values):
    mean = fsum(values) / len(values)
    ci = None
    if len(values) > 1:
        se = float(np.std(values, ddof=1)) / sqrt(len(values))
        radius = float(t.ppf(0.975, len(values) - 1)) * se
        ci = (mean - radius, mean + radius)
    return dict(mean=mean, ci95=ci)


def site_summary(label_totals: Sequence[int], matched: Sequence[Sequence[int]]) -> dict:
    """Compare the four paired conditions using independent sites as sampling units."""
    totals, counts = [], []
    for total, row in zip(label_totals, matched, strict=True):
        total = _count(total)
        cells = tuple(_count(x) for x in row)
        if not total or len(cells) != 4 or any(x > total for x in cells):
            raise ValueError("Supply positive site totals and four valid matched counts per site")
        totals.append(total)
        counts.append(cells)
    if not totals:
        raise ValueError("No sites")
    rates = {}
    for condition, column in zip(CONDITIONS, zip(*counts), strict=True):
        local = [x / n for x, n in zip(column, totals)]
        rates[condition] = dict(**_estimate(local), pooled=sum(column) / sum(totals))

    # Within a site all conditions have the same denominator. Subtracting the
    # integer counts first keeps exact interaction ties out of the sign tests.
    effects = defaultdict(list)
    average_evidence, average_template = [], []
    for (a, b, c, d), n in zip(counts, totals):
        for name, delta in (
            ("C2-C0", c - a), ("C3-C1", d - b), ("C1-C0", b - a),
            ("C3-C2", d - c), ("C3-C0", d - a), ("interaction", (d - b) - (c - a)),
        ):
            effects[name].append(delta / n)
        average_evidence.append(((c - a) + (d - b)) / (2 * n))
        average_template.append(((b - a) + (d - c)) / (2 * n))

    comparisons = {}
    for name, values in effects.items():
        gains = sum(x > 0 for x in values)
        losses = sum(x < 0 for x in values)
        comparisons[name] = dict(
            **_estimate(values), gains=gains, losses=losses,
            ties=len(values) - gains - losses, p_exact=_two_sided(gains, losses),
        )
    adjusted = holm(item["p_exact"] for item in comparisons.values())
    for item, p in zip(comparisons.values(), adjusted):
        item["p_holm"] = p
    return dict(
        n_sites=len(totals), rates=rates, comparisons=comparisons,
        average_evidence=_estimate(average_evidence),
        average_template=_estimate(average_template),
    )


def cluster_bootstrap(numerators, denominators, *, replicates: int, seed: int) -> tuple:
    """Percentile interval for a ratio of sums, sampling whole paired clusters."""
    rows = []
    for x, y in zip(numerators, denominators, strict=True):
        if not isinstance(x, Real) or not isfinite(x) or not _count(y):
            raise ValueError("Each cluster needs a finite numerator and positive integer weight")
        rows.append((float(x), y))
    if len(rows) < 2 or _count(replicates) < 2:
        raise ValueError("Need at least two clusters and two replicates")
    rng = np.random.Generator(np.random.PCG64(_count(seed)))
    data = np.asarray(rows, dtype=float)
    values = np.empty(replicates)
    for j in range(replicates):
        sample = data[rng.integers(len(rows), size=len(rows))]
        x, y = sample.sum(axis=0)
        values[j] = x / y
    return tuple(float(q) for q in np.quantile(values, [0.025, 0.975]))


def retrieval_metrics(has_target, returned, *, other_returned=None) -> dict:
    """Score aligned target flags and ordered lists of zero to two applicability flags.

    other_returned optionally gives one non-empty-return flag per request for a
    comparator. It restricts only the calculation of common-return risk.
    """
    targets = [_flag(x) for x in has_target]
    n = len(targets)
    if not n:
        raise ValueError("No retrieval requests")
    compare = [False] * n if other_returned is None else [_flag(x) for x in other_returned]
    hits = fully = answered = risks = common = common_risk = fragments = usable = 0
    for target, row, other in zip(targets, returned, compare, strict=True):
        flags = [_flag(x) for x in row]
        if len(flags) > 2 or (not target and any(flags)):
            raise ValueError("Check the return budget and applicability labels")
        if not flags:
            continue
        answered += 1
        hits += any(flags)
        fully += all(flags)
        risks += not all(flags)
        fragments += len(flags)
        usable += sum(flags)
        common += other
        common_risk += other and not all(flags)
    eligible = sum(targets)
    return dict(
        requests=n, targets=eligible, answered=answered, fragments=fragments,
        common_returns=common, hits=hits, fully_applicable=fully, risks=risks,
        hit_at_2=_ratio(hits, eligible), effective_hit_rate=hits / n,
        fully_applicable_given_target=_ratio(fully, eligible),
        fully_applicable_all=fully / n, coverage=answered / n,
        fragment_applicability=_ratio(usable, fragments), risk_all=risks / n,
        risk_given_return=_ratio(risks, answered),
        risk_common=_ratio(common_risk, common),
    )
