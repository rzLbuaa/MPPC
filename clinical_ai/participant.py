"""Participant-level validation from aligned, final label sets, in memory only."""

from __future__ import annotations

from collections.abc import Iterable
from math import sqrt
from numbers import Integral

import numpy as np

from .metrics import _two_sided, holm, paired_outcomes

LabelSet = set[str] | frozenset[str]
_RATES = ("accuracy", "exact", "exact_positive", "sensitivity", "specificity",
          "ppv", "npv", "balanced_accuracy")
_SIGN_TESTS = ("accuracy", "exact", "exact_positive", "specificity", "balanced_accuracy")
_RETRIEVAL = ("accuracy", "sensitivity", "specificity", "exact", "exact_positive")


def _token(value: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError("Use a nonempty code without surrounding whitespace")
    return value


def _labels(row: LabelSet) -> LabelSet:
    if not isinstance(row, (set, frozenset)):
        raise ValueError("Expected an explicit label set for a completed decision")
    for code in row:
        _token(code)
    if "A" in row:
        if len(row) > 1:
            raise ValueError("Category A cannot accompany an abnormality")
        return frozenset()
    return row


def _add(counts, ref, pred):
    # One binary cell per participant. The fifth count is a subset of TP.
    if ref:
        counts[0 if pred else 1] += 1
        counts[4] += int(ref == pred)
    else:
        counts[2 if pred else 3] += 1


def _rates(counts):
    """Last axis holds TP, FN, FP, TN and positive exact matches."""
    tp, fn, fp, tn, matched = np.moveaxis(counts, -1, 0)
    pos, neg = tp + fn, fp + tn
    n = pos + neg

    def ratio(a, b):
        return np.divide(a, b, out=np.full(np.shape(b), np.nan), where=b != 0)

    sensitivity, specificity = ratio(tp, pos), ratio(tn, neg)
    return np.stack(((tp + tn) / n, (matched + tn) / n, ratio(matched, pos),
                     sensitivity, specificity, ratio(tp, tp + fp), ratio(tn, tn + fn),
                     (sensitivity + specificity) / 2), axis=-1)


def _as_dict(rates):
    return {key: float(rate) if np.isfinite(rate) else None
            for key, rate in zip(_RATES, rates, strict=True)}


def _summary(counts):
    tp, fn, fp, tn, matched = map(int, counts)
    n = tp + fn + fp + tn
    if not n:
        raise ValueError("No participant records")
    return dict(n=n, n_positive=tp + fn, n_negative=fp + tn,
                tp=tp, fn=fn, fp=fp, tn=tn, n_exact=matched + tn,
                n_exact_positive=matched, **_as_dict(_rates(counts)))


def participant_metrics(references: Iterable[LabelSet], predictions: Iterable[LabelSet]) -> dict:
    """Count each participant once. A negative decision is set() or {'A'}."""
    counts = np.zeros(5, dtype=np.int64)
    for ref, pred in zip(references, predictions, strict=True):
        _add(counts, _labels(ref), _labels(pred))
    return _summary(counts)


def _paired_rate(cells, test):
    neither, gains, losses, both = cells
    n = sum(cells)
    net = gains - losses
    delta = net / n if n else None
    se = limits = None
    if n > 1:
        # Sample variance of the paired changes (-1, 0, +1), divided by n.
        se = sqrt((n * (gains + losses) - net**2) / (n**2 * (n - 1)))
        limits = [delta - 1.96 * se, delta + 1.96 * se]
    return dict(n=n, neither=neither, gains=gains, losses=losses, both=both,
                before=(both + losses) / n if n else None,
                after=(both + gains) / n if n else None,
                change=delta, se=se, ci95=limits, in_family=test,
                p_exact=_two_sided(gains, losses) if n and test else None, p_holm=None)


def retrieval_comparison(references: Iterable[LabelSet], before: Iterable[LabelSet],
                         after: Iterable[LabelSet], *, holm_outcomes: Iterable[str]) -> dict:
    """Pair one comparator (before) with cross-hospital retrieval (after).

    Supply validation-only rows and the four prespecified McNemar outcomes.
    All five displayed measures have participant-paired, unclustered intervals.
    """
    family = tuple(holm_outcomes)
    if (len(family) != 4 or not all(isinstance(k, str) and k in _RETRIEVAL for k in family)
            or len(set(family)) != 4):
        raise ValueError("Specify four distinct outcomes from " + ", ".join(_RETRIEVAL))
    counts = {key: [0, 0, 0, 0] for key in _RETRIEVAL}
    for rows in zip(references, before, after, strict=True):
        ref, a, b = map(_labels, rows)
        binary = 2 * (bool(ref) == bool(a)) + (bool(ref) == bool(b))
        exact = 2 * (ref == a) + (ref == b)
        counts["accuracy"][binary] += 1
        counts["exact"][exact] += 1
        counts["sensitivity" if ref else "specificity"][binary] += 1
        if ref:
            counts["exact_positive"][exact] += 1
    if not sum(counts["accuracy"]):
        raise ValueError("No participant records")
    results = {k: _paired_rate(v, k in family) for k, v in counts.items()}
    # An empty subgroup keeps its place in the prespecified family.
    adjusted = holm(results[k]["p_exact"] if results[k]["n"] else 1.0 for k in family)
    for key, p in zip(family, adjusted, strict=True):
        if results[key]["n"]:
            results[key]["p_holm"] = p
    return results


def common_detection(references: Iterable[LabelSet], before: Iterable[LabelSet],
                     after: Iterable[LabelSet]) -> dict:
    """Compare exact matches among reference positives detected by both methods."""
    left, right = [], []
    recovered = lost = 0
    for rows in zip(references, before, after, strict=True):
        ref, a, b = map(_labels, rows)
        if ref and a and b:
            left.append(a == ref)
            right.append(b == ref)
        elif ref and b and not a:
            recovered += int(b == ref)
        elif ref and a and not b:
            lost += int(a == ref)
    n = len(left)
    paired = paired_outcomes(left, right) if n else dict(
        neither=0, gains=0, losses=0, both=0, change=None, p_exact=None)
    return dict(n=n, n_exact_before=sum(left), n_exact_after=sum(right),
                exact_before=sum(left) / n if n else None,
                exact_after=sum(right) / n if n else None,
                exact_among_new_detections=recovered,
                exact_among_lost_detections=lost, **paired)


def _paired(counts):
    a, b = counts
    return dict(before=_summary(a), after=_summary(b),
                change=_as_dict(_rates(b) - _rates(a)))


def _sign_tests(table):
    # Compare integer numerators with common denominators to avoid false non-ties.
    tp, fn, fp, tn, _ = table[:, 0].T
    pos, neg = tp + fn, fp + tn
    dtp, _, _, dtn, dm = (table[:, 1] - table[:, 0]).T
    both = (pos > 0) & (neg > 0)
    differences = (dtp + dtn, dm + dtn, dm[pos > 0], dtn[neg > 0],
                   (dtp * neg + dtn * pos)[both])
    results = {}
    for key, delta in zip(_SIGN_TESTS, differences, strict=True):
        gains, losses = int(sum(delta > 0)), int(sum(delta < 0))
        results[key] = dict(gains=gains, losses=losses, ties=len(delta) - gains - losses,
                            undefined=len(table) - len(delta),
                            p_exact=_two_sided(gains, losses) if len(delta) else None)
    # Preserve the planned five-test family when a synthetic cohort lacks a class.
    adjusted = holm(1.0 if r["p_exact"] is None else r["p_exact"] for r in results.values())
    for result, p in zip(results.values(), adjusted, strict=True):
        result["p_holm"] = p if result["p_exact"] is not None else None
    return results


def _bootstrap(table, development, replicates, seed):
    rng = np.random.default_rng(seed)
    strata = [table[development], table[~development]]
    draws = np.empty((replicates, 3, len(_RATES)))
    # A multinomial draw gives each hospital's multiplicity in a resampled stratum.
    for start in range(0, replicates, 4096):
        batch = draws[start:start + 4096]
        totals = np.zeros((len(batch), 10), dtype=np.int64)
        for group in strata:
            k = len(group)
            if k:
                weights = rng.multinomial(k, np.full(k, 1 / k), size=len(batch))
                totals += weights @ group.reshape(k, 10)
        batch[:, :2] = _rates(totals.reshape(-1, 2, 5))
        batch[:, 2] = batch[:, 1] - batch[:, 0]

    result = {}
    for i, name in enumerate(("before", "after", "change")):
        result[name] = {}
        for j, key in enumerate(_RATES):
            sample = draws[:, i, j]
            valid = int(np.isfinite(sample).sum())
            limits = None
            if valid == replicates:
                limits = np.percentile(sample, (2.5, 97.5), method="linear").tolist()
            result[name][key] = dict(n_defined=valid, ci95=limits)
    return result


def multicentre_comparison(sites: Iterable[str], references: Iterable[LabelSet],
                           before: Iterable[LabelSet], after: Iterable[LabelSet], *,
                           development_sites: Iterable[str], replicates: int = 100_000,
                           seed: int | None = 0) -> dict:
    """Pool participants and resample hospitals within development strata.

    Methods are paired within each hospital. Changes are after minus before.
    Supply an empty development_sites set for a validation-only cohort.
    """
    if isinstance(replicates, bool) or not isinstance(replicates, Integral) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0):
        raise ValueError("seed must be a nonnegative integer or None")
    if isinstance(sites, (str, bytes)) or isinstance(development_sites, (str, bytes)):
        raise ValueError("Provide a collection of site codes")
    dev = set(map(_token, development_sites))
    grouped = {}
    for site, ref, a, b in zip(sites, references, before, after, strict=True):
        site = _token(site)
        if site not in grouped:
            grouped[site] = np.zeros((2, 5), dtype=np.int64)
        reference = _labels(ref)
        _add(grouped[site][0], reference, _labels(a))
        _add(grouped[site][1], reference, _labels(b))
    if not grouped or not dev.issubset(grouped):
        raise ValueError("Provide observed sites and only observed development sites")
    keys = sorted(grouped)
    table = np.stack([grouped[k] for k in keys])
    mask = np.array([k in dev for k in keys])
    total = table.sum(axis=0)
    seed = int(seed) if seed is not None else None
    replicates = int(replicates)
    return dict(n_sites=len(keys), n_development=len(dev), seed=seed, replicates=replicates,
                **_paired(total), sign_tests=_sign_tests(table),
                bootstrap=_bootstrap(table, mask, replicates, seed),
                leave_one_out={key: _paired(total - grouped[key])
                               for key in keys if len(keys) > 1})
