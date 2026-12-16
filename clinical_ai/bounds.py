"""Sharp integer bounds from per-site label totals, following Supplementary Note 4."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from numbers import Integral
from typing import Iterable

Interval = tuple[int, int]
Pair = tuple[int, int]


def _integer(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("counts and label limits must be integers")
    return int(value)  # Use Python arithmetic even with fixed-width input scalars.


@dataclass(frozen=True)
class SiteCounts:
    """Counts for one site, one condition and a single reference vocabulary."""

    positive: int
    negative: int
    labels: int
    matched_labels: int

    def __post_init__(self) -> None:
        for name in ("positive", "negative", "labels", "matched_labels"):
            value = _integer(getattr(self, name))
            if value < 0:
                raise ValueError("counts cannot be negative")
            object.__setattr__(self, name, value)
        participants = self.positive + self.negative
        if not participants or self.labels < participants:
            raise ValueError("each nonempty site needs at least one label per participant")
        if self.matched_labels > self.labels:
            raise ValueError("matched labels exceed all labels")


@dataclass(frozen=True)
class MatchBounds:
    """Inclusive count intervals, a rate interval and its two feasible (u, v) pairs."""

    positive: Interval
    negative: Interval
    total: Interval
    equal_group_rate: tuple[float, float] | None
    equal_group_witnesses: tuple[Pair, Pair] | None


def _candidates(site: SiteCounts, k: int) -> list[Pair]:
    """Find endpoint pairs sufficient for every linear objective in (u, v)."""
    p, a, x = site.positive, site.negative, site.matched_labels
    extra = site.labels - p - a
    slack = (k - 1) * p - extra
    if slack < 0:
        raise ValueError("reference labels exceed positive-group capacity")

    # Substitute s = x - u - v. Each (slope, intercept) bounds v at fixed u.
    lower = ((0, 0), (-k, x), (-1, x - extra))
    upper = ((0, a), (-1, x), (-k, x + slack))

    # Between successive crossings both active bounds are linear and their
    # order is fixed. Check the adjacent integers using exact floor division.
    points = {0, p}
    for (m, b), (n, c) in combinations(lower + upper, 2):
        if m != n:
            left = (c - b) // (m - n)
            points.update((left, left + 1))

    pairs = []
    for u in sorted(points):
        if 0 <= u <= p:
            lo = max(m * u + b for m, b in lower)
            hi = min(m * u + b for m, b in upper)
            if lo <= hi:
                pairs.append((u, lo))
                if lo < hi:
                    pairs.append((u, hi))
    if not pairs:
        raise ValueError("no integer allocation satisfies the site counts")
    return pairs


def exact_match_bounds(sites: Iterable[SiteCounts], *, max_labels: int) -> MatchBounds:
    """Bound participant matches under independent constraints for each site.

    Negative participants have a single reference label. Each positive
    participant has between one and max_labels distinct reference labels.
    The equal-group rate is undefined if either group is absent globally.
    """
    k = _integer(max_labels)
    if k < 1:
        raise ValueError("max_labels must be positive")
    rows = tuple(sites)
    if not rows:
        raise ValueError("at least one site is required")
    p = sum(site.positive for site in rows)
    a = sum(site.negative for site in rows)

    def objective(pair: Pair) -> int:
        # Keep the common denominator 2*p*a out of the optimisation.
        u, v = pair
        return u * a + v * p

    def add(x: Pair, y: Pair) -> Pair:
        return x[0] + y[0], x[1] + y[1]

    pos = neg = total = low_pair = high_pair = (0, 0)
    for site in rows:
        pairs = _candidates(site, k)
        positive, negative = zip(*pairs)
        totals = [u + v for u, v in pairs]
        pos = add(pos, (min(positive), max(positive)))
        neg = add(neg, (min(negative), max(negative)))
        total = add(total, (min(totals), max(totals)))
        low_pair = add(low_pair, min(pairs, key=objective))
        high_pair = add(high_pair, max(pairs, key=objective))

    if not p or not a:
        return MatchBounds(pos, neg, total, None, None)
    denominator = 2 * p * a
    rates = objective(low_pair) / denominator, objective(high_pair) / denominator
    return MatchBounds(pos, neg, total, rates, (low_pair, high_pair))


def conservative_difference(after: Interval, before: Interval) -> Interval:
    """Bound net change on the same cohort without joining individual records."""
    lo, hi = map(_integer, after)
    old_lo, old_hi = map(_integer, before)
    if not (0 <= lo <= hi and 0 <= old_lo <= old_hi):
        raise ValueError("each interval must contain ordered non-negative counts")
    return lo - old_hi, hi - old_lo
