"""Target-retrieval summaries and paired field-disclosure analysis."""

from __future__ import annotations

from collections import Counter
from numbers import Integral

from .metrics import _count, _flag, _ratio, holm


def query_summary(target_ranks, primary_agreement) -> dict:
    """Count top-five hits, agreement and their intersection over all aligned queries."""
    n = top5 = agreed = joint = 0
    for rank, flag in zip(target_ranks, primary_agreement, strict=True):
        if rank is not None and _count(rank) == 0:
            raise ValueError("Ranks start at one. Use None for an absent target")
        hit = rank is not None and rank <= 5
        match = _flag(flag)
        n += 1
        top5 += int(hit)
        agreed += match
        joint += int(hit and match)
    if not n:
        raise ValueError("No queries")
    counts = dict(top5=top5, primary_agreement=agreed, joint=joint)
    return dict(queries=n, counts=counts, rates={k: v / n for k, v in counts.items()})


def request_flow(authorised, in_top20, target_response) -> dict:
    """Follow one target per request through authorised matching and release.

    Each target_response is None (target absent), 'fully_applicable' or 'mixed'.
    The last two require a returned target. Applicability is assessed separately
    from target identity, including any additional fragment in that response.
    """
    total = eligible = candidates = full = mixed = 0
    for allowed, selected, outcome in zip(authorised, in_top20, target_response, strict=True):
        allowed, selected = _flag(allowed), _flag(selected)
        if selected and not allowed:
            raise ValueError("Target entered the authorised top 20 without permission")
        if outcome is not None:
            if not selected:
                raise ValueError("Returned target must be among the authorised top 20")
            if not isinstance(outcome, str) or outcome not in ("fully_applicable", "mixed"):
                raise ValueError("Unknown target-response category")
            full += outcome == "fully_applicable"
            mixed += outcome == "mixed"
        total += 1
        eligible += allowed
        candidates += selected
    if not total:
        raise ValueError("No requests")
    returned = full + mixed
    counts = dict(top20=candidates, returned=returned, outside_top20=eligible - candidates,
                  excluded_later=candidates - returned, fully_applicable=full, mixed=mixed)
    return dict(
        requests=total, authorised=eligible, unauthorised=total - eligible,
        counts=counts, rates_among_authorised={k: _ratio(v, eligible) for k, v in counts.items()},
        outside_top20_among_misses=_ratio(eligible - candidates, eligible - returned),
        fully_applicable_among_returns=_ratio(full, returned),
    )


def case_sign_flip(contributions) -> dict:
    """Exact two-sided sign flip of integer effects, one per whole source case."""
    distribution = Counter({0: 1})
    cases = nonzero = observed = 0
    for delta in contributions:
        if isinstance(delta, bool) or not isinstance(delta, Integral) or not -7 <= delta <= 7:
            raise ValueError("Expected integer case differences from -7 to 7")
        cases += 1
        if not delta:
            continue
        delta = int(delta)
        nonzero += 1
        observed += delta
        # Each previously attainable signed sum branches into two signed sums.
        next_counts = Counter()
        for total, count in distribution.items():
            next_counts[total + delta] += count
            next_counts[total - delta] += count
        distribution = next_counts
    if not cases:
        raise ValueError("No source cases")
    tail = sum(n for total, n in distribution.items() if abs(total) >= abs(observed))
    assignments = 1 << nonzero
    return dict(cases=cases, nonzero=nonzero, net=observed, tail=tail,
                assignments=assignments, p_exact=tail / assignments)


def disclosure_family(case_deltas, contrasts) -> dict:
    """Seven ordered columns of aligned case differences and three explicit pairs.

    Use a mapping from condition names to vectors. Each row is one source case
    and each element is the after-minus-before change in eligible successes.
    """
    columns = {name: tuple(values) for name, values in case_deltas.items()}
    pairs = list(contrasts)
    if len(columns) != 7 or len(pairs) != 3:
        raise ValueError("Supply seven conditions and three preselected contrasts")
    if any(not isinstance(name, str) or not name.strip() for name in columns):
        raise ValueError("Invalid condition name")
    if len({len(v) for v in columns.values()}) != 1:
        raise ValueError("Case rows must align across conditions")
    if any(isinstance(x, bool) or not isinstance(x, Integral) or not -1 <= x <= 1
           for values in columns.values() for x in values):
        raise ValueError("Expected one integer difference in {-1, 0, 1} per case and condition")
    tests = {("condition", name): case_sign_flip(v) for name, v in columns.items()}
    seen = set()
    for left, right in pairs:
        key = frozenset((left, right))
        if len(key) != 2 or not key <= columns.keys() or key in seen:
            raise ValueError("Contrasts must be distinct pairs of known conditions")
        seen.add(key)
        tests["contrast", left, right] = case_sign_flip(
            int(a) - int(b) for a, b in zip(columns[left], columns[right], strict=True))
    tests["pooled",] = case_sign_flip(
        sum(map(int, row)) for row in zip(*columns.values(), strict=True))
    adjusted = holm(test["p_exact"] for test in tests.values())
    for test, p in zip(tests.values(), adjusted, strict=True):
        test["p_holm"] = p
    return tests
