"""Aggregate reviewer agreement, claim errors and paired clinician readings.

Rates and changes are fractions. Each function uses a separate unit of analysis.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import sqrt

from .metrics import _count, _ratio


def cohen_kappa(table: Sequence[Sequence[int]]) -> float | None:
    """Unweighted Cohen's kappa for two raters with identical category order.

    Each unit contributes once, to the cell for its first and second ratings.
    Return None when expected agreement is one.
    """
    try:
        cells = [tuple(map(_count, row)) for row in table]
    except TypeError as exc:
        raise ValueError("Supply a matrix of paired rating counts") from exc
    if len(cells) < 2 or any(len(row) != len(cells) for row in cells):
        raise ValueError("Supply a square table with at least two categories")
    n = sum(map(sum, cells))
    if not n:
        raise ValueError("No paired ratings")
    agreed = sum(row[i] for i, row in enumerate(cells))
    chance = sum(sum(row) * sum(col) for row, col in zip(cells, zip(*cells)))
    return _ratio(n * agreed - chance, n * n - chance)


def claim_error_rate(*, incorrect: int, reviewed: int) -> float:
    """Fraction of reviewed statements judged incorrect, counting each once."""
    incorrect, reviewed = map(_count, (incorrect, reviewed))
    if not reviewed or incorrect > reviewed:
        raise ValueError("Expected 0 <= incorrect <= reviewed and reviewed > 0")
    return incorrect / reviewed


def paired_reader_change(*, both_correct: int, corrected: int,
                         new_errors: int, both_incorrect: int) -> dict:
    """Compare initial and repeat readings in one group against the same report.

    A correction contributes +1, a new error -1 and an unchanged outcome 0.
    The normal 95% interval uses the sample variance of these differences
    and treats patient pairs as independent.
    """
    both_correct, corrected, new_errors, both_incorrect = map(
        _count, (both_correct, corrected, new_errors, both_incorrect)
    )
    n = both_correct + corrected + new_errors + both_incorrect
    if n < 2:
        raise ValueError("At least two paired readings are required for the interval")
    initial = corrected + both_incorrect
    final = new_errors + both_incorrect
    net = corrected - new_errors
    reduction = net / n
    variance = (n * (corrected + new_errors) - net * net) / (n * (n - 1))
    half_width = 1.96 * sqrt(variance / n)
    return dict(
        n=n, both_correct=both_correct, corrected=corrected,
        new_errors=new_errors, both_incorrect=both_incorrect,
        initial_rate=initial / n, final_rate=final / n,
        correction_rate=_ratio(corrected, initial),
        new_error_rate=_ratio(new_errors, n - initial),
        reduction=reduction, ci95=(reduction - half_width, reduction + half_width),
    )
