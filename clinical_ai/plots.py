"""Optional, in-memory figures from aggregate inputs supplied by the caller."""
from __future__ import annotations

from statistics import NormalDist
from typing import TYPE_CHECKING, Sequence

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from matplotlib.figure import Figure

_BLUE = "#205D89"
_GREEN = "#007564"
_ORANGE = "#B44D08"
_GREY = "#637584"


def _figure(width: float, height: float) -> Figure:
    from matplotlib.figure import Figure

    return Figure(figsize=(width, height), layout="constrained")


def _axes(ax, title: str, xlabel: str, ylabel: str = "") -> None:
    ax.set_title(title, fontsize=11, loc="left", weight="bold")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DDE4E9", linewidth=0.6)
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(labelsize=9)


def _aligned(*vectors: ArrayLike) -> tuple[np.ndarray, ...]:
    arrays = tuple(np.asarray(v, dtype=float) for v in vectors)
    size = arrays[0].size
    if size == 0 or any(v.shape != (size,) or not np.isfinite(v).all() for v in arrays):
        raise ValueError("Pass nonempty finite vectors of equal length.")
    return arrays


def _counts(*vectors: np.ndarray) -> None:
    for v in vectors:
        if np.any(v < 0) or np.any(v != np.floor(v)) or v.sum() > 2**53 - 1:
            raise ValueError("Counts must be nonnegative, exactly representable integers.")


def _labels(names: Sequence[str], n: int) -> list[str]:
    if isinstance(names, str) or len(names) != n:
        raise ValueError("One label is required for every row.")
    labels = [str(x).strip() for x in names]
    if not all(labels) or len(set(labels)) != n:
        raise ValueError("Use distinct, nonempty labels.")
    return labels


def site_comparison(rates: ArrayLike) -> Figure:
    """Plot C0–C3 match rates per site and equal-site mean paired contrasts.

    Input rows are sites in caller-defined order. Columns are C0, C1, C2, C3
    in fractional units. Within-site weighting must already be applied.
    """
    r = np.asarray(rates, dtype=float)
    if r.ndim != 2 or r.shape[1] != 4 or not len(r):
        raise ValueError("Expected one or more rows of four condition rates.")
    if not np.isfinite(r).all() or np.any((r < 0) | (r > 1)):
        raise ValueError("Rates must lie in [0, 1].")
    fig = _figure(10, 3.6)
    heat, gain = fig.subplots(1, 2, width_ratios=[1.25, 1])
    image = heat.imshow(100 * r.T, aspect="auto", vmin=0, vmax=100, cmap="viridis",
                        interpolation="nearest")
    ticks = np.unique(np.linspace(0, len(r) - 1, min(7, len(r)), dtype=int))
    heat.set_xticks(ticks, ticks + 1)
    heat.set_yticks(range(4), ("C0", "C1", "C2", "C3"))
    _axes(heat, "Exact set match", "Site position")
    heat.grid(False)
    fig.colorbar(image, ax=heat, label="Rate (%)", shrink=0.83)
    a, b, c, d = r.T
    diffs = np.array([c - a, d - b, b - a, d - c, d - a, (d - b) - (c - a)]) * 100
    labels = ["C2 − C0", "C3 − C1", "C1 − C0", "C3 − C2", "C3 − C0", "Interaction"]
    y = np.arange(len(diffs))
    gain.axvline(0, ls="--", c=_GREY, lw=1)
    gain.scatter(diffs.ravel(), np.repeat(y, len(r)), s=14, c=_BLUE, alpha=0.45,
                 label="Site")
    gain.scatter(diffs.mean(axis=1), y, c=_ORANGE, marker="D", s=30, label="Mean")
    gain.set_yticks(y, labels)
    gain.invert_yaxis()
    gain.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.12))
    _axes(gain, "Within-site changes", "Difference (percentage points)")
    return fig


def score_curves(scores: ArrayLike, positives: ArrayLike, negatives: ArrayLike,
                 *, threshold: float = 0.5) -> Figure:
    """Plot grouped ROC, stepwise PR, bin sizes and observed positive fractions.

    Equal probabilities form a single threshold and empty bins are discarded.
    Only observed, nonempty bins are included in the calibration plot.
    """
    s, p, n = _aligned(scores, positives, negatives)
    _counts(p, n)
    if np.any((s < 0) | (s > 1)) or not 0 <= threshold <= 1:
        raise ValueError("Scores and threshold must lie in [0, 1].")
    if not p.sum() or not n.sum():
        raise ValueError("Both classes must be represented.")
    distinct, groups = np.unique(s, return_inverse=True)
    p = np.bincount(groups, weights=p)
    n = np.bincount(groups, weights=n)
    keep = (p + n) > 0
    s, p, n = (v[keep][::-1] for v in (distinct, p, n))
    total = p + n
    recall = np.r_[0, p.cumsum() / p.sum()]
    fpr = np.r_[0, n.cumsum() / n.sum()]
    precision = np.r_[1, p.cumsum() / total.cumsum()]
    auc = np.dot(np.diff(fpr), (recall[1:] + recall[:-1]) / 2)
    ap = np.dot(np.diff(recall), precision[1:])
    k = int(np.sum(s >= threshold))
    colors = np.where(s >= threshold, _ORANGE, _BLUE)

    fig = _figure(9, 7)
    (roc, pr), (counts, calibration) = fig.subplots(2, 2)
    for ax in (roc, pr, calibration):
        ax.set(xlim=(-0.025, 1.025), ylim=(-0.025, 1.025))
    for ax in (roc, calibration):
        ax.plot([0, 1], [0, 1], "--", color=_GREY, lw=1)
    roc.plot(fpr, recall, color=_BLUE, marker=".", ms=6)
    roc.scatter(fpr[k], recall[k], c=_ORANGE, marker="D", zorder=3,
                label=f"Score ≥ {threshold:g}")
    roc.legend(frameon=False, loc="lower right")
    _axes(roc, f"ROC (AUC {auc:.3f})", "False-positive rate", "True-positive rate")
    pr.axhline(p.sum() / total.sum(), ls="--", color=_GREY, lw=1)
    pr.step(recall, precision, where="pre", color=_BLUE)
    if k:  # Precision is undefined if there are no positive predictions.
        pr.scatter(recall[k], precision[k], c=_ORANGE, marker="D", zorder=3)
    _axes(pr, f"Precision–recall (AP {ap:.3f})", "Recall", "Precision")
    rank = np.arange(1, len(s) + 1)
    counts.bar(rank, total, color=colors)
    counts.set_yscale("log")
    counts.set_ylim(0.7, max(total) * 1.7)
    counts.set_xticks(rank[::max(1, int(np.ceil(len(s) / 10)))])
    _axes(counts, "Score distribution", "Bin rank (highest score first)", "Count (log scale)")
    counts.grid(False)
    calibration.scatter(s, p / total, c=colors, zorder=3)
    _axes(calibration, "Calibration", "Predicted probability", "Observed proportion")
    return fig


def retrieval_comparison(methods: Sequence[str], hits: ArrayLike, applicable: ArrayLike,
                         targets: ArrayLike, *, reference: int = 0) -> Figure:
    """Compare hits and fully applicable returns among requests with targets.

    Each quantity counts requests. The right panel subtracts the reference
    method's hit rate. This contrast is descriptive and uses no pairing data.
    """
    h, a, t = _aligned(hits, applicable, targets)
    _counts(h, a, t)
    labels = _labels(methods, h.size)
    if np.any(t == 0) or np.any(a > h) or np.any(h > t):
        raise ValueError("Required: 0 ≤ fully applicable ≤ hits ≤ targets, targets > 0.")
    if not isinstance(reference, (int, np.integer)) or not 0 <= reference < len(t):
        raise ValueError("Reference must index a method.")
    fig = _figure(10, max(3, 1.9 + 0.4 * len(h)))
    rates, change = fig.subplots(1, 2, sharey=True)
    y = np.arange(len(t))
    pct = 100 * h / t
    rates.hlines(y, 100 * a / t, pct, lw=2, color="#ADC4D2")
    rates.scatter(pct, y, c=_BLUE, s=50, label="Hit")
    rates.scatter(100 * a / t, y, c=_ORANGE, s=20, marker="D", label="Fully applicable")
    rates.set_yticks(y, labels)
    rates.set_xlim(-2, 102)
    rates.invert_yaxis()
    rates.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.12))
    _axes(rates, "Retrieval performance", "Target-bearing requests (%)")
    change.axvline(0, lw=1, c=_GREY)
    delta = pct - pct[reference]
    change.barh(y, delta, color=np.where(delta < 0, _ORANGE, _GREEN), height=0.55)
    _axes(change, f"Hit rate relative to {labels[reference]}", "Difference (percentage points)")
    return fig


def proportion_intervals(labels: Sequence[str], events: ArrayLike, totals: ArrayLike,
                         *, confidence: float = 0.95) -> Figure:
    """Plot two-sided Wilson score intervals under independent binomial sampling."""
    x, n = _aligned(events, totals)
    _counts(x, n)
    names = _labels(labels, len(n))
    if np.any(n == 0) or np.any(x > n):
        raise ValueError("Each event count must lie between zero and its positive total.")
    if not 0 < confidence < 1:
        raise ValueError("Confidence must lie strictly between zero and one.")
    z = -NormalDist().inv_cdf((1 - confidence) / 2)
    p = x / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    fig = _figure(7, max(2.5, 1.4 + 0.4 * len(n)))
    ax = fig.subplots()
    y = np.arange(len(n))
    ax.hlines(y, np.maximum(0, centre - half), np.minimum(1, centre + half), color=_BLUE)
    ax.scatter(p, y, color=_GREEN, zorder=3)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.02)
    _axes(ax, f"{confidence * 100:g}% Wilson confidence intervals", "Proportion")
    return fig
