"""Local, source-linked training views. Derived views are never evidence."""

from __future__ import annotations

from dataclasses import dataclass, replace
from random import Random
from typing import Iterable

import numpy as np

from .observations import Finding, State, View, encode, relation_features, token
from .ranker import Counterfactual, Inputs


@dataclass(frozen=True)
class Variant:
    """The opaque source key groups every examination and variant of a case."""

    source: str
    view: View
    kind: str = "original"
    action: str | None = None

    def __post_init__(self):
        token(self.source)
        if not isinstance(self.view, View):
            raise TypeError("Expected an observation view")
        if self.kind == "counterfactual":
            if self.action not in ("reverse", "retain", "reduce"):
                raise ValueError("Specify a counterfactual action")
        elif self.kind not in ("original", "masked", "paraphrase") or self.action is not None:
            raise ValueError("Invalid training variant")


def split_by_source(variants: Iterable[Variant], *, development: int, test: int,
                    seed: int = 0) -> dict[str, tuple[Variant, ...]]:
    """Select exact held-out source counts independently of row order and multiplicity."""
    if any(type(n) is not int or n < 0 for n in (development, test)):
        raise ValueError("Expected nonnegative integer split sizes")
    rows = tuple(variants)
    sources = sorted({row.source for row in rows})
    if development + test >= len(sources):
        raise ValueError("Reserve at least one training source")
    Random(seed).shuffle(sources)
    dev = set(sources[:development])
    held = set(sources[development:development + test])
    partitions = {"train": [], "development": [], "test": []}
    for row in rows:
        name = "development" if row.source in dev else "test" if row.source in held else "train"
        partitions[name].append(row)
    return {name: tuple(items) for name, items in partitions.items()}


def mask(original: Variant, keys: Iterable[str]) -> Variant:
    """Mark selected findings as undocumented and remove their incident edges."""
    if original.kind != "original" or isinstance(keys, str):
        raise ValueError("Supply an original and a collection of keys")
    hidden = frozenset(keys)
    if not hidden or not hidden <= original.view.documented().keys():
        raise ValueError("Mask one or more documented findings")
    findings = tuple(
        replace(f, state=State.MISSING, measurement=None, span=None) if f.key in hidden else f
        for f in original.view.findings
    )
    relations = tuple(
        r for r in original.view.relations if not {r.left, r.right} & hidden
    )
    return Variant(original.source, View(findings, relations), "masked")


def counterfactual(original: Variant, replacement: Finding, *, action: str,
                   approved: bool = False) -> Variant:
    """Apply exactly one caller-approved intervention in a fixed examination."""
    if approved is not True:
        raise PermissionError("An explicit rule or expert decision is required")
    if original.kind != "original":
        raise ValueError("Derive interventions directly from the original")
    previous = original.view.documented().get(replacement.key)
    if previous is None or replacement.state is State.MISSING:
        raise ValueError("Choose a documented finding or use mask for an omission")
    if (previous.subject, previous.time) != (replacement.subject, replacement.time):
        raise ValueError("Keep subject and examination fixed")
    # A synthetic assertion cannot cite a source span.
    new = replace(replacement, span=None)
    findings = tuple(new if f.key == new.key else f for f in original.view.findings)
    modified = View(findings, original.view.relations)
    if replace(previous, span=None) == new:
        raise ValueError("No semantic intervention")
    if action == "reverse" and np.array_equal(encode(modified), encode(original.view)):
        raise ValueError("The intervention did not change encoded query features")
    return Variant(original.source, modified, "counterfactual", action)


def make_pair(original: Variant, changed: Variant, a: View, b: View, hypothesis: str, *,
              authorised: bool = False, reachable: bool = False) -> Counterfactual:
    """Build one pair after checking both candidates for both queries upstream.

    Flags record the caller's decisions. Supply only authorised, projected
    candidates. This function cannot verify a user's identity or permissions.
    """
    if authorised is not True:
        raise PermissionError("Both candidates must be authorised for both queries")
    if reachable is not True:
        raise ValueError("An unreachable candidate cannot supervise a ranking")
    if (original.kind != "original" or changed.kind != "counterfactual"
            or original.source != changed.source):
        raise ValueError("Both queries must originate from the same case")
    before, after = original.view, changed.view
    if (tuple(f.key for f in before.findings) != tuple(f.key for f in after.findings)
            or before.relations != after.relations
            or any((u.subject, u.time) != (v.subject, v.time)
                   for u, v in zip(before.findings, after.findings))
            or sum(u != v for u, v in zip(before.findings, after.findings)) != 1):
        raise ValueError("Expected exactly one intervention on the same examination")

    def inputs(query, candidate):
        return Inputs(encode(query)[None, :], encode(candidate)[None, :],
                      relation_features(query, candidate, hypothesis)[None, :])

    views = [inputs(q, e) for q in (before, after) for e in (a, b)]
    for left, right in (views[:2], views[2:]):
        if (np.array_equal(left.z, right.z)
                and np.array_equal(left.relations, right.relations)):
            raise ValueError("Candidate inputs are indistinguishable")
    return Counterfactual(*views, np.array([changed.action]))
