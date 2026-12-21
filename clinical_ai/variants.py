"""Local, source-linked training views. Derived views are never evidence."""

from __future__ import annotations

from dataclasses import dataclass, replace
from random import Random
from typing import Iterable

import numpy as np

from .observations import Finding, Relation, State, View, encode, relation_features, token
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


def mask_measurements(original: Variant, keys: Iterable[str]) -> Variant:
    """Remove selected measurements and their spans, retaining qualitative findings."""
    if original.kind != "original" or isinstance(keys, str):
        raise ValueError("Supply an original and a collection of keys")
    hidden = frozenset(keys)
    measured = {f.key for f in original.view.findings if f.measurement is not None}
    if not hidden or not hidden <= measured:
        raise ValueError("Select one or more measured findings")
    items = tuple(replace(f, measurement=None, span=None) if f.key in hidden else f
                  for f in original.view.findings)
    return Variant(original.source, View(items, original.view.relations), "masked")


def _check_original(original: Variant, approved: bool) -> None:
    if approved is not True:
        raise PermissionError("An explicit rule or expert decision is required")
    if original.kind != "original":
        raise ValueError("Derive interventions directly from the original")


def _check_edit(before: View, after: View) -> None:
    """Validate a single finding or relation edit, including manually assembled views."""
    if before.relations != after.relations:
        removed = set(before.relations) - set(after.relations)
        added = set(after.relations) - set(before.relations)
        if (before.findings != after.findings or len(removed) != 1 or len(added) != 1
                or not removed <= set(before.documented_relations())
                or not added <= set(after.documented_relations())):
            raise ValueError("Replace exactly one documented relationship")
    else:
        changes = [(u, v) for u, v in zip(before.findings, after.findings) if u != v]
        if len(before.findings) != len(after.findings) or len(changes) != 1:
            raise ValueError("Replace exactly one finding")
        old, new = changes[0]
        if (old.key, old.subject, old.time) != (new.key, new.subject, new.time):
            raise ValueError("Keep finding key, subject and examination fixed")
        if State.MISSING in (old.state, new.state) or new.span is not None:
            raise ValueError("A synthetic finding must be documented and cannot cite a source span")
        if old.measurement is not None and new.measurement is None:
            raise ValueError("Use masking for a measurement omission")
        if sum((old.anatomy != new.anatomy, old.state != new.state,
                old.measurement != new.measurement)) > 1:
            raise ValueError("Change only one of anatomy, assertion state or measurement")
    if np.array_equal(encode(before), encode(after)):
        raise ValueError("The intervention did not change encoded query features")


def counterfactual(original: Variant, replacement: Finding, *, action: str,
                   approved: bool = False) -> Variant:
    """Apply exactly one caller-approved intervention in a fixed examination."""
    _check_original(original, approved)
    findings = tuple(replace(replacement, span=None) if f.key == replacement.key else f
                     for f in original.view.findings)
    modified = View(findings, original.view.relations)
    _check_edit(original.view, modified)
    return Variant(original.source, modified, "counterfactual", action)


def change_relation(original: Variant, previous: Relation, replacement: Relation, *,
                    action: str, approved: bool = False) -> Variant:
    """Replace a single directed relationship, keeping all findings fixed."""
    _check_original(original, approved)
    edges = tuple(replacement if edge == previous else edge for edge in original.view.relations)
    modified = View(original.view.findings, edges)
    _check_edit(original.view, modified)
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
    _check_edit(before, after)

    def inputs(query, candidate):
        return Inputs(encode(query)[None, :], encode(candidate)[None, :],
                      relation_features(query, candidate, hypothesis)[None, :])

    views = [inputs(q, e) for q in (before, after) for e in (a, b)]
    return Counterfactual(*views, np.array([changed.action]))
