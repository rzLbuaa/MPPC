"""Local normalization and deterministic set features. No patient text is embedded."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from hashlib import blake2b
import math
from numbers import Real
from typing import Callable, Iterable, Mapping

import numpy as np


def token(value: str) -> str:
    """Tokens are opaque, nonempty strings supplied by an approved vocabulary."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty token")
    return value


class State(str, Enum):
    PRESENT = "present"
    SUSPECTED = "suspected"
    ABSENT = "explicitly_absent"
    LIMITED = "limited_visualisation"
    MISSING = "undocumented"


class UnitSource(str, Enum):
    EXPLICIT = "explicit"
    INFERRED = "inferred"
    UNKNOWN = "unresolved"


def _finite(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class Measurement:
    """Source representation stays local. Candidate values use the canonical unit."""
    raw: str = field(repr=False)
    quantity: str
    candidates: tuple[float, ...]
    source: UnitSource

    def __post_init__(self) -> None:
        token(self.quantity)
        if not isinstance(self.source, UnitSource) or not isinstance(self.candidates, tuple):
            raise ValueError("Malformed measurement")
        if any(not _finite(x) for x in self.candidates):
            raise ValueError("Expected a finite numeric measurement")
        if (len(self.candidates) == 1) == (self.source == UnitSource.UNKNOWN):
            raise ValueError("Inconsistent unit provenance")

    @property
    def value(self) -> float | None:
        return self.candidates[0] if len(self.candidates) == 1 else None

    def consensus(self, predicate: Callable[[float], bool | None]) -> bool | None:
        """A condition is determined only if every plausible interpretation agrees."""
        answers = {predicate(v) for v in self.candidates}
        return answers.pop() if len(answers) == 1 else None


def normalise(raw: str, quantity: str, value: float, unit: str | None,
              factors: Mapping[str, float], bounds: tuple[float, float]) -> Measurement:
    """Factors and admissible ranges must be supplied for this quantity and context."""
    lo, hi = bounds
    if not all(map(_finite, (value, lo, hi))) or lo > hi:
        raise ValueError("Invalid measurement or interval")
    if not factors or any(not token(k) or not _finite(f) or f <= 0
                          for k, f in factors.items()):
        raise ValueError("Invalid conversion factors")
    if unit is not None and unit not in factors:
        raise ValueError("Unknown explicit unit")
    units = sorted(factors) if unit is None else [unit]
    valid = tuple(value * factors[u] for u in units if lo <= value * factors[u] <= hi)
    source = UnitSource.UNKNOWN
    if len(valid) == 1:
        source = UnitSource.INFERRED if unit is None else UnitSource.EXPLICIT
    return Measurement(raw, quantity, valid, source)


@dataclass(frozen=True)
class Finding:
    """A keyed clinical assertion. Subject and time are relative roles, never IDs."""
    key: str
    anatomy: str
    state: State
    subject: str = "target"
    time: str = "index"
    measurement: Measurement | None = field(default=None, repr=False)
    span: tuple[int, int] | None = None

    @property
    def identity(self) -> tuple[str, str, str, str]:
        """Polarity is comparable only for the same finding in the same context."""
        return self.subject, self.time, self.anatomy, self.key

    def __post_init__(self) -> None:
        for x in (self.key, self.anatomy, self.subject, self.time):
            token(x)
        if not isinstance(self.state, State):
            raise ValueError("Explicit assertion state required")
        if self.measurement is not None and not isinstance(self.measurement, Measurement):
            raise ValueError("Invalid measurement")
        if self.state is State.MISSING and (self.measurement or self.span is not None):
            raise ValueError("Undocumented findings cannot have values or text spans")
        if self.span is not None:
            if (not isinstance(self.span, tuple) or len(self.span) != 2
                    or not all(type(n) is int for n in self.span)
                    or not 0 <= self.span[0] < self.span[1]):
                raise ValueError("Invalid half-open text span")


@dataclass(frozen=True, order=True)
class Relation:
    left: str
    kind: str
    right: str

    def __post_init__(self) -> None:
        for t in (self.left, self.kind, self.right):
            token(t)


@dataclass(frozen=True)
class View:
    """One subject and examination per view. Edges use stable keys, never row numbers."""
    findings: tuple[Finding, ...]
    relations: tuple[Relation, ...] = ()

    def __post_init__(self) -> None:
        items = tuple(sorted(self.findings, key=lambda x: x.key))
        unique = {item.key for item in items}
        if len(unique) != len(items):
            raise ValueError("Resolve duplicate or conflicting finding keys locally")
        if len({(f.subject, f.time) for f in items}) > 1:
            raise ValueError("Separate subjects or examination times into separate views")
        edges = tuple(sorted(set(self.relations)))
        if any(r.left not in unique or r.right not in unique for r in edges):
            raise ValueError("A relation requires two available endpoints")
        object.__setattr__(self, "findings", items)
        object.__setattr__(self, "relations", edges)

    def subset(self, keys: Iterable[str]) -> View:
        if isinstance(keys, str):
            raise ValueError("Supply a collection of finding keys")
        keep = frozenset(token(k) for k in keys)
        return View(tuple(x for x in self.findings if x.key in keep),
                    tuple(r for r in self.relations if {r.left, r.right} <= keep))

    def documented(self) -> dict[str, Finding]:
        return {x.key: x for x in self.findings if x.state != State.MISSING}

    def documented_relations(self) -> tuple[Relation, ...]:
        """Exclude any relationship whose endpoint is undocumented."""
        keys = self.documented()
        return tuple(r for r in self.relations if r.left in keys and r.right in keys)


def annotate(text: str, vocabulary: Mapping[str, Finding],
             structured: Iterable[Finding] = (), relations: Iterable[Relation] = ()) -> View:
    """Literal longest-match front end for a locally curated phrase vocabulary.

    Uses nonoverlapping spans. A local annotator must resolve semantic conflicts,
    token boundaries, negation scope and other context before use.
    """
    if any(not phrase.strip() for phrase in vocabulary):
        raise ValueError("Empty phrase")
    phrases = sorted(vocabulary, key=lambda s: (-len(s), s))
    entries = list(structured)
    cursor = 0
    while cursor < len(text):
        phrase = next((s for s in phrases if text.startswith(s, cursor)), None)
        if phrase is None:
            cursor += 1
            continue
        end = cursor + len(phrase)
        entries.append(replace(vocabulary[phrase], span=(cursor, end)))
        cursor = end
    return View(tuple(entries), tuple(relations))


def _hash_into(out: np.ndarray, *fields: str, weight: float = 1.) -> None:
    # Stable feature hashing. This is a model input mapping, never de-identification.
    digest = blake2b(digest_size=8)
    for word in fields:
        b = word.encode("utf-8")
        digest.update(len(b).to_bytes(4, "big"))
        digest.update(b)
    k = int.from_bytes(digest.digest(), "big")
    out[(k >> 1) % len(out)] += weight if k & 1 else -weight


def encode(view: View) -> np.ndarray:
    """Five status frequencies + 112 hashed semantic features, order invariant."""
    out = np.zeros(117)
    vocab = list(State)
    semantic = out[len(vocab):]
    for item in view.findings:
        out[vocab.index(item.state)] += 1
        if item.state is State.MISSING:
            continue
        base = item.identity
        _hash_into(semantic, "anatomy", item.anatomy)
        _hash_into(semantic, "fact", *base, item.state.value)
        if item.measurement:
            m = item.measurement
            _hash_into(semantic, "unit", *base, m.quantity, m.source.value)
            if m.value is not None:
                _hash_into(semantic, "measurement", *base, m.quantity,
                           weight=math.tanh(math.asinh(m.value)))
    for r in view.documented_relations():
        _hash_into(semantic, "edge", r.left, r.kind, r.right)
    return out / max(1, len(view.findings))


def relation_features(query: View, evidence: View, hypothesis: str) -> np.ndarray:
    """Ten compatibility features, 25 state interactions and 15 hypothesis features."""
    a, b = query.documented(), evidence.documented()
    common = sorted(a.keys() & b.keys())
    matched = {k for k in common if a[k].identity == b[k].identity}
    left_states = {f.identity: f.state for f in a.values()}
    right_states = {f.identity: f.state for f in b.values()}
    union = sorted(left_states.keys() | right_states.keys())
    den = max(len(common), 1)
    x = np.zeros(50)
    x[0] = len(matched) / max(len(union), 1)
    x[1] = len(matched) / max(len(b), 1)
    x[2] = (len(b) - len(matched)) / max(len(b), 1)
    edges = evidence.documented_relations()
    shared = set(query.documented_relations()).intersection(edges)
    x[3] = sum(r.left in matched and r.right in matched for r in shared) / max(len(edges), 1)
    for key in common:
        u, v = a[key], b[key]
        x[4] += (u.subject == v.subject) / den
        x[5] += (u.time == v.time) / den
        x[6] += (u.anatomy == v.anatomy) / den
        if key not in matched:
            continue
        x[7] += (u.state == v.state) / den
        x[8] += ({u.state, v.state} == {State.PRESENT, State.ABSENT}) / den
        x[9] += (State.LIMITED in (u.state, v.state)) / den
    states = list(State)
    for key in union:
        left = left_states.get(key, State.MISSING)
        right = right_states.get(key, State.MISSING)
        x[10 + 5 * states.index(left) + states.index(right)] += 1 / len(union)
    _hash_into(x[35:], "hypothesis", token(hypothesis))
    return x
