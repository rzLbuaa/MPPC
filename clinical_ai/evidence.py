"""In-process evidence graph and a projection-first retrieval reference.

This module illustrates policy semantics with trusted Python objects. It does not
implement authentication, distributed transport or secure computation.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from threading import RLock
from typing import Callable, Iterable, Protocol

import numpy as np

from .federation import Version
from .observations import State, View, encode, relation_features, token


@dataclass(frozen=True)
class Access:
    institution: str = field(repr=False)
    recipient: str = field(repr=False)
    purpose: str = field(repr=False)

    def __post_init__(self) -> None:
        for value in (self.institution, self.recipient, self.purpose):
            token(value)


@dataclass(frozen=True)
class Evidence:
    """One original, locally retained fragment with a globally unique opaque handle."""
    handle: str = field(repr=False)
    revision: str
    exam: str = field(repr=False)
    subject: str = field(repr=False)
    hypothesis: str = field(repr=False)
    observations: View = field(repr=False)
    original: bool = True

    def __post_init__(self) -> None:
        for value in (self.handle, self.revision, self.exam, self.subject, self.hypothesis):
            token(value)
        if self.original is not True:
            raise ValueError("Derived training views cannot enter the evidence graph")
        if not isinstance(self.observations, View) or not self.observations.documented():
            raise ValueError("Supply a view containing a documented finding")


@dataclass(frozen=True)
class Grant:
    """One exact context, version and fragment. Omitted permissions are denied.

    A grant authorises release of the handle, revision and selected semantic
    fields, if matching is enabled. Measurements, edges and spans require opt-in.
    """
    access: Access
    version: Version
    handle: str = field(repr=False)
    revision: str
    expires: datetime
    match: bool = False
    fields: frozenset[str] = frozenset()
    measurements: bool = False
    relations: bool = False
    locations: bool = False

    def __post_init__(self) -> None:
        token(self.handle)
        token(self.revision)
        if not isinstance(self.access, Access) or not isinstance(self.version, Version):
            raise TypeError("Missing policy context or version")
        if not isinstance(self.expires, datetime) or self.expires.utcoffset() is None:
            raise ValueError("Grant expiry must include a time zone")
        if any(type(flag) is not bool for flag in
               (self.match, self.measurements, self.relations, self.locations)):
            raise TypeError("Permission switches must be explicit booleans")
        if isinstance(self.fields, str):
            raise TypeError("Use a set of allowed finding keys")
        object.__setattr__(self, "fields", frozenset(token(k) for k in self.fields))


def _project(view: View, grant: Grant) -> View:
    """Apply the same field scope on initial delivery and on revalidation."""
    local = view.subset(grant.fields)
    public = []
    for item in local.findings:
        value = item.measurement if grant.measurements else None
        # Raw strings stay at the source even if numerical disclosure is allowed.
        public.append(replace(item,
                              measurement=replace(value, raw="") if value else None,
                              span=item.span if grant.locations else None))
    return View(tuple(public), local.documented_relations() if grant.relations else ())


class Policy:
    """Revocation changes the generation even if a previous rule is reinstated."""
    def __init__(self, version: Version, grants: Iterable[Grant] = (), *,
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)):
        self._lock = RLock()
        self._issuer = object()
        self._clock = clock
        self._version = version
        self._generation = 0
        self._grants: dict[tuple[Access, str], Grant] = {}
        for grant in grants:
            self.put(grant)

    def put(self, rule: Grant) -> None:
        if not isinstance(rule, Grant) or rule.version != self._version:
            raise PermissionError("Grant version mismatch")
        with self._lock:
            self._grants[rule.access, rule.handle] = rule
            self._generation += 1

    def revoke(self, access: Access, handle: str) -> None:
        with self._lock:
            self._grants.pop((access, handle), None)
            self._generation += 1

    def snapshot(self, access: Access, version: Version) -> tuple[int, dict[str, Grant]]:
        with self._lock:
            if version != self._version:
                raise PermissionError("Evidence and policy versions differ")
            now = self._clock()
            return self._generation, {
                h: rule for (context, h), rule in self._grants.items()
                if context == access and rule.match and now < rule.expires
            }

    def allows(self, access: Access, version: Version, fragment: Fragment) -> bool:
        """Recheck before consuming an already delivered reference, including its scope."""
        generation, active = self.snapshot(access, version)
        rule = active.get(fragment.handle)
        return bool(rule and fragment.version == version and rule.revision == fragment.revision
                    and fragment._access == access and fragment._generation == generation
                    and fragment._issuer is self._issuer
                    and isinstance(fragment.visible, View) and fragment.visible.documented()
                    and fragment.visible == _project(fragment.visible, rule))



@dataclass(frozen=True)
class Fragment:
    """A projected response. Neither the local exam identifier nor raw text is present."""
    handle: str = field(repr=False)
    revision: str
    version: Version
    visible: View = field(repr=False)
    relevance: float
    roles: tuple[float, float, float]
    _generation: int = field(repr=False, compare=False)
    _access: Access = field(repr=False, compare=False)
    _issuer: object = field(repr=False, compare=False)


class Scorer(Protocol):
    def predict(self, q: np.ndarray, z: np.ndarray, relations: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray]: ...


class Shard:
    """Source-side adjacency lists for one pinned release. A new release rebuilds the shard."""
    def __init__(self, version: Version, entries: Iterable[Evidence]):
        self._version = version
        self._by_hypothesis: dict[str, list[Evidence]] = {}
        self._handles: set[str] = set()
        for entry in entries:
            if not isinstance(entry, Evidence) or entry.handle in self._handles:
                raise ValueError("Expected original evidence with distinct handles")
            self._handles.add(entry.handle)
            self._by_hypothesis.setdefault(entry.hypothesis, []).append(entry)

    def _visible(self, hypothesis: str, active: dict[str, Grant]):
        for source in self._by_hypothesis.get(hypothesis, []):
            grant = active.get(source.handle)
            if grant is None or grant.revision != source.revision or not grant.fields:
                continue
            projection = _project(source.observations, grant)
            if projection.documented():
                yield source, projection

    def _count(self, hypothesis: str, requirements: dict[str, State], active: dict[str, Grant]):
        combined: dict[tuple[str, str], dict[str, set[State]]] = {}
        for source, projection in self._visible(hypothesis, active):
            key = (source.exam, source.subject)
            facts = combined.setdefault(key, {})
            for item in projection.documented().values():
                if (item.subject, item.time) == ("target", "index"):
                    facts.setdefault(item.key, set()).add(item.state)
        return sum(all(facts.get(key) == {state} for key, state in requirements.items())
                   for facts in combined.values())


class EvidenceGraph:
    """Coordinate local shards for research. Each original exam has one owning shard."""
    def __init__(self, version: Version, shards: Iterable[Shard]):
        self.version = version
        self._shards = tuple(shards)
        handles: set[str] = set()
        for shard in self._shards:
            if shard._version != version or handles & shard._handles:
                raise ValueError("Inconsistent release or duplicate evidence handles")
            handles.update(shard._handles)

    def count_support(self, access: Access, policy: Policy, hypothesis: str,
                      requirements: dict[str, State]) -> int:
        """Internal statistic on eligible visible evidence, never a release authorisation."""
        if not requirements or any(not isinstance(v, State) or v is State.MISSING
                                   for v in requirements.values()):
            raise ValueError("Specify documented criteria")
        snapshot = policy.snapshot(access, self.version)
        total = sum(s._count(token(hypothesis), requirements, snapshot[1]) for s in self._shards)
        if policy.snapshot(access, self.version) != snapshot:
            raise PermissionError("Policy changed during count")
        return total

    def retrieve(self, query: View, hypothesis: str, access: Access, policy: Policy,
                 scorer: Scorer, *, threshold: float, candidate_limit: int = 5) -> tuple[Fragment, ...]:
        """Shortlist locally projected candidates, then release at most two.

        Five preserves the original sandbox default. Set 20 for the illustrative
        selection funnel. The separate top-five evaluation never expands release.
        """
        if type(candidate_limit) is not int or candidate_limit <= 0:
            raise ValueError("Candidate limit must be a positive integer")
        token(hypothesis)
        if not 0 <= threshold <= 1:
            raise ValueError("Set a release threshold in [0, 1]")
        snapshot = policy.snapshot(access, self.version)
        if not query.documented():
            return ()
        q = encode(query)
        candidates = []
        for shard in self._shards:
            for source, visible in shard._visible(hypothesis, snapshot[1]):
                rel = relation_features(query, visible, hypothesis)
                # Hard constraints after disclosure. Contradictions may be counterevidence.
                if not rel[0] or not np.allclose(rel[4:7], 1):
                    continue
                z = encode(visible)
                norm = np.linalg.norm(q) * np.linalg.norm(z)
                similarity = float(q @ z / norm) if norm else 0.
                candidates.append((similarity, source.handle, source.revision, visible, z, rel))
        top = sorted(candidates, key=lambda c: (-c[0], c[1]))[:candidate_limit]
        if not top:
            return ()
        scores, probs = scorer.predict(np.stack([q] * len(top)),
                                       np.stack([c[4] for c in top]),
                                       np.stack([c[5] for c in top]))
        scores, probs = np.asarray(scores, dtype=float), np.asarray(probs, dtype=float)
        if (scores.shape != (len(top),) or probs.shape != (len(top), 3)
                or not np.all((scores >= 0) & (scores <= 1))
                or not np.all((probs >= 0) & (probs <= 1))
                or not np.allclose(probs.sum(axis=1), 1)):
            raise ValueError("Invalid probabilities from scorer")
        result = []
        for i in sorted(range(len(top)), key=lambda j: (-scores[j], top[j][1])):
            if scores[i] < threshold or len(result) >= 2:
                break
            _, handle, revision, visible, _, _ = top[i]
            result.append(Fragment(handle, revision, self.version, visible, float(scores[i]),
                                   tuple(map(float, probs[i])), snapshot[0], access, policy._issuer))
        if policy.snapshot(access, self.version) != snapshot:
            raise PermissionError("Policy changed or expired during retrieval")
        return tuple(result)
