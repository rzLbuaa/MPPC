"""In-memory review protocol for already structured, authorised inputs.

Use opaque identifiers. The calling application authenticates the actors, supplies
atomic facts and keeps the system conclusion and physician pair outside this
object until the last step. This module makes no diagnostic inferences.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Optional

Labels = frozenset[str]


class Stage(Enum):
    OBSERVATION = "observation"
    GUIDANCE = "guidance"
    SELECTION = "selection"
    DECISION = "decision"
    COMPLETE = "complete"


class Origin(Enum):
    CURRENT = "current"
    RETRIEVED = "retrieved"
    MISSING = "missing"


class Role(Enum):
    SUPPORT = "support"
    COUNTER = "counter"
    INSUFFICIENT = "insufficient"


def _token(value: str) -> str:
    if not isinstance(value, str) or not value or any(c.isspace() for c in value):
        raise ValueError("Expected a non-empty token without whitespace")
    return value


def _labels(values: Iterable[str]) -> Labels:
    if isinstance(values, (str, bytes)):
        raise TypeError("Pass a collection of label tokens")
    result = frozenset(_token(v) for v in values)
    if not result:
        raise ValueError("Missing output requires separate failure handling")
    return result


@dataclass(frozen=True)
class Source:
    """A reference to one authorised fragment at an exact version and location."""

    fragment_id: str
    version: str
    location: str
    origin: Origin

    def __post_init__(self) -> None:
        for token in (self.fragment_id, self.version, self.location):
            _token(token)
        if self.origin not in (Origin.CURRENT, Origin.RETRIEVED):
            raise ValueError("Only observed or retrieved facts have a source")


@dataclass(frozen=True)
class Fact:
    """One proposition supplied by the caller's structured rationale extractor."""

    subject: str
    timepoint: str
    predicate: str
    assertion: str
    visibility: str
    applicability: str
    rationale: str
    role: Role
    source: Optional[Source]

    def __post_init__(self) -> None:
        for token in (self.subject, self.timepoint, self.predicate, self.assertion,
                      self.visibility, self.applicability, self.rationale):
            _token(token)
        if not isinstance(self.role, Role):
            raise ValueError("Unknown evidence role")
        if self.source is None:
            if self.role is not Role.INSUFFICIENT or self.assertion != "missing":
                raise ValueError("A missing criterion must remain unresolved")
        elif not isinstance(self.source, Source) or self.assertion == "missing":
            raise ValueError("Expected a source for a documented assertion")

    @property
    def origin(self) -> Origin:
        return Origin.MISSING if self.source is None else self.source.origin


@dataclass(frozen=True)
class Claim:
    claim_id: str
    fact: Fact


@dataclass(frozen=True)
class Judgement:
    claim: Claim
    reviewer: str
    correct: bool
    reason: Optional[str]


@dataclass(frozen=True)
class Decision:
    observations: tuple[tuple[str, Labels], ...]
    adjudicator: Optional[str]
    reference: Labels
    judgements: tuple[Judgement, ...]
    system: Labels
    physician: str
    before: Labels
    after: Labels

    @property
    def omissions(self) -> Labels:
        return self.reference - self.system

    @property
    def extras(self) -> Labels:
        return self.system - self.reference

    @property
    def physician_agreement(self) -> tuple[bool, bool]:
        return self.before == self.reference, self.after == self.reference


class Review:
    """One examination, three independent reviewers and one final decision.

    Each claim requires one recorded judgement by a participating reviewer.
    The supplied authoriser should bind the recipient, purpose and current
    permissions. Each check requires an explicit True.
    """

    def __init__(self, authorize: Callable[[Source], bool]) -> None:
        self._authorize = authorize
        self._stage = Stage.OBSERVATION
        self._observations: dict[str, Labels] = {}
        self._reference: Labels = frozenset()
        self._adjudicator: Optional[str] = None
        self._claims: dict[str, Claim] = {}
        self._judgements: dict[str, Judgement] = {}

    @property
    def stage(self) -> Stage:
        return self._stage

    def _require(self, stage: Stage) -> None:
        if self.stage is not stage:
            raise RuntimeError(f"Expected stage {stage.value}")

    def _check(self, fact: Fact) -> None:
        if fact.source is not None and self._authorize(fact.source) is not True:
            raise PermissionError("Fragment unavailable for review")

    def observe(self, reviewer: str, labels: Iterable[str]) -> None:
        self._require(Stage.OBSERVATION)
        if _token(reviewer) in self._observations or len(self._observations) >= 3:
            raise ValueError("Expected a distinct reviewer with an open slot")
        self._observations[reviewer] = _labels(labels)

    def lock(self, *, adjudicated: Optional[Iterable[str]] = None,
             adjudicator: Optional[str] = None) -> None:
        self._require(Stage.OBSERVATION)
        if len(self._observations) != 3:
            raise RuntimeError("Incomplete independent review")
        answers = set(self._observations.values())
        if len(answers) == 1:
            if adjudicated is not None or adjudicator is not None:
                raise ValueError("Unanimous observations already define the reference")
            reference = answers.pop()
        else:
            if adjudicated is None or adjudicator is None:
                raise ValueError("Disagreement requires explicit adjudication")
            reference = _labels(adjudicated)
            self._adjudicator = _token(adjudicator)
        self._reference = reference
        self._stage = Stage.GUIDANCE

    def guide(self, facts: Iterable[Fact]) -> tuple[Claim, ...]:
        """Create one auditable claim per fact and release the set atomically."""
        self._require(Stage.GUIDANCE)
        claims = {}
        for i, fact in enumerate(facts):
            if not isinstance(fact, Fact):
                raise TypeError("Expected a structured fact")
            self._check(fact)
            key = f"claim-{i}"
            claims[key] = Claim(key, fact)
        if not claims:
            raise ValueError("Empty guidance requires separate failure handling")
        self._claims = claims
        self._stage = Stage.SELECTION
        return tuple(claims.values())

    def verify(self, claim_id: str, reviewer: str, *, correct: bool,
               reason: Optional[str] = None) -> None:
        self._require(Stage.SELECTION)
        if reviewer not in self._observations:
            raise PermissionError("Unknown reviewer")
        if claim_id not in self._claims or claim_id in self._judgements:
            raise ValueError("Expected an unverified claim")
        if type(correct) is not bool:
            raise TypeError("Expected an explicit binary judgement")
        if reason is not None:
            _token(reason)
        claim = self._claims[claim_id]
        self._check(claim.fact)
        self._judgements[claim_id] = Judgement(claim, reviewer, correct, reason)
        if len(self._judgements) == len(self._claims):
            self._stage = Stage.DECISION

    def decide(self, *, system: Iterable[str], before: Iterable[str],
               after: Iterable[str], physician: str) -> Decision:
        """Join separately held conclusions after every claim has been checked."""
        self._require(Stage.DECISION)
        if _token(physician) in self._observations or physician == self._adjudicator:
            raise ValueError("The diagnosing physician must be separate")
        for claim in self._claims.values():
            self._check(claim.fact)
        result = Decision(
            tuple(self._observations.items()), self._adjudicator, self._reference,
            tuple(self._judgements[key] for key in self._claims),
            _labels(system), physician, _labels(before), _labels(after),
        )
        self._stage = Stage.COMPLETE
        return result
