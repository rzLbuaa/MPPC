"""Local simulation of the review sequence in Fig. 1c on synthetic symbols.

The host supplies authorised facts, authenticates the actors and withholds
proposals until reveal(). The initial assessment and the eventual signed
report are separate records. No clinical judgement is inferred here.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from .review import Claim, Fact, Judgement, Labels, Source, Stage, _labels, _token


@dataclass(frozen=True)
class Proposals:
    """Assessments disclosed to the panel only after evidence review."""

    system: Labels
    before: Labels
    after: Labels
    physician: str


@dataclass(frozen=True)
class SignedReview:
    first_reviewer: str
    initial: Labels
    judgements: tuple[Judgement, ...]
    proposals: Proposals
    checks: tuple[tuple[str, Labels], ...]
    signer: str
    adjudicator: str | None
    reference: Labels


class PanelReview:
    """One independent assessment followed by evidence checks and panel sign-off."""

    def __init__(self, authorize: Callable[[Source], bool]) -> None:
        self._authorize = authorize
        self._stage = Stage.OBSERVATION
        self._claims: dict[str, Claim] = {}
        self._judgements: dict[str, Judgement] = {}
        self._checks: dict[str, Labels] = {}
        self._proposals: Proposals | None = None

    @property
    def stage(self) -> Stage:
        return self._stage

    def _require(self, stage: Stage) -> None:
        if self._stage is not stage:
            raise RuntimeError(f"Expected stage {stage.value}")

    def _validate(self, fact: Fact) -> None:
        if fact.source is not None and self._authorize(fact.source) is not True:
            raise PermissionError("Source unavailable for review")

    def _recheck(self) -> None:
        for claim in self._claims.values():
            self._validate(claim.fact)

    def observe(self, reviewer: str, labels: Iterable[str]) -> None:
        """Lock just the first reviewer's label set, before any disclosure."""
        self._require(Stage.OBSERVATION)
        self._first, self._initial = _token(reviewer), _labels(labels)
        self._stage = Stage.GUIDANCE

    def guide(self, facts: Iterable[Fact]) -> tuple[Claim, ...]:
        self._require(Stage.GUIDANCE)
        claims = {}
        for i, fact in enumerate(facts):
            if not isinstance(fact, Fact):
                raise TypeError("Expected a structured fact")
            self._validate(fact)
            key = f"claim-{i}"
            claims[key] = Claim(key, fact)
        if not claims:
            raise ValueError("Empty guidance requires separate failure handling")
        self._claims = claims
        self._stage = Stage.SELECTION
        return tuple(claims.values())

    def verify(self, claim_id: str, reviewer: str, *, correct: bool,
               reason: str | None = None) -> None:
        self._require(Stage.SELECTION)
        if reviewer != self._first:
            raise PermissionError("Only the initial reviewer checks these statements")
        if claim_id not in self._claims or claim_id in self._judgements:
            raise ValueError("Expected an unchecked statement")
        if type(correct) is not bool:
            raise TypeError("Expected an explicit binary judgement")
        if reason is not None:
            _token(reason)
        claim = self._claims[claim_id]
        self._validate(claim.fact)
        self._judgements[claim_id] = Judgement(claim, reviewer, correct, reason)
        if len(self._judgements) == len(self._claims):
            self._stage = Stage.DECISION

    def reveal(self, *, system: Iterable[str], before: Iterable[str],
               after: Iterable[str], physician: str) -> Proposals:
        """Enter the decision stage with the previously withheld proposals."""
        self._require(Stage.DECISION)
        if self._proposals is not None:
            raise RuntimeError("Proposals already disclosed")
        if _token(physician) == self._first:
            raise ValueError("The treating clinician cannot act as initial reviewer")
        self._recheck()
        self._proposals = Proposals(_labels(system), _labels(before),
                                    _labels(after), physician)
        return self._proposals

    def _panel(self) -> Proposals:
        self._require(Stage.DECISION)
        if self._proposals is None:
            raise RuntimeError("Panel review follows disclosure")
        self._recheck()
        return self._proposals

    def check(self, reviewer: str, labels: Iterable[str]) -> None:
        """Record a distinct panel member's review after disclosure."""
        proposal = self._panel()
        if (_token(reviewer) in (self._first, proposal.physician)
                or reviewer in self._checks):
            raise ValueError("Expected a distinct panel member")
        self._checks[reviewer] = _labels(labels)

    def sign(self, signer: str, labels: Iterable[str], *,
             adjudicated: bool = False) -> SignedReview:
        """Supply the final reference explicitly. The code never votes on labels."""
        proposal = self._panel()
        if type(adjudicated) is not bool:
            raise TypeError("Expected a binary adjudication flag")
        if _token(signer) == proposal.physician:
            raise ValueError("The treating clinician cannot sign for the panel")
        if not self._checks:
            raise RuntimeError("A second review is required")
        reference = _labels(labels)
        # Conservative simulation rule described in docs/review.md.
        assessments = (proposal.system, proposal.before, proposal.after,
                       *self._checks.values(), reference)
        if any(answer != self._initial for answer in assessments) and not adjudicated:
            raise ValueError("Disagreement requires explicit adjudication")
        if adjudicated and len(self._checks) < 2:
            raise RuntimeError("Adjudication requires at least three reviewers")
        result = SignedReview(
            self._first, self._initial,
            tuple(self._judgements[key] for key in self._claims), proposal,
            tuple(self._checks.items()), signer, signer if adjudicated else None, reference,
        )
        self._stage = Stage.COMPLETE
        return result
