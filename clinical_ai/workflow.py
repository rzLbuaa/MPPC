"""Local research coordination. The caller owns extraction and generation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

from .evidence import Access, EvidenceGraph, Fragment, Policy, Scorer
from .federation import NodeUpdate, Version, aggregate_local
from .observations import State, View, token
from .ranker import Ranker, TrainingBatch
from .review import Origin, Role, Fact, Source


def fit_round(base: Ranker, version: Version, batches: Mapping[str, TrainingBatch],
              weights: Mapping[str, int], *, epochs: int = 12, seed: int = 0) -> Ranker:
    """Plaintext simulation only. All nodes start from an identical model."""
    if set(batches) != set(weights) or not batches:
        raise ValueError("Participants must match the weight map")
    state = base.state_dict()
    updates = []
    for node in sorted(batches):
        model = Ranker(seed)
        model.load_state_dict(state)
        model.fit(batches[node], epochs=epochs, seed=seed)
        delta = {k: v - state[k] for k, v in model.state_dict().items()}
        updates.append(NodeUpdate(node, version, weights[node], delta))
    updated = Ranker(seed)
    updated.load_state_dict(aggregate_local(state, version, updates))
    return updated


@dataclass(frozen=True)
class Request:
    """Only local information and authorised facts. No reference labels."""
    original_text: str | None = field(repr=False)
    template: View | None = field(repr=False)
    evidence: tuple[Fragment, ...] = field(repr=False)


@dataclass(frozen=True)
class Prediction:
    """A local generator can only cite retrieved fragments it actually received."""
    labels: frozenset[str] = field(repr=False)
    citations: frozenset[str] = field(default=frozenset(), repr=False)

    def __post_init__(self) -> None:
        for name in ("labels", "citations"):
            items = getattr(self, name)
            if isinstance(items, str):
                raise ValueError("Expected a collection of tokens")
            object.__setattr__(self, name, frozenset(token(item) for item in items))
        if not self.labels or ("A" in self.labels and len(self.labels) > 1):
            raise ValueError("Provide a valid label set or return None for manual review")


@dataclass(frozen=True)
class Outcome:
    prediction: Prediction | None
    attempts: int

    @property
    def manual_required(self) -> bool:
        return self.prediction is None


def evaluate_inputs(original: str, view: View, hypothesis: str, graph: EvidenceGraph,
                    access: Access, policy: Policy, scorer: Scorer,
                    generate: Callable[[Request], Prediction | None], *,
                    threshold: float, retries: int = 5, candidate_limit: int = 5) -> dict[str, Outcome]:
    """Apply the C0–C3 design to one examination using a trusted local callback.

    C2 and C3 use the same normalised retrieval query. Input presentation
    differs. Only an explicit abstention or timeout is eligible for retry.
    """
    if not isinstance(original, str) or not original.strip():
        raise ValueError("Missing original description")
    if type(retries) is not int or not 0 <= retries <= 5:
        raise ValueError("Set zero to five retries")
    items = graph.retrieve(view, hypothesis, access, policy, scorer, threshold=threshold,
                           candidate_limit=candidate_limit)

    def check(items):
        if not all(policy.allows(access, graph.version, f) for f in items):
            raise PermissionError("A retrieved fragment is no longer available")

    outcomes = {}
    for index in range(4):
        use_template = index % 2 == 1
        req = Request(None if use_template else original, view if use_template else None,
                      items if index >= 2 else ())
        for attempt in range(1, retries + 2):
            check(req.evidence)
            try:
                answer = generate(req)
            except TimeoutError:
                answer = None
            check(req.evidence)
            if answer is not None:
                if not isinstance(answer, Prediction):
                    raise TypeError("Expected a structured prediction or None")
                if not answer.citations <= {f.handle for f in req.evidence}:
                    raise PermissionError("Citation outside the request")
                break
        outcomes[f"C{index}"] = Outcome(answer, attempt)
    return outcomes


def retrieved_fact(fragment: Fragment, key: str, role: Role, applicability: str,
                   rationale: str, *, access: Access, policy: Policy) -> Fact:
    """Bind a retrieved proposition to an authorised record revision and span."""
    if not policy.allows(access, fragment.version, fragment):
        raise PermissionError("Stale or denied source")
    finding = fragment.visible.documented().get(key)
    if finding is None or finding.span is None:
        raise PermissionError("An authorised finding and span are required")
    start, end = finding.span
    ref = Source(fragment.handle, fragment.revision, f"{start}:{end}", Origin.RETRIEVED)
    return Fact(finding.subject, finding.time, finding.key, finding.state.value,
                "limited" if finding.state is State.LIMITED else "unspecified",
                applicability, rationale, role, ref)


def source_check(fragments: tuple[Fragment, ...], access: Access,
                 policy: Policy) -> Callable[[Source], bool]:
    """Create a revalidating callback for Review, restricted to retrieved sources."""
    def authorised(source: Source) -> bool:
        if source.origin is not Origin.RETRIEVED:
            return False
        for item in fragments:
            if (item.handle, item.revision) != (source.fragment_id, source.version):
                continue
            if not policy.allows(access, item.version, item):
                continue
            for f in item.visible.documented().values():
                if f.span and source.location == f"{f.span[0]}:{f.span[1]}":
                    return True
        return False
    return authorised
