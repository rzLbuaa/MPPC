"""Plaintext numerical reference and a separate restricted execution boundary.

Only aggregate_local inspects arrays. It runs in one process with all inputs
visible. The restricted interface accepts opaque references and has no default
backend. Nothing in this module implements secure multiparty computation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral
from typing import Iterable, Mapping, Protocol

import numpy as np

FIELD = (1 << 61) - 1
SCALE = 1 << 16
_LIMIT = FIELD // 2
State = Mapping[str, np.ndarray]


def _name(value: str) -> None:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError("Identifiers must be nonempty, trimmed strings")


@dataclass(frozen=True)
class Version:
    """Pinned versions for the model, evidence index and disclosure policy."""

    model: str
    index: str
    policy: str

    def __post_init__(self) -> None:
        for value in (self.model, self.index, self.policy):
            _name(value)


@dataclass(frozen=True)
class NodeUpdate:
    """Delta relative to the pinned model, with an integer aggregation weight."""

    node: str
    version: Version
    weight: int
    delta: State = field(repr=False)

    def __post_init__(self) -> None:
        _name(self.node)
        if not isinstance(self.version, Version):
            raise TypeError("Expected a pinned version")
        if isinstance(self.weight, bool) or not isinstance(self.weight, Integral):
            raise TypeError("Weights must be integers")
        if self.weight < 0:
            raise ValueError("Weights cannot be negative")


def _checked(value: int) -> int:
    if abs(value) > _LIMIT:
        raise OverflowError("Outside the centred field range")
    return value


def decode_signed(residue: int) -> int:
    """Decode a field element to its centred integer representative."""
    if isinstance(residue, bool) or not isinstance(residue, Integral):
        raise TypeError("Expected an integer residue")
    r = int(residue) % FIELD
    return r if r <= _LIMIT else r - FIELD


def encode_fixed(value: float) -> int:
    """Encode a finite coordinate in the field, rounding ties to even."""
    if not np.isfinite(value):
        raise ValueError("Non-finite update")
    if abs(float(value)) > (_LIMIT + 1) / SCALE:
        raise OverflowError("Coordinate too large for fixed-point representation")
    return _checked(round(float(value) * SCALE)) % FIELD


def _array(value: np.ndarray) -> np.ndarray:
    if not isinstance(value, np.ndarray) or value.dtype.kind not in "fiu" or not value.size:
        raise TypeError("Expected a nonempty real numerical array")
    x = np.asarray(value, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Model parameters and deltas must be finite")
    return x


def _coordinate(terms: Iterable[tuple[int, float]], total: int) -> float:
    # Use Python integers so weighted products cannot overflow an int64.
    acc = 0
    bound = 0
    for weight, value in terms:
        residue = encode_fixed(value)
        # Conservative bound, independent of the order of the updates.
        bound = _checked(bound + weight * abs(decode_signed(residue)))
        acc = (acc + weight * residue) % FIELD
    return decode_signed(acc) / (SCALE * total)


def aggregate_local(
    state: State, version: Version, updates: Iterable[NodeUpdate]
) -> dict[str, np.ndarray]:
    """Apply one round of plaintext fixed-point averaging to a copy of state.

    All submitted deltas must use identical tensor names, shapes and versions.
    Each node may contribute once. No files, network calls or version changes
    occur. The caller controls the next release and its participating nodes.
    """
    if not isinstance(version, Version) or not state:
        raise ValueError("Supply a pinned version and a nonempty model")
    base = {}
    for key, value in state.items():
        _name(key)
        base[key] = _array(value)
    seen: set[str] = set()
    items = []
    total = 0
    for update in updates:
        if not isinstance(update, NodeUpdate):
            raise TypeError("Expected a NodeUpdate")
        if update.node in seen or update.version != version:
            raise ValueError("Duplicate node or mismatched version")
        seen.add(update.node)
        if set(update.delta) != set(base):
            raise ValueError("Mismatched parameter names")
        delta = {key: _array(value) for key, value in update.delta.items()}
        if any(d.shape != base[k].shape for k, d in delta.items()):
            raise ValueError("Mismatched tensor shape")
        weight = int(update.weight)
        total += weight
        items.append((weight, delta))
    if total <= 0:
        raise ValueError("A positive sum of weights is required")

    result = {}
    for key, original in base.items():
        columns = zip(*(delta[key].flat for _, delta in items))
        weights = tuple(weight for weight, _ in items)
        mean = np.fromiter(
            (_coordinate(zip(weights, values), total) for values in columns),
            dtype=np.float64,
            count=original.size,
        )
        with np.errstate(over="raise", invalid="raise"):
            result[key] = np.asarray(original + mean.reshape(original.shape))
    return result


@dataclass(frozen=True)
class RestrictedTask:
    """Local contract for one restricted job, containing no raw tensors."""

    request_id: str = field(repr=False)
    version: Version
    purpose: str = field(repr=False)
    recipient: str = field(repr=False)
    input_refs: tuple[tuple[str, str], ...] = field(repr=False)  # (participant, opaque handle)
    output_scope: str = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.version, Version):
            raise TypeError("Expected a pinned version")
        for value in (self.request_id, self.purpose, self.recipient, self.output_scope):
            _name(value)
        if not isinstance(self.input_refs, tuple) or not self.input_refs:
            raise ValueError("Participant references are required")
        seen = set()
        for pair in self.input_refs:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError("Expected participant and handle pairs")
            node, ref = pair
            _name(node)
            _name(ref)
            if node in seen:
                raise ValueError("Duplicate participant")
            seen.add(node)


@dataclass(frozen=True)
class RestrictedReceipt:
    """The private adapter must authenticate the binding of task and output."""

    task: RestrictedTask = field(repr=False)
    output_ref: str = field(repr=False)
    authenticated: bool


class RestrictedAdapter(Protocol):
    """Repository-local interface. Implement privately after authorisation."""

    def permits(self, task: RestrictedTask) -> bool:
        """Check current caller identity, purpose, versions and authorisation."""
        ...

    def run(self, task: RestrictedTask) -> RestrictedReceipt:
        """Execute the approved task and verify its receipt in the private system."""
        ...


def execute_restricted(
    task: RestrictedTask, *, adapter: RestrictedAdapter | None = None
) -> str:
    """Return an opaque output handle only after checks at both boundaries."""
    if adapter is None:
        raise PermissionError("Motif and DeTensor access and a private adapter are required")
    if not isinstance(task, RestrictedTask) or adapter.permits(task) is not True:
        raise PermissionError("Task denied")
    receipt = adapter.run(task)
    if (
        not isinstance(receipt, RestrictedReceipt)
        or receipt.authenticated is not True
        or receipt.task != task
        or adapter.permits(task) is not True
    ):
        raise PermissionError("Unverified, mismatched or revoked result")
    _name(receipt.output_ref)
    return receipt.output_ref
