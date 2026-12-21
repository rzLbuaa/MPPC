"""NumPy implementation of the local evidence-ranking objectives.

The layer sizes, feature concatenation,
two-logit relevance head, individual auxiliary losses and their allocation are
reconstruction choices. They do not identify the original implementation.
Only locally prepared, permitted features should reach this module. There is
no access control, training data or fitted state here.
"""

from dataclasses import dataclass
from typing import Mapping

import numpy as np


def _matrix(data, width):
    array = np.asarray(data)
    if array.ndim != 2 or array.shape[1] != width or array.dtype.kind not in "iufb":
        raise ValueError(f"Expected a real-valued matrix with {width} columns")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError("Encode missingness explicitly before ranking")
    return array


@dataclass(frozen=True)
class Inputs:
    """Row-aligned query and evidence features, plus relation features for a hypothesis."""

    q: np.ndarray
    z: np.ndarray
    relations: np.ndarray

    def __post_init__(self):
        for name, width in (("q", 117), ("z", 117), ("relations", 50)):
            object.__setattr__(self, name, _matrix(getattr(self, name), width))
        if len(self.q) != len(self.z) or len(self.q) != len(self.relations):
            raise ValueError("Mismatched input row counts")


@dataclass(frozen=True)
class Labelled:
    """Relevance is binary. Roles are support (0), counterevidence (1), insufficient (2)."""

    inputs: Inputs
    relevant: np.ndarray
    role: np.ndarray

    def __post_init__(self):
        for name, classes in (("relevant", 2), ("role", 3)):
            y = np.asarray(getattr(self, name))
            if (y.shape != (len(self.inputs.q),) or y.dtype.kind not in "buif"
                    or not np.isin(y, np.arange(classes)).all()):
                raise ValueError(f"Expected one valid {name} label per row")
            object.__setattr__(self, name, y.astype(np.intp))


@dataclass(frozen=True)
class Counterfactual:
    """A is preferred to B before intervention. Both remain available afterwards.

    Callers must verify clinical validity, eligibility and candidate reachability.
    Relations may change with the query. The two evidence vectors stay fixed.
    """

    original_a: Inputs
    original_b: Inputs
    modified_a: Inputs
    modified_b: Inputs
    action: np.ndarray

    @property
    def views(self):
        return self.original_a, self.original_b, self.modified_a, self.modified_b

    def __post_init__(self):
        a, b, c, d = self.views
        actions = np.asarray(self.action)
        if actions.shape != (len(a.q),) or not np.isin(actions, ("reverse", "retain", "reduce")).all():
            raise ValueError("Expected one of reverse, retain or reduce per pair")
        if not np.array_equal(a.q, b.q) or not np.array_equal(c.q, d.q):
            raise ValueError("Compare candidates under the same query")
        if not np.array_equal(a.z, c.z) or not np.array_equal(b.z, d.z):
            raise ValueError("Keep both candidates fixed across queries")
        for first, second in ((a, b), (c, d)):
            same = ((first.z == second.z).all(1)
                    & (first.relations == second.relations).all(1))
            if same.any():
                raise ValueError("Candidate inputs are indistinguishable")
        identical = ((a.q == c.q).all(1) & (a.relations == c.relations).all(1)
                     & (b.relations == d.relations).all(1))
        if np.any(identical & (actions != "retain")):
            raise ValueError("Reversing or reducing a margin requires a change in model inputs")
        object.__setattr__(self, "action", actions)


@dataclass(frozen=True)
class TrainingBatch:
    """Views align with the base rows. Missing views disable their loss terms.

    Labels for masked queries and field projections must reflect the visible
    information. A paraphrase must preserve the underlying facts.
    """

    base: Labelled
    paraphrase: Inputs | None = None
    masked: Labelled | None = None
    projected: Labelled | None = None
    pairs: Counterfactual | None = None

    def __post_init__(self):
        n = len(self.base.inputs.q)
        if not n:
            raise ValueError("Training requires at least one example")
        for view in (self.paraphrase, self.masked and self.masked.inputs,
                     self.projected and self.projected.inputs, self.pairs and self.pairs.original_a):
            if view is not None and len(view.q) != n:
                raise ValueError("Training views must have the same number of rows")


def _softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    denominator = exp.sum(axis=1, keepdims=True)
    return exp / denominator, shifted - np.log(denominator)


def _pair_loss(scores, action, margin):
    """Return per-row loss and gradients in A, B, modified A, modified B order."""
    a, b, c, d = scores.T
    delta, changed = a - b, c - d
    # Equation (4) uses the opposite margin for a reversal. Retention uses
    # the same margin. Reduced certainty targets a tie in the modified view.
    sign = np.where(action == "reverse", -1.0, 1.0)
    reduce = action == "reduce"
    loss = np.maximum(0, margin - delta)
    loss += np.where(reduce, np.abs(changed), np.maximum(0, margin - sign * changed))
    first = -(delta < margin).astype(float)
    second = np.where(reduce, np.sign(changed), -sign * (sign * changed < margin))
    return loss, np.column_stack((first, -first, second, -second))


class Ranker:
    """Shared encoder and two-headed re-ranker. New instances have random weights."""

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        self._params = {}
        for name, m, n in (("encoder", 117, 12), ("hidden", 98, 24), ("head", 24, 5)):
            limit = np.sqrt(6.0 / (m + n))
            self._params[name] = rng.uniform(-limit, limit, size=(m, n))
            self._params[name + "_bias"] = np.zeros(n)

    def state_dict(self) -> dict[str, np.ndarray]:
        """Return independent copies, suitable for computing local model updates."""
        return {name: value.copy() for name, value in self._params.items()}

    def load_state_dict(self, state: Mapping[str, np.ndarray]):
        """Replace all parameters after validating the entire state."""
        if set(state) != set(self._params):
            raise ValueError("Parameter keys differ")
        copy = {}
        for key, previous in self._params.items():
            value = np.asarray(state[key])
            if value.shape != previous.shape or value.dtype.kind not in "iuf":
                raise ValueError(f"Invalid shape or type for {key}")
            copy[key] = value.astype(float, copy=True)
            if not np.isfinite(copy[key]).all():
                raise ValueError(f"Nonfinite parameter in {key}")
        self._params = copy

    def _forward(self, x, rows):
        p = self._params
        query, evidence = x.q[rows], x.z[rows]
        q = np.tanh(query @ p["encoder"] + p["encoder_bias"])
        z = np.tanh(evidence @ p["encoder"] + p["encoder_bias"])
        joint = np.column_stack((q, z, np.abs(q - z), q * z, x.relations[rows]))
        hidden = np.tanh(joint @ p["hidden"] + p["hidden_bias"])
        logits = hidden @ p["head"] + p["head_bias"]
        score, log_score = _softmax(logits[:, :2])
        role, log_role = _softmax(logits[:, 2:])
        cache = (query, evidence, q, z, joint, hidden)
        return score, role, log_score, log_role, cache

    def predict(self, q, z, relations):
        """Return relevance (N,) and role (N,3) probabilities, not disease risks."""
        score, role, *_ = self._forward(Inputs(q, z, relations), slice(None))
        return score[:, 1], role

    def _backward(self, cache, d_logits, grad):
        query, evidence, q, z, joint, hidden = cache
        grad["head"] += hidden.T @ d_logits
        grad["head_bias"] += d_logits.sum(axis=0)
        d_hidden = (d_logits @ self._params["head"].T) * (1 - hidden**2)
        grad["hidden"] += joint.T @ d_hidden
        grad["hidden_bias"] += d_hidden.sum(axis=0)
        d_joint = d_hidden @ self._params["hidden"].T
        dq, dz, distance, product = np.split(d_joint[:, :48], 4, axis=1)
        signed = distance * np.sign(q - z)
        dq = (dq + signed + product * z) * (1 - q**2)
        dz = (dz - signed + product * q) * (1 - z**2)
        grad["encoder"] += query.T @ dq + evidence.T @ dz
        grad["encoder_bias"] += (dq + dz).sum(axis=0)

    def _objective(self, batch, rows, margin, auxiliary_weight, pair_weight):
        if (not np.isfinite([margin, auxiliary_weight, pair_weight]).all()
                or not 0 < margin <= 1 or min(auxiliary_weight, pair_weight) < 0):
            raise ValueError("Expected 0 < margin <= 1 and nonnegative finite loss weights")
        grad = {name: np.zeros_like(value) for name, value in self._params.items()}
        n = len(rows)
        idx = np.arange(n)
        # The four auxiliary terms share the auxiliary budget equally.
        aux = auxiliary_weight / 4

        def supervised(labelled, weight, role_weight):
            relevance, role, log_r, log_role, cache = self._forward(labelled.inputs, rows)
            y, classes = labelled.relevant[rows], labelled.role[rows]
            loss = -weight * log_r[idx, y].mean() - role_weight * log_role[idx, classes].mean()
            relevance[idx, y] -= 1
            role[idx, classes] -= 1
            self._backward(cache, np.column_stack((weight * relevance, role_weight * role)) / n, grad)
            return loss

        loss = supervised(batch.base, 1.0, aux)
        for view in (batch.masked, batch.projected):
            if view is not None:
                loss += supervised(view, aux / 2, aux / 2)

        if batch.paraphrase is not None:
            # Consistency of the shared query encodings, irrespective of candidate.
            w, b = self._params["encoder"], self._params["encoder_bias"]
            x, y = batch.base.inputs.q[rows], batch.paraphrase.q[rows]
            u, v = np.tanh(x @ w + b), np.tanh(y @ w + b)
            loss += aux * np.mean((u - v) ** 2)
            d = 2 * aux * (u - v) / u.size
            du, dv = d * (1 - u**2), -d * (1 - v**2)
            grad["encoder"] += x.T @ du + y.T @ dv
            grad["encoder_bias"] += (du + dv).sum(axis=0)

        if batch.pairs is not None and pair_weight:
            outputs = [self._forward(x, rows) for x in batch.pairs.views]
            scores = np.column_stack([out[0][:, 1] for out in outputs])
            penalties, partials = _pair_loss(scores, batch.pairs.action[rows], margin)
            loss += pair_weight * penalties.mean()
            for column, out in enumerate(outputs):
                prob = scores[:, column]
                d = pair_weight / n * partials[:, column] * prob * (1 - prob)
                logits = np.zeros((n, 5))
                logits[:, 0], logits[:, 1] = -d, d
                self._backward(out[-1], logits, grad)
        return float(loss), grad

    def loss_and_grad(self, batch: TrainingBatch, *, margin=0.24, auxiliary_weight=0.31,
                      pair_weight=0.15):
        """Mean objective and gradients, with no parameter update."""
        rows = np.arange(len(batch.base.inputs.q))
        return self._objective(batch, rows, margin, auxiliary_weight, pair_weight)

    def fit(self, batch: TrainingBatch, *, epochs=12, batch_size=32, lr=0.006,
            seed=0, margin=0.24, auxiliary_weight=0.31, pair_weight=0.15):
        """Run local Adam updates. Each invocation starts new optimiser moments."""
        if any(type(v) is not int or v <= 0 for v in (epochs, batch_size)):
            raise ValueError("epochs and batch_size must be positive integers")
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("Expected a positive finite learning rate")
        first = {name: np.zeros_like(v) for name, v in self._params.items()}
        second = {name: np.zeros_like(v) for name, v in self._params.items()}
        rng = np.random.default_rng(seed)
        step = 0
        for _ in range(epochs):
            order = rng.permutation(len(batch.base.inputs.q))
            for start in range(0, len(order), batch_size):
                rows = order[start:start + batch_size]
                loss, grad = self._objective(batch, rows, margin, auxiliary_weight, pair_weight)
                if not np.isfinite(loss) or any(not np.isfinite(g).all() for g in grad.values()):
                    raise FloatingPointError("Nonfinite training loss or gradient")
                step += 1
                for name, g in grad.items():
                    first[name] = 0.9 * first[name] + 0.1 * g
                    second[name] = 0.999 * second[name] + 0.001 * g**2
                    m = first[name] / (1 - 0.9**step)
                    v = second[name] / (1 - 0.999**step)
                    self._params[name] -= lr * m / (np.sqrt(v) + 1e-8)
        return self
