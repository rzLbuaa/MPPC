"""In-memory mathematical checks on randomly generated tensors."""

import unittest

import numpy as np

from clinical_ai.ranker import (
    Counterfactual, Inputs, Labelled, Ranker, TrainingBatch, _pair_loss,
)


def make_batch():
    rng = np.random.default_rng(7)
    n = 6
    q, alt, a, b = rng.normal(size=(4, n, 117))

    def view(x, y):
        return Inputs(x, y, rng.normal(size=(n, 50)))

    def label(x):
        return Labelled(x, rng.integers(2, size=n), rng.integers(3, size=n))

    base = view(q, a)
    pairs = Counterfactual(
        base, view(q, b), view(alt, a), view(alt, b),
        np.array(["retain", "reduce", "reverse"] * 2),
    )
    return TrainingBatch(
        label(base), paraphrase=view(q + 0.01, a),
        masked=label(view(q * (q > 0), a)), projected=label(view(q, a * (a < 0))),
        pairs=pairs,
    )


class TestRanker(unittest.TestCase):
    def test_dimensions_and_state_round_trip(self):
        x = make_batch().base.inputs
        original = Ranker()
        state = original.state_dict()
        self.assertEqual(sum(p.size for p in state.values()), 3917)
        clone = Ranker(seed=4)
        clone.load_state_dict(state)
        state["head"][:] = np.nan
        with self.assertRaises(ValueError):
            clone.load_state_dict(state)
        score, role = clone.predict(x.q, x.z, x.relations)
        self.assertEqual(score.shape, (len(x.q),))
        self.assertEqual(role.shape, (len(x.q), 3))
        self.assertTrue(np.all((score >= 0) & (score <= 1)))
        np.testing.assert_allclose(role.sum(axis=1), 1)
        expected = original.predict(x.q, x.z, x.relations)
        np.testing.assert_allclose(score, expected[0])
        np.testing.assert_allclose(role, expected[1])

    def test_joint_objective_directional_derivatives(self):
        batch, model = make_batch(), Ranker()
        state = model.state_dict()
        _, grad = model.loss_and_grad(batch, margin=0.9)
        rng = np.random.default_rng(12)
        eps = 1e-6
        for name, value in state.items():
            with self.subTest(parameter=name):
                direction = rng.normal(size=value.shape)
                direction /= np.linalg.norm(direction)

                def perturb(scale):
                    model.load_state_dict({**state, name: value + scale * direction})
                    return model.loss_and_grad(batch, margin=0.9)[0]

                numerical = (perturb(eps) - perturb(-eps)) / (2 * eps)
                self.assertAlmostEqual(numerical, np.sum(direction * grad[name]), places=7)

    def test_adam_reduces_loss_and_preserves_view_alignment(self):
        batch = make_batch()
        model = Ranker(seed=1)
        before, _ = model.loss_and_grad(batch)
        model.fit(batch, batch_size=4)
        after, _ = model.loss_and_grad(batch)
        self.assertLess(after, before)
        replay = Ranker(seed=1).fit(batch, batch_size=4)
        self.assertAlmostEqual(replay.loss_and_grad(batch)[0], after)

    def test_reversal_bound_and_modes(self):
        rng = np.random.default_rng(2)
        first = rng.random((15, 2))
        same = np.column_stack((first, first))
        margin = 0.24
        penalty, _ = _pair_loss(same, np.full(len(same), "reverse"), margin)
        self.assertTrue(np.all(penalty >= 2 * margin - 1e-12))
        preferred = np.array([[1, 0, 0, 1], [1, 0, 1, 0], [1, 0, 0, 0]])
        penalty, grad = _pair_loss(preferred, np.array(["reverse", "retain", "reduce"]), margin)
        np.testing.assert_allclose(penalty, 0)
        np.testing.assert_allclose(grad, 0)

    def test_invalid_views_and_labels(self):
        batch = make_batch()
        x = batch.base.inputs
        with self.assertRaises(ValueError):
            Inputs(x.q, x.z, x.relations[:, :-1])
        with self.assertRaises(ValueError):
            Inputs(x.q, x.z, np.full_like(x.relations, np.nan))
        with self.assertRaises(ValueError):
            Labelled(x, np.full(len(x.q), -1), batch.base.role)
        with self.assertRaises(ValueError):
            Counterfactual(x, x, x, x, np.full(len(x.q), "reverse"))
        with self.assertRaises(ValueError):
            Ranker().fit(batch, lr=-1)
        with self.assertRaises(ValueError):
            Ranker().fit(batch, margin=0)

    def test_pair_validity_is_checked_per_row_after_batching(self):
        pair = make_batch().pairs
        a, b, c, d = pair.views
        y = b.z.copy()
        r = b.relations.copy()
        y[1], r[1] = a.z[1], a.relations[1]
        with self.assertRaisesRegex(ValueError, "indistinguishable"):
            Counterfactual(a, Inputs(b.q, y, r), c, Inputs(d.q, y, d.relations), pair.action)
        for action in ("reduce", "reverse"):
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, "change"):
                Counterfactual(a, b, a, b, np.full(len(a.q), action))


if __name__ == "__main__":
    unittest.main()
