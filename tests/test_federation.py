"""Algebraic checks with disposable in-memory tensors and test doubles."""

import unittest
from dataclasses import replace
from unittest.mock import Mock

import numpy as np

from clinical_ai.federation import (
    FIELD,
    SCALE,
    NodeUpdate,
    RestrictedReceipt,
    RestrictedTask,
    Version,
    aggregate_local,
    decode_signed,
    encode_fixed,
    execute_restricted,
)


class TestLocalArithmetic(unittest.TestCase):
    def setUp(self):
        self.version = Version("base", "idx", "scope")
        self.base = {"weights": np.zeros((2, 4)), "offset": np.array(0.0)}

    def update(self, key, weight, offset):
        tensors = {k: np.full_like(v, offset) for k, v in self.base.items()}
        return NodeUpdate(key, self.version, weight, tensors)

    def test_field_boundaries_and_rounding(self):
        for value in (-FIELD // 2 + 1, -1, 0, 1, FIELD // 2):
            self.assertEqual(decode_signed(value % FIELD), value)
        for half in (0.5, -0.5, 1.5, -1.5):
            self.assertEqual(decode_signed(encode_fixed(half / SCALE)), round(half))
        with self.assertRaises(OverflowError):
            encode_fixed(FIELD / SCALE)

    def test_bound_order_shape_and_no_mutation(self):
        rng = np.random.default_rng(7)
        updates = [self.update("one", 2, -1 / 7), self.update("two", 1, 1 / 9)]
        for u in updates:
            u.delta["weights"][:] = rng.normal(size=self.base["weights"].shape)
        actual = aggregate_local(self.base, self.version, updates)
        reverse = aggregate_local(self.base, self.version, reversed(updates))
        for name, source in self.base.items():
            expected = sum(u.weight * u.delta[name] for u in updates) / sum(
                u.weight for u in updates
            )
            self.assertEqual(actual[name].shape, source.shape)
            np.testing.assert_allclose(actual[name], expected, atol=0.5 / SCALE, rtol=0)
            np.testing.assert_array_equal(actual[name], reverse[name])
            np.testing.assert_array_equal(source, np.zeros_like(source))

    def test_zero_weight_and_signed_update(self):
        self.base["offset"][()] = 1.0
        updates = [self.update("one", 0, 10), self.update("two", 1, -0.5)]
        state = aggregate_local(self.base, self.version, updates)
        self.assertEqual(state["offset"], 0.5)

    def test_incompatible_round(self):
        u = self.update("one", 1, 1)
        for key in ("model", "index", "policy"):
            wrong = replace(self.version, **{key: "other"})
            with self.assertRaises(ValueError):
                aggregate_local(self.base, wrong, [u])
        for group in ([], [u, u], [replace(u, weight=0)], [replace(u, delta={})]):
            with self.assertRaises(ValueError):
                aggregate_local(self.base, self.version, group)
        bad_shape = {**u.delta, "offset": np.array([0.0])}
        with self.assertRaises(ValueError):
            aggregate_local(self.base, self.version, [replace(u, delta=bad_shape)])

    def test_weight_and_range_validation(self):
        for bad in (-1, 0.25, True):
            with self.assertRaises((TypeError, ValueError)):
                self.update("one", bad, 0)
        with self.assertRaises(ValueError):
            aggregate_local(self.base, self.version, [self.update("one", 1, np.nan)])
        with self.assertRaises(OverflowError):
            aggregate_local(self.base, self.version, [self.update("one", FIELD, -1)])


class TestRestrictedBoundary(unittest.TestCase):
    def setUp(self):
        self.task = RestrictedTask(
            "request", Version("base", "idx", "scope"), "test", "sink",
            (("origin", "input"),), "aggregate",
        )
        self.adapter = Mock()
        self.adapter.permits.return_value = True
        self.receipt = RestrictedReceipt(self.task, "handle", True)
        self.adapter.run.return_value = self.receipt

    def submit(self):
        return execute_restricted(self.task, adapter=self.adapter)

    def test_opaque_references_are_omitted_from_repr(self):
        for marker in ("origin", "input", "request", "sink", "handle"):
            self.assertNotIn(marker, repr(self.task))
            self.assertNotIn(marker, repr(self.receipt))

    def test_missing_or_denied_adapter(self):
        with self.assertRaises(PermissionError):
            execute_restricted(self.task)
        self.adapter.permits.return_value = False
        with self.assertRaises(PermissionError):
            self.submit()
        self.adapter.run.assert_not_called()

    def test_inflight_revocation(self):
        self.adapter.permits.side_effect = [True, False]
        with self.assertRaises(PermissionError):
            self.submit()

    def test_mismatch_and_failed_verification(self):
        for receipt in (
            None,
            replace(self.receipt, authenticated=False),
            replace(self.receipt, task=replace(self.task, recipient="other")),
            replace(self.receipt, task=replace(self.task, request_id="old")),
        ):
            self.adapter.run.return_value = receipt
            with self.assertRaises(PermissionError):
                self.submit()

    def test_handle_only_and_error_propagation(self):
        self.assertEqual(self.submit(), self.receipt.output_ref)
        self.adapter.run.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.submit()


if __name__ == "__main__":
    unittest.main()
