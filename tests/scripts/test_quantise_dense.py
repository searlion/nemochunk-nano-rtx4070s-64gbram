"""The one-byte weight encoders of scripts/quantise_dense.py against their definitions."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import quantise_dense as q8  # noqa: E402


def bf16(x: np.ndarray) -> np.ndarray:
    """Round float32 to BF16 (nearest, ties to even), returned as float32."""
    bits = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.astype(np.uint32).view(np.float32)


class QuantiseDense(unittest.TestCase):
    def test_e4m3_is_round_to_nearest_even(self) -> None:
        rng = np.random.default_rng(0)
        vals = q8.e4m3_values()
        mids = (vals[1:] + vals[:-1]) / 2
        t = np.concatenate([rng.standard_normal(100_000) * np.exp(rng.uniform(-8, 7, 100_000)), [0.0, 448.0, 460.0, -500.0, 1e-9], vals, -vals, mids, -mids])
        t = np.resize(t.astype(np.float32), (1, (t.size // 32) * 32))
        codes = q8.e4m3_encode(t)
        self.assertLessEqual(int((codes & 0x7F).max()), 126)  # 0x7F is NaN
        got = q8.decode(codes, np.full((1, t.shape[1] // 32), 127, np.uint8), "e4m3")
        np.testing.assert_array_equal(got.astype(np.float64), q8.round_e4m3_reference(t))

    def test_e4m3_weights_are_exact(self) -> None:
        rng = np.random.default_rng(1)
        qscale = (2.0 ** rng.integers(-12, -2, size=(16, 8))).astype(np.float32)
        qscale[2, 3] = 0.0
        w = bf16(rng.standard_normal((16, 256)).astype(np.float32) * np.repeat(qscale, 32, axis=1) * 40)
        codes, exps = q8.quantise_e4m3(w, qscale)
        scale = np.repeat(qscale, 32, axis=1).astype(np.float64)
        want = q8.round_e4m3_reference(np.divide(w, scale, out=np.zeros(w.shape), where=scale != 0)) * scale
        np.testing.assert_array_equal(q8.decode(codes, exps, "e4m3").astype(np.float64), want)
        self.assertEqual(int(exps[2, 3]), 0)
        with self.assertRaises(SystemExit):
            q8.quantise_e4m3(w, qscale * 3)  # not a power of two

    def test_int8_uses_the_smallest_fitting_exponent(self) -> None:
        rng = np.random.default_rng(2)
        w = bf16((rng.standard_normal((32, 512)) * np.exp(rng.uniform(-6, 2, (32, 16))).repeat(32, 1)).astype(np.float32))
        w[5, 64:96] = 0.0
        w[6, 0] = 127.0 * 2.0**-3  # a block maximum that fits exactly
        codes, exps = q8.quantise_int8(w)
        top = np.abs(codes.view(np.int8).astype(np.int64)).reshape(32, 16, 32).max(axis=2)
        live = exps != 0
        self.assertTrue(((top[live] >= 64) & (top[live] <= 127)).all())
        self.assertEqual(int(exps[5, 2]), 0)
        self.assertFalse(codes[5, 64:96].any())
        got = q8.decode(codes, exps, "int8")
        step = np.repeat(np.where(live, 2.0 ** (exps.astype(np.float64) - 127), 0.0), 32, axis=1)
        self.assertTrue((np.abs(got - w) <= step / 2).all())
        np.testing.assert_array_equal(bf16(got), got)  # exactly representable in BF16
        self.assertLess(float(np.sqrt(((got - w) ** 2).sum() / (w**2).sum())), 0.012)


if __name__ == "__main__":
    unittest.main()
