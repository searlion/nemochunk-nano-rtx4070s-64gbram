#!/usr/bin/env python3
"""L0 test of `nemo_moe_routed` (kernels/cpu/nemo_moe_cpu.c) against NumPy.

Always runs on a synthetic expert table (no weights needed). With
`--ckpt DIR` (or `NEMO_CKPT`), also runs on real expert records mapped from the
published shards, including the layer whose records straddle two shards.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "unit"))
sys.path.insert(0, str(ROOT / "tests" / "ref"))
sys.path.insert(0, str(ROOT / "scripts"))

from harness import CpuAbiRunner  # noqa: E402
from quantise_dense import flip_nibbles  # noqa: E402
from refmodel import Checkpoint, act_quant, nibble_lut, r16  # noqa: E402

F32 = np.float32
MAX_BUFS = 32
LUT = nibble_lut(True)


def by_columns(records: np.ndarray, latent: int, hidden: int) -> np.ndarray:
    """Expert records [n, bytes] with their second matrix stored by columns."""
    out = np.array(records)
    first = hidden * latent // 2 + hidden * latent // 32
    size = latent * hidden // 2
    for src, dst in zip(records, out):
        dst[first : first + size] = flip_nibbles(src[first : first + size].reshape(latent, hidden // 2)).reshape(-1)
        dst[first + size :] = src[first + size :].reshape(latent, hidden // 32).T.reshape(-1)
    return out


def lex_order(n: int) -> list[int]:
    return sorted(range(n), key=str)


def act(x: np.ndarray) -> np.ndarray:
    y = np.maximum(F32(16.0) * np.tanh(x.astype(np.float64) / 16.0), 0.0)
    return r16((y * y).astype(F32))


def fp4_matvec(w: np.ndarray, scale: np.ndarray, x: np.ndarray) -> np.ndarray:
    out_dim, in_dim = w.shape[0], w.shape[1] * 2
    vals = LUT[w].reshape(out_dim, in_dim // 32, 32).astype(np.float64)
    part = np.einsum("obi,bi->ob", vals, x.reshape(-1, 32).astype(np.float64))
    return (part * np.ldexp(1.0, scale.astype(np.int32) - 127)).sum(axis=1)


def reference(record: np.ndarray, latent: int, hidden: int, x: np.ndarray, quant: bool) -> np.ndarray:
    n1 = hidden * latent // 2
    s1 = hidden * latent // 32
    n2 = latent * hidden // 2
    w1 = record[:n1].reshape(hidden, latent // 2)
    sc1 = record[n1 : n1 + s1].reshape(hidden, latent // 32)
    w2 = record[n1 + s1 : n1 + s1 + n2].reshape(latent, hidden // 2)
    sc2 = record[n1 + s1 + n2 :].reshape(latent, hidden // 32)
    xq = act_quant(x) if quant else x
    h = act(fp4_matvec(w1, sc1, xq).astype(F32))
    hq = act_quant(h) if quant else h
    return fp4_matvec(w2, sc2, hq)


ID_STRIDE = 16
UNTOUCHED = F32(-12345.0)


def call_kernel(
    runner: CpuAbiRunner,
    bufs: list[int],
    moe_slot: int,
    x: np.ndarray,
    ids: np.ndarray,
    latent: int,
    hidden: int,
    num_experts: int,
    split_slot: int,
    split_records: int,
    quant: bool,
    cols: bool = False,
) -> np.ndarray:
    """Outputs [tokens, top_k, latent] for `x` [tokens, latent] and `ids` [tokens, top_k] (-1: skip the pair).

    Rows of skipped pairs come back holding UNTOUCHED.
    """
    x = np.ascontiguousarray(np.atleast_2d(x), dtype=F32)
    ids = np.atleast_2d(np.asarray(ids, dtype=np.int32))
    tokens, top_k = ids.shape
    table = np.full((tokens, ID_STRIDE), -1, dtype=np.int32)
    table[:, :top_k] = ids
    y = np.full((tokens, top_k, latent), UNTOUCHED, dtype=F32)
    watch = (moe_slot + 1) << 48
    padded = bufs + [0] * (MAX_BUFS - len(bufs))
    pack = struct.pack(
        f"<{MAX_BUFS}QQQQQIIIIIIIIII",
        *padded,
        x.ctypes.data,
        table.ctypes.data,
        y.ctypes.data,
        watch,
        latent,
        hidden,
        top_k,
        num_experts,
        split_slot,
        0xFFFFFFFF,
        split_records,
        0,
        (1 if quant else 0) | (2 if cols else 0),
        tokens,
    )
    assert runner.get_op_abi_args_size("nemo_moe_routed") == len(pack), "args struct size mismatch"
    ctx = runner.make_ctx(watch_value=watch, step_id=1)
    rc = runner.call_op("nemo_moe_routed", pack, ctx)
    assert rc == 0, f"nemo_moe_routed returned {rc}"
    return y


def check(name: str, got: np.ndarray, want: np.ndarray, tol: float) -> float:
    err = float(np.abs(got.astype(np.float64) - want).max() / (np.abs(want).max() + 1e-30))
    status = "PASS" if err <= tol else "FAIL"
    print(f"  {name}: max rel err {err:.3e} (tol {tol:.0e}) {status}")
    assert err <= tol, name
    return err


def test_synthetic(runner: CpuAbiRunner) -> None:
    latent, hidden, n_exp, top_k = 96, 256, 12, 5
    rec = 2 * (hidden * latent // 2) + hidden * latent // 32 + latent * hidden // 32
    rng = np.random.default_rng(1234)
    table = rng.integers(0, 256, size=(n_exp, rec), dtype=np.uint8)
    # Keep scale codes near unit scale so values stay in a sane range.
    n1, s1, n2 = hidden * latent // 2, hidden * latent // 32, latent * hidden // 2
    table[:, n1 : n1 + s1] = rng.integers(118, 124, size=(n_exp, s1), dtype=np.uint8)
    table[:, n1 + s1 + n2 :] = rng.integers(118, 124, size=(n_exp, rec - n1 - s1 - n2), dtype=np.uint8)
    order = lex_order(n_exp)
    # Two tokens; the second leaves two of its pairs to someone else.
    x = r16(rng.standard_normal((2, latent)).astype(F32) * 2.0)
    ids = np.array([[11, 0, 7, 10, 2], [3, -1, 11, -1, 5]], dtype=np.int32)

    def want_for(quant: bool) -> np.ndarray:
        out = np.full((2, top_k, latent), float(UNTOUCHED))
        for t in range(2):
            for j, e in enumerate(ids[t]):
                if e >= 0:
                    out[t, j] = reference(table[order.index(int(e))], latent, hidden, x[t], quant)
        return out

    for quant in (False, True):
        got = call_kernel(runner, [table.ctypes.data], 0, x, ids, latent, hidden, n_exp, 0xFFFFFFFF, 0, quant)
        check(f"synthetic quant={quant}", got[ids >= 0], want_for(quant)[ids >= 0], 2e-5)
        assert (got[1, [1, 3]] == UNTOUCHED).all(), "a skipped pair was written"
        flipped = by_columns(table, latent, hidden)
        got = call_kernel(runner, [flipped.ctypes.data], 0, x, ids, latent, hidden, n_exp, 0xFFFFFFFF, 0, quant, cols=True)
        check(f"synthetic quant={quant}, W2 by columns", got[ids >= 0], want_for(quant)[ids >= 0], 2e-5)
        assert (got[1, [1, 3]] == UNTOUCHED).all(), "a skipped pair was written"
    print("  synthetic skipped pairs left alone: PASS")
    # Split table: first 5 records in one buffer, the rest in another, as MoE slot 1.
    a, b = np.ascontiguousarray(table[:5]), np.ascontiguousarray(table[5:])
    dummy = np.zeros(rec, dtype=np.uint8)
    got = call_kernel(runner, [dummy.ctypes.data, a.ctypes.data, b.ctypes.data], 1, x, ids, latent, hidden, n_exp, 1, 5, True)
    check("synthetic split", got[ids >= 0], want_for(True)[ids >= 0], 2e-5)
    # Nothing to do is not an error.
    got = call_kernel(runner, [table.ctypes.data], 0, x, np.full((2, top_k), -1), latent, hidden, n_exp, 0xFFFFFFFF, 0, True)
    assert (got == UNTOUCHED).all()
    # Out-of-range expert id is rejected.
    pack_bad = np.array([n_exp, 0, 1, 2, 3], dtype=np.int32)
    try:
        call_kernel(runner, [table.ctypes.data], 0, x[0], pack_bad, latent, hidden, n_exp, 0xFFFFFFFF, 0, True)
    except AssertionError as exc:
        assert "returned -7" in str(exc), exc
    else:
        raise AssertionError("out-of-range expert id was accepted")
    print("  synthetic bad-id rejection: PASS")


def layer_runs(ckpt: Checkpoint, layer: int, n_exp: int) -> list[tuple[np.ndarray, int]]:
    """Contiguous file runs holding the layer's expert records, in file order."""
    runs: list[tuple[np.ndarray, int]] = []
    order = lex_order(n_exp)
    start = 0
    while start < n_exp:
        mm, _, _, (a, _) = ckpt.tensors[f"layers.{layer}.experts.{order[start]}.w1.weight"]
        end = start
        pos = a
        while end < n_exp:
            m2, _, _, (a2, _) = ckpt.tensors[f"layers.{layer}.experts.{order[end]}.w1.weight"]
            if m2 is not mm or a2 != pos:
                break
            _, _, _, (_, b2) = ckpt.tensors[f"layers.{layer}.experts.{order[end]}.w2.weight_scale"]
            pos = b2
            end += 1
        runs.append((mm[a:pos], end - start))
        start = end
    return runs


def test_real(runner: CpuAbiRunner, ckpt_dir: str) -> None:
    ckpt = Checkpoint(ckpt_dir)
    moe = ckpt.params["moe"]
    latent, hidden, n_exp, top_k = moe["expert_latent_dim"], moe["expert_hidden_dim"], moe["num_experts"], moe["num_experts_per_tok"]
    rec = 2 * (hidden * latent // 2) + hidden * latent // 32 + latent * hidden // 32
    order = lex_order(n_exp)
    rng = np.random.default_rng(7)
    for layer in (5, 32):
        runs = layer_runs(ckpt, layer, n_exp)
        print(f"  layers.{layer}: {len(runs)} contiguous run(s) of {[n for _, n in runs]} records")
        x = r16(rng.standard_normal(latent).astype(F32) * 0.5)
        ids = rng.choice(n_exp, size=top_k, replace=False).astype(np.int32)
        if len(runs) == 2:
            split = runs[0][1]
            ids[0], ids[1] = order[split - 1], order[split]  # one expert on each side of the split
        records = np.concatenate([np.asarray(r) for r, _ in runs]).reshape(n_exp, rec) if len(runs) > 1 else None
        want = np.zeros((1, top_k, latent), dtype=np.float64)
        for j, e in enumerate(ids):
            rank = order.index(int(e))
            record = records[rank] if records is not None else np.asarray(runs[0][0][rank * rec : (rank + 1) * rec])
            want[0, j] = reference(record, latent, hidden, x, True)
        bufs = [np.asarray(r).ctypes.data if isinstance(r, np.ndarray) else r.ctypes.data for r, _ in runs]
        split_slot, split_records = (0, runs[0][1]) if len(runs) == 2 else (0xFFFFFFFF, 0)
        t0 = time.perf_counter()
        got = call_kernel(runner, bufs, 0, x, ids, latent, hidden, n_exp, split_slot, split_records, True)
        first_ms = (time.perf_counter() - t0) * 1e3
        check(f"layers.{layer} real experts", got, want, 2e-5)
        t0 = time.perf_counter()
        reps = 20
        for _ in range(reps):
            call_kernel(runner, bufs, 0, x, ids, latent, hidden, n_exp, split_slot, split_records, True)
        warm_ms = (time.perf_counter() - t0) * 1e3 / reps
        print(f"  layers.{layer}: first call {first_ms:.2f} ms, warm {warm_ms:.2f} ms per layer call ({runner.num_workers} Python-pool workers)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("NEMO_CKPT"))
    ap.add_argument("--so", default=None)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--cpu-only", action="store_true", help="accepted for symmetry with other L0 tests")
    args = ap.parse_args()
    so = args.so
    if so is None:
        found = sorted((ROOT / "artifacts" / "kernels").glob("*/nemo_moe_cpu.so"))
        so = str(found[-1]) if found else None
    assert so and Path(so).exists(), f"missing nemo_moe_cpu.so ({so})"
    with CpuAbiRunner(so, num_workers=args.workers, num_numa_nodes=1) as runner:
        print("L0 nemo_moe_routed, synthetic:")
        test_synthetic(runner)
        if args.ckpt:
            print("L0 nemo_moe_routed, real checkpoint:")
            test_real(runner, args.ckpt)
        else:
            print("(no --ckpt / NEMO_CKPT: skipped the real-weights case)")
    print("L0 CPU nemo_moe_routed: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
