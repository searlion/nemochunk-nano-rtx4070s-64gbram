#!/usr/bin/env python3
"""L0: a routed expert gives the same bits on the GPU and on the CPU.

The decode step evaluates the experts whose records are in the VRAM cache on
the GPU and the others on the CPU worker. What the model writes must not depend
on which records happen to be cached, so the two kernels are required to agree
exactly, not within a tolerance. This drives `nemo_exp_w1_one` / `nemo_exp_w2_one`
against `nemo_moe_routed` on the same records and inputs, with the pool in one
and in two buffers, and compares the outputs as raw bits. (A prompt chunk does
all its experts on the GPU, with kernels that sum in another order.)

Synthetic records always; with `--ckpt DIR` (or `NEMO_CKPT`) real ones too.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
from pathlib import Path

import ml_dtypes
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "unit"))
sys.path.insert(0, str(ROOT / "tests" / "ref"))

from harness import CpuAbiRunner, CudaDriver  # noqa: E402
from refmodel import Checkpoint, act_quant, r16  # noqa: E402
from test_nemo_core import Dev, u32  # noqa: E402
from test_nemo_moe_cpu import by_columns, call_kernel, layer_runs, lex_order  # noqa: E402

BF16 = ml_dtypes.bfloat16
F32 = np.float32
MOD = "nemo_core"
STRIDE = 16
MAX_TOKENS = 8  # tokens one CPU call takes


def gpu_pairs(d: Dev, records: np.ndarray, x: np.ndarray, slots: np.ndarray, latent: int, hidden: int, quant: bool, base: int, cols: bool) -> np.ndarray:
    """Outputs [tokens, top_k, latent] of the pairs, from the pool `records` with its slots from `base` on in a second buffer."""
    tokens, top_k = slots.shape
    rec = records.shape[1]
    table = np.full((tokens, STRIDE), -1, np.int32)
    table[:, :top_k] = slots
    xin = act_quant(x) if quant else x  # the GPU kernels take the latent already quantised
    parts = [d.put(records[:base], np.uint8), d.put(records[base:], np.uint8)]
    pool = [*parts, parts[1], d.put(table, np.int32)]
    phid, pyp = d.zeros(tokens * top_k * hidden * 2), d.zeros(tokens * top_k * latent * 4)
    tail = [u32(rec), u32(STRIDE), u32(base)]
    d.drv.launch(MOD, "nemo_exp_w1_one", (hidden // 32, tokens * top_k, 1), (512, 1, 1), [*pool, d.put(xin, BF16), phid, u32(latent), u32(hidden), u32(top_k), u32(2 if quant else 0), *tail])
    entry, grid, block = ("nemo_exp_w2_cols_one", latent // 256, 128) if cols else ("nemo_exp_w2_one", latent // 32, 512)
    d.drv.launch(MOD, entry, (grid, tokens * top_k, 1), (block, 1, 1), [*pool, phid, pyp, u32(latent), u32(hidden), u32(top_k), *tail])
    out = d.get(pyp, tokens * top_k * latent, F32).reshape(tokens, top_k, latent)
    d.release(6)
    return out


def compare(name: str, d: Dev, runner: CpuAbiRunner, bufs: list[int], split: tuple[int, int], n_exp: int, ids: np.ndarray, records: np.ndarray, x: np.ndarray, latent: int, hidden: int) -> None:
    """`records[i]` is the record of expert `uniq[i]`, the sorted distinct experts of `ids`."""
    tokens, top_k = ids.shape
    uniq = np.unique(ids)
    slots = np.searchsorted(uniq, ids).astype(np.int32)
    flipped = by_columns(records, latent, hidden)
    # The CPU kernel looks records up by rank in a whole table: for the column form, one with the used ones only.
    order = lex_order(n_exp)
    whole = np.zeros((n_exp, records.shape[1]), np.uint8)
    for e, r in zip(uniq, flipped):
        whole[order.index(int(e))] = r
    rows_out = None
    for quant, cols in ((True, False), (False, False), (True, True), (False, True)):
        tables, cut = ([whole.ctypes.data], (0xFFFFFFFF, 0)) if cols else (bufs, split)
        cpu = np.concatenate([call_kernel(runner, tables, 0, x[t : t + MAX_TOKENS], ids[t : t + MAX_TOKENS], latent, hidden, n_exp, cut[0], cut[1], quant, cols) for t in range(0, tokens, MAX_TOKENS)])
        if not quant and not cols:
            rows_out = cpu
        elif not quant:
            scale = np.abs(rows_out).max(axis=2, keepdims=True)
            worst = float((np.abs(cpu.astype(np.float64) - rows_out) / scale).max())
            print(f"  {name}: W2 by columns against by rows, largest difference {worst:.2g} of a pair's largest output {'PASS' if worst < 1e-5 else 'FAIL'}")
            assert worst < 1e-5, name
        for base in (len(records), len(records) // 2):
            gpu = gpu_pairs(d, flipped if cols else records, x, slots, latent, hidden, quant, base, cols)
            same = gpu.view(np.uint32) == cpu.view(np.uint32)
            worst = float(np.abs(gpu.astype(np.float64) - cpu).max())
            ok = bool(same.all())
            kind = "one pool buffer" if base == len(records) else "two pool buffers"
            print(f"  {name}, quant={quant}, W2 by {"columns" if cols else "rows"}, GPU {kind}: {int(same.sum())}/{same.size} values bit-identical (largest difference {worst:.3g}) {'PASS' if ok else 'FAIL'}")
            assert ok, name


def inputs(rng: np.random.Generator, tokens: int, latent: int) -> np.ndarray:
    """Latent rows over a wide range of magnitudes, with zeros, tiny and saturating values."""
    x = rng.standard_normal((tokens, latent)) * np.exp(rng.uniform(-6.0, 5.0, size=(tokens, 1)))
    x[rng.random(x.shape) < 0.05] = 0.0
    x[0, : latent // 2] *= 1e-12
    x[1 % tokens, ::7] *= 300.0
    return r16(x.astype(F32))


def test_synthetic(d: Dev, runner: CpuAbiRunner, rng: np.random.Generator) -> None:
    latent, hidden, n_exp, top_k, tokens = 768, 4096, 12, 5, 16
    n1, s1, n2 = hidden * latent // 2, hidden * latent // 32, latent * hidden // 2
    rec = n1 + s1 + n2 + latent * hidden // 32
    table = rng.integers(0, 256, size=(n_exp, rec), dtype=np.uint8)
    # Scale codes spread over many powers of two, so that the order of the sums matters.
    table[:, n1 : n1 + s1] = rng.integers(108, 130, size=(n_exp, s1), dtype=np.uint8)
    table[:, n1 + s1 + n2 :] = rng.integers(108, 130, size=(n_exp, rec - n1 - s1 - n2), dtype=np.uint8)
    order = lex_order(n_exp)
    ids = np.stack([rng.choice(n_exp, size=top_k, replace=False) for _ in range(tokens)]).astype(np.int32)
    ids[:4] = [0, 3, 7, 10, 11]  # more than eight pairs of one expert: several batches
    uniq = np.unique(ids)
    records = np.stack([table[order.index(int(e))] for e in uniq])
    compare("synthetic records", d, runner, [table.ctypes.data], (0xFFFFFFFF, 0), n_exp, ids, records, inputs(rng, tokens, latent), latent, hidden)


def test_real(d: Dev, runner: CpuAbiRunner, rng: np.random.Generator, ckpt_dir: str) -> None:
    ckpt = Checkpoint(ckpt_dir)
    moe = ckpt.params["moe"]
    latent, hidden, n_exp, top_k = moe["expert_latent_dim"], moe["expert_hidden_dim"], moe["num_experts"], moe["num_experts_per_tok"]
    rec = 2 * (hidden * latent // 2) + hidden * latent // 32 + latent * hidden // 32
    order = lex_order(n_exp)
    tokens = 8
    for layer in (5, 32):
        runs = layer_runs(ckpt, layer, n_exp)
        split = (0, runs[0][1]) if len(runs) == 2 else (0xFFFFFFFF, 0)
        bufs = [np.asarray(r).ctypes.data for r, _ in runs]
        ids = np.stack([rng.choice(n_exp, size=top_k, replace=False) for _ in range(tokens)]).astype(np.int32)
        ids[1] = ids[0]  # repeated experts
        uniq = np.unique(ids)

        def record(e: int) -> np.ndarray:
            rank = order.index(e)
            for run, count in runs:
                if rank < count:
                    return np.asarray(run[rank * rec : (rank + 1) * rec])
                rank -= count
            raise AssertionError(e)

        records = np.stack([record(int(e)) for e in uniq])
        x = inputs(rng, tokens, latent)
        x[2:] = r16((rng.standard_normal((tokens - 2, latent)) * 0.5).astype(F32))  # the usual range
        compare(f"layers.{layer} real records", d, runner, bufs, split, n_exp, ids, records, x, latent, hidden)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("NEMO_CKPT"))
    ap.add_argument("--cubin", default=None)
    ap.add_argument("--so", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    kernels = sorted((ROOT / "artifacts" / "kernels").glob("*/nemo_core.cubin"))
    cubin = args.cubin or (str(kernels[-1]) if kernels else None)
    so = args.so or (str(Path(cubin).with_name("nemo_moe_cpu.so")) if cubin else None)
    assert cubin and so and Path(cubin).exists() and Path(so).exists(), "run scripts/build.py first"
    rng = np.random.default_rng(31)
    with CudaDriver(args.gpu) as drv, CpuAbiRunner(so, num_workers=args.workers, num_numa_nodes=1) as runner:
        drv.load_cubin(MOD, Path(cubin))
        dev = Dev(drv)
        try:
            print("L0 expert parity, synthetic:")
            test_synthetic(dev, runner, rng)
            if args.ckpt:
                print("L0 expert parity, real checkpoint:")
                test_real(dev, runner, rng, args.ckpt)
            else:
                print("(no --ckpt / NEMO_CKPT: skipped the real-weights case)")
        finally:
            dev.close()
    print("L0 GPU/CPU expert parity: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
