#!/usr/bin/env python3
"""L0 tests of the GPU kernels in kernels/cuda/nemo_core.cu against NumPy.

Synthetic inputs only, so no checkpoint is needed. The NumPy side reuses the
rounding helpers of tests/ref/refmodel.py; results are BF16, so a kernel passes
when nearly every element is bit-identical and none is off by more than a
couple of BF16 steps (float32 intermediates differ in the last bit).
"""

from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path

import ml_dtypes
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "unit"))
sys.path.insert(0, str(ROOT / "tests" / "ref"))

from harness import CudaDriver  # noqa: E402
from refmodel import act_quant, kv_quant, r16, sigmoid, silu, to_e4m3  # noqa: E402

BF16 = ml_dtypes.bfloat16
F32 = np.float32
MOD = "nemo_core"


class Dev:
    """Device buffers for one test; frees them on exit."""

    def __init__(self, drv: CudaDriver) -> None:
        self.drv = drv
        self.ptrs: list[int] = []

    def put(self, arr: np.ndarray, dtype: type) -> ctypes.c_void_p:
        data = np.ascontiguousarray(arr, dtype=dtype).tobytes()
        ptr = self.drv.alloc(max(len(data), 8))
        self.ptrs.append(ptr)
        self.drv.copy_htod(ptr, data)
        return ctypes.c_void_p(ptr)

    def zeros(self, nbytes: int) -> ctypes.c_void_p:
        ptr = self.drv.alloc(nbytes)
        self.ptrs.append(ptr)
        return ctypes.c_void_p(ptr)

    def get(self, ptr: ctypes.c_void_p, count: int, dtype: type) -> np.ndarray:
        self.drv.synchronize()
        raw = self.drv.copy_dtoh(ptr.value, count * np.dtype(dtype).itemsize)
        return np.frombuffer(raw, dtype=dtype).copy()

    def run(self, entry: str, grid: int, block: int, args: list) -> None:
        self.drv.launch(MOD, entry, (grid, 1, 1), (block, 1, 1), args)
        self.drv.synchronize()

    def release(self, count: int) -> None:
        """Free the `count` most recently allocated buffers."""
        for _ in range(count):
            self.drv.free(self.ptrs.pop())

    def close(self) -> None:
        self.release(len(self.ptrs))


def u32(v: int) -> ctypes.c_uint32:
    return ctypes.c_uint32(v)


def f32(v: float) -> ctypes.c_float:
    return ctypes.c_float(v)


def bf(rng: np.random.Generator, *shape: int, scale: float = 1.0) -> np.ndarray:
    return r16((rng.standard_normal(shape) * scale).astype(F32))


def close_bf16(name: str, got: np.ndarray, want: np.ndarray, min_exact: float = 0.97, max_steps: float = 2.0) -> None:
    got = got.astype(np.float64).reshape(-1)
    want = np.asarray(want, dtype=np.float64).reshape(-1)
    assert got.shape == want.shape, f"{name}: shape {got.shape} vs {want.shape}"
    exact = float(np.mean(got == want))
    step = np.maximum(np.abs(want), 1e-30) * 2.0**-7  # one BF16 step is at most this
    worst = float(np.max(np.abs(got - want) / step))
    ok = exact >= min_exact and worst <= max_steps
    print(f"  {name}: {exact * 100:.2f}% bit-identical, worst {worst:.2f} BF16 steps {'PASS' if ok else 'FAIL'}")
    assert ok, name


def close_f32(name: str, got: np.ndarray, want: np.ndarray, tol: float = 2e-5) -> None:
    got = got.astype(np.float64).reshape(-1)
    want = np.asarray(want, dtype=np.float64).reshape(-1)
    err = float(np.abs(got - want).max() / (np.abs(want).max() + 1e-30))
    print(f"  {name}: max rel err {err:.2e} {'PASS' if err <= tol else 'FAIL'}")
    assert err <= tol, name


def rms(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    x = r16(x)
    var = np.mean(x.astype(np.float64) ** 2)
    return r16(x * F32(1.0 / np.sqrt(var + eps)) * weight)


def test_fp8_round(d: Dev, rng: np.random.Generator) -> None:
    rows, cols = 6, 96
    scale = np.ldexp(1.0, rng.integers(-9, -3, size=(rows, cols // 32))).astype(F32)
    w = r16((rng.standard_normal((rows, cols)) * 300).astype(F32) * np.repeat(scale, 32, axis=1))
    pw, ps = d.put(w, BF16), d.put(scale, F32)
    d.run("nemo_fp8_round_w", 1, 256, [pw, ps, u32(rows * cols // 32)])
    want = r16(to_e4m3(w / np.repeat(scale, 32, axis=1)) * np.repeat(scale, 32, axis=1))
    close_bf16("fp8_round_w", d.get(pw, rows * cols, BF16), want, min_exact=1.0, max_steps=0.0)


def test_wide(d: Dev, rng: np.random.Generator) -> None:
    dim, nres, vocab, eps = 3072, 3, 7, 1e-5
    embed = bf(rng, vocab, dim)
    tok = np.array([5], dtype=np.int64)
    pstreams = d.zeros(nres * dim * 2)
    d.run("nemo_embed_wide", dim // 256, 256, [d.put(tok, np.int64), d.put(np.zeros(1, np.int32), np.int32), d.put(embed, BF16), pstreams, u32(dim), u32(nres), u32(0), u32(1)])
    close_bf16("embed_wide", d.get(pstreams, nres * dim, BF16), np.tile(embed[5], (nres, 1)), min_exact=1.0, max_steps=0.0)

    streams = bf(rng, nres, dim, scale=2.0)
    logit, weight = bf(rng, nres), bf(rng, dim)
    pout = d.zeros(dim * 2)
    d.run("nemo_wide_read", 1, 512, [d.put(streams, BF16), d.put(logit, BF16), d.put(weight, BF16), pout, u32(dim), u32(nres), f32(eps)])
    factor = r16(sigmoid(logit).astype(F32))
    close_bf16("wide_read", d.get(pout, dim, BF16), rms(factor @ streams, weight, eps))

    update, update2 = bf(rng, dim), bf(rng, dim)
    wlog, rlog = bf(rng, nres), bf(rng, nres)
    wr = (2.0 * sigmoid(wlog)).astype(F32)
    ret = (1.0 - 0.1 * sigmoid(-rlog)).astype(F32)
    for has2 in (0, 1):
        ps = d.put(streams, BF16)
        d.run("nemo_wide_write", dim // 256, 256, [ps, d.put(update, BF16), d.put(update2, BF16), d.put(wlog, BF16), d.put(rlog, BF16), u32(dim), u32(nres), f32(0.1), u32(has2)])
        u = update.astype(F32) + (update2 if has2 else 0)
        close_bf16(f"wide_write(update2={has2})", d.get(ps, nres * dim, BF16), r16(streams * ret[:, None] + u[None, :] * wr[:, None]))


def test_act_quant(d: Dev, rng: np.random.Generator) -> None:
    n, clamp = 4096, 16.0
    x = bf(rng, n, scale=6.0)
    x[64:96] = 0.0  # an all-zero block
    x[200] = 900.0  # saturates the block's scale
    act = r16(np.square(np.maximum(F32(clamp) * np.tanh(x / F32(clamp)), 0.0)).astype(F32))
    wants = {1: act, 2: act_quant(x), 3: act_quant(act)}
    for mode, want in wants.items():
        pout = d.zeros(n * 2)
        d.run("nemo_act_quant", 1, 128, [d.put(x, BF16), pout, u32(n), f32(clamp), u32(mode)])
        close_bf16(f"act_quant(mode={mode})", d.get(pout, n, BF16), want, min_exact=0.99)


def test_gdp(d: Dev, rng: np.random.Generator) -> None:
    heads, kd, vd, nh, eps = 24, 128, 64, 3, 1e-5
    q_dim, k_dim, v_dim = heads * kd, heads * nh * kd, heads * nh * vd
    cdim = q_dim + k_dim + v_dim
    conv_w = bf(rng, cdim, 4, scale=0.5)
    state = np.zeros((3, cdim), dtype=F32)
    pstate, pw = d.put(state, BF16), d.put(conv_w, BF16)
    a_log, dt_bias = bf(rng, heads, scale=0.5), bf(rng, heads)
    onorm = bf(rng, heads * vd)
    h = np.zeros((heads, vd, kd), dtype=np.float64)
    ph = d.zeros(heads * vd * kd * 4)
    for step in range(3):
        mixed = bf(rng, cdim)
        pconv = d.zeros(cdim * 2)
        d.run("nemo_gdp_conv", -(-cdim // 256), 256, [d.put(mixed, BF16), pstate, pw, pconv, u32(cdim)])
        window = np.concatenate([state, mixed[None]], axis=0)
        conv = r16(silu(np.einsum("dk,kd->d", conv_w, window)))
        state = window[1:]
        close_bf16(f"gdp_conv step {step}", d.get(pconv, cdim, BF16), conv)
        close_bf16(f"gdp_conv state {step}", d.get(pstate, 3 * cdim, BF16), state, min_exact=1.0, max_steps=0.0)

        db = bf(rng, heads * (1 + nh))
        gate = bf(rng, heads * vd)
        pout = d.zeros(heads * vd * 2)
        d.run("nemo_gdp_recur", heads, vd, [d.put(conv, BF16), d.put(db, BF16), d.put(a_log, BF16), d.put(dt_bias, BF16), ph, d.put(gate, BF16), d.put(onorm, BF16), pout, u32(heads), u32(kd), u32(vd), u32(nh), f32(eps)])
        q = conv[:q_dim].reshape(heads, kd).astype(np.float64)
        k = conv[q_dim : q_dim + k_dim].reshape(heads, nh, kd).astype(np.float64)
        v = conv[q_dim + k_dim :].reshape(heads, nh, vd).astype(np.float64)
        beta = sigmoid(db[heads:]).reshape(heads, nh)
        xg = db[:heads].astype(np.float64) + dt_bias
        g = -np.exp(a_log.astype(np.float64)) * np.log1p(np.exp(xg))
        for j in range(nh):
            kj = k[:, j] / np.sqrt((k[:, j] ** 2).sum(-1, keepdims=True) + 1e-6)
            if j == 0:
                h = h * np.exp(g)[:, None, None]
            vv = (v[:, j] - np.einsum("hvk,hk->hv", h, kj)) * beta[:, j : j + 1]
            h = h + vv[:, :, None] * kj[:, None, :]
        qn = q / np.sqrt((q**2).sum(-1, keepdims=True) + 1e-6) * kd**-0.5
        o = r16(np.einsum("hvk,hk->hv", h, qn).astype(F32))
        o = r16(o * silu(gate.reshape(heads, vd)))
        var = np.mean(o.astype(np.float64) ** 2, axis=-1, keepdims=True)
        o = r16(o * (1.0 / np.sqrt(var + eps)).astype(F32) * onorm.reshape(heads, vd))
        close_bf16(f"gdp_recur step {step}", d.get(pout, heads * vd, BF16), o, min_exact=0.9, max_steps=4.0)
        close_f32(f"gdp_recur state {step}", d.get(ph, heads * vd * kd, F32), h, tol=1e-4)


def test_dsa(d: Dev, rng: np.random.Generator) -> None:
    heads, hd, max_ctx = 16, 256, 2048
    for fp8 in (1, 0):
        pk, pv = d.zeros(max_ctx * hd * 2), d.zeros(max_ctx * hd * 2)
        keys: list[np.ndarray] = []
        vals: list[np.ndarray] = []
        for pos in range(300):
            kv = bf(rng, 2 * hd, scale=3.0)
            ppos = d.put(np.array([pos], np.int32), np.int32)
            d.run("nemo_dsa_append", 1, 32, [d.put(kv, BF16), pk, pv, ppos, u32(hd), u32(max_ctx), u32(fp8)])
            keys.append(kv_quant(kv[:hd]) if fp8 else kv[:hd])
            vals.append(kv_quant(kv[hd:]) if fp8 else kv[hd:])
            if pos not in (0, 1, 255, 256, 299):
                d.release(2)  # this step's kv and position buffers
                continue
            q = bf(rng, heads * hd)
            pout = d.zeros(heads * hd * 2)
            d.run("nemo_dsa_attend", heads, hd, [d.put(q, BF16), pk, pv, ppos, pout, u32(hd), u32(max_ctx)])
            kmat, vmat = np.stack(keys).astype(np.float64), np.stack(vals).astype(np.float64)
            scores = (q.reshape(heads, hd).astype(np.float64) @ kmat.T) * hd**-0.5
            prob = np.exp(scores - scores.max(-1, keepdims=True))
            prob /= prob.sum(-1, keepdims=True)
            close_bf16(f"dsa_attend(fp8_kv={fp8}, pos={pos})", d.get(pout, heads * hd, BF16), r16((prob @ vmat).astype(F32)), min_exact=0.9, max_steps=4.0)
        close_bf16(f"dsa_append(fp8_kv={fp8}) keys", d.get(pk, 300 * hd, BF16), np.stack(keys), min_exact=1.0, max_steps=0.0)


def test_moe(d: Dev, rng: np.random.Generator) -> None:
    n_exp, top_k, latent, scale, slot = 512, 10, 768, 3.16, 6
    logits = (rng.standard_normal(n_exp) * 2).astype(F32)
    logits[17] = logits[400]  # a tie: the lower index must rank first
    bias = (rng.standard_normal(n_exp) * 0.05).astype(F32)
    lat = bf(rng, latent)
    px, pids, pw = d.zeros(latent * 4), d.zeros(64), d.zeros(64)
    pdone, pready = d.put(np.array([1], np.uint64), np.uint64), d.put(np.array([0], np.uint64), np.uint64)
    d.run("nemo_moe_publish", 1, 512, [d.put(logits, F32), d.put(bias, F32), d.put(lat, BF16), px, pids, pw, pdone, pready, u32(slot), u32(n_exp), u32(top_k), u32(latent), f32(scale)])
    score = sigmoid(logits.astype(np.float64))
    top = np.argsort(-(score.astype(F32) + bias), kind="stable")[:top_k]
    got_ids = d.get(pids, top_k, np.int32)
    ok = got_ids.tolist() == top.tolist()
    print(f"  moe_publish ids: {'PASS' if ok else 'FAIL'}")
    assert ok, (got_ids.tolist(), top.tolist())
    close_f32("moe_publish weights", d.get(pw, top_k, F32), score[top] / score[top].sum() * scale)
    close_f32("moe_publish latent", d.get(px, latent, F32), lat, tol=0.0)
    ready, done = int(d.get(pready, 1, np.uint64)[0]), int(d.get(pdone, 1, np.uint64)[0])
    ok = ready == (slot + 1) << 48 and done == 0
    print(f"  moe_publish doorbell: {'PASS' if ok else 'FAIL'}")
    assert ok, (hex(ready), done)

    y = (rng.standard_normal(latent) * 40).astype(F32)
    weight = bf(rng, latent)
    pout = d.zeros(latent * 2)
    d.run("nemo_rms_f32", 1, 256, [d.put(y, F32), d.put(weight, BF16), pout, u32(latent), f32(1e-5)])
    close_bf16("rms_f32", d.get(pout, latent, BF16), rms(y, weight, 1e-5))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cubin", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    cubin = args.cubin
    if cubin is None:
        found = sorted((ROOT / "artifacts" / "kernels").glob("*/nemo_core.cubin"))
        assert found, "run scripts/build.py first"
        cubin = str(found[-1])
    rng = np.random.default_rng(2026)
    with CudaDriver(args.gpu) as drv:
        drv.load_cubin(MOD, Path(cubin))
        for test in (test_fp8_round, test_wide, test_act_quant, test_gdp, test_dsa, test_moe):
            print(f"L0 {test.__name__}:")
            dev = Dev(drv)
            try:
                test(dev, rng)
            finally:
                dev.close()
    print("L0 GPU nemo_core: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
