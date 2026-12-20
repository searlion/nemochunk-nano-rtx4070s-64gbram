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


def cu(d: Dev, n: int) -> ctypes.c_void_p:
    """`cu_seqlens` of a chunk with `n` real tokens."""
    return d.put(np.array([0, n], np.int32), np.int32)


def test_wide(d: Dev, rng: np.random.Generator) -> None:
    dim, nres, vocab, eps, tokens, real = 3072, 3, 7, 1e-5, 4, 3
    embed = bf(rng, vocab, dim)
    tok = np.array([5, 2, 6, 1_000_000], dtype=np.int64)  # the padding row's id is never read
    pstreams = d.zeros(tokens * nres * dim * 2)
    d.run("nemo_embed_wide", tokens * dim // 256, 256, [d.put(tok, np.int64), cu(d, real), d.put(embed, BF16), pstreams, u32(dim), u32(nres), u32(tokens), u32(0), u32(1)])
    want = np.stack([np.tile(embed[i], (nres, 1)) for i in (5, 2, 6, 0)])
    close_bf16("embed_wide", d.get(pstreams, tokens * nres * dim, BF16), want, min_exact=1.0, max_steps=0.0)

    streams = bf(rng, tokens, nres, dim, scale=2.0)
    logit, weight = bf(rng, nres), bf(rng, dim)
    pout = d.zeros(tokens * dim * 2)
    d.run("nemo_wide_read", tokens, 512, [d.put(streams, BF16), d.put(logit, BF16), d.put(weight, BF16), pout, u32(dim), u32(nres), f32(eps)])
    factor = r16(sigmoid(logit).astype(F32))
    close_bf16("wide_read", d.get(pout, tokens * dim, BF16), np.stack([rms(factor @ streams[t], weight, eps) for t in range(tokens)]))

    update, update2 = bf(rng, tokens, dim), bf(rng, tokens, dim)
    wlog, rlog = bf(rng, nres), bf(rng, nres)
    wr = (2.0 * sigmoid(wlog)).astype(F32)
    ret = (1.0 - 0.1 * sigmoid(-rlog)).astype(F32)
    for has2 in (0, 1):
        ps = d.put(streams, BF16)
        d.run("nemo_wide_write", tokens * dim // 256, 256, [ps, d.put(update, BF16), d.put(update2, BF16), d.put(wlog, BF16), d.put(rlog, BF16), u32(dim), u32(nres), f32(0.1), u32(has2), u32(tokens)])
        u = update.astype(F32) + (update2 if has2 else 0)
        close_bf16(f"wide_write(update2={has2})", d.get(ps, tokens * nres * dim, BF16), r16(streams * ret[None, :, None] + u[:, None, :] * wr[None, :, None]))

    x = bf(rng, tokens, dim)
    pout = d.zeros(dim * 2)
    d.run("nemo_gather_last", dim // 256, 256, [d.put(x, BF16), pout, u32(dim), cu(d, real)])
    close_bf16("gather_last", d.get(pout, dim, BF16), x[real - 1], min_exact=1.0, max_steps=0.0)


def test_act_quant(d: Dev, rng: np.random.Generator) -> None:
    tokens, n, clamp = 3, 4096, 16.0
    x = bf(rng, tokens, n, scale=6.0)
    x[0, 64:96] = 0.0  # an all-zero block
    x[1, 200] = 900.0  # saturates the block's scale
    act = r16(np.square(np.maximum(F32(clamp) * np.tanh(x / F32(clamp)), 0.0)).astype(F32))
    wants = {1: act, 2: act_quant(x), 3: act_quant(act)}
    for mode, want in wants.items():
        pout = d.zeros(tokens * n * 2)
        d.run("nemo_act_quant", -(-tokens * n // 32 // 128), 128, [d.put(x, BF16), pout, u32(n), f32(clamp), u32(mode), u32(tokens)])
        close_bf16(f"act_quant(mode={mode})", d.get(pout, tokens * n, BF16), want, min_exact=0.99)


def test_gdp(d: Dev, rng: np.random.Generator) -> None:
    """Chunks (one with padding) against a token-by-token reference: the decode-step kernel and the chunk kernels."""
    heads, kd, vd, nh, eps = 24, 128, 64, 3, 1e-5
    q_dim, k_dim, v_dim, gate_dim = heads * kd, heads * nh * kd, heads * nh * vd, heads * vd
    cdim = q_dim + k_dim + v_dim
    stride = cdim + gate_dim
    conv_w = bf(rng, cdim, 4, scale=0.5)
    state = np.zeros((3, cdim), dtype=F32)
    pstate, pw = d.put(state, BF16), d.put(conv_w, BF16)
    a_log, dt_bias = bf(rng, heads, scale=0.5), bf(rng, heads)
    onorm = bf(rng, gate_dim)
    h = np.zeros((heads, vd, kd), dtype=np.float64)
    ph, ph2 = d.zeros(heads * vd * kd * 4), d.zeros(heads * vd * kd * 4)
    for tokens, real in ((1, 1), (3, 3), (5, 4), (130, 129), (64, 1), (70, 66)):
        mixed = bf(rng, tokens, stride)  # [q | k | v | gate] rows, as the projection writes them
        db = bf(rng, tokens, heads * (1 + nh))
        pmixed, pcu = d.put(mixed, BF16), cu(d, real)
        pconv, pout = d.zeros(tokens * cdim * 2), d.zeros(tokens * gate_dim * 2)
        d.drv.launch(MOD, "nemo_gdp_conv", (-(-cdim // 256), -(-tokens // 64), 1), (256, 1, 1), [pmixed, pstate, pw, pconv, u32(cdim), u32(stride), pcu])
        if tokens > 64:
            d.run("nemo_gdp_conv_state", -(-cdim // 256), 256, [pmixed, pstate, u32(cdim), u32(stride), pcu])
        pgate = ctypes.c_void_p(pmixed.value + cdim * 2)
        pdb, palog, pbias, ponorm = d.put(db, BF16), d.put(a_log, BF16), d.put(dt_bias, BF16), d.put(onorm, BF16)
        d.run("nemo_gdp_recur", heads, vd * 8, [pconv, pdb, palog, pbias, ph, pgate, ponorm, pout, u32(heads), u32(kd), u32(vd), u32(nh), f32(eps), u32(stride), pcu])
        pprep, pout2 = d.zeros(tokens * heads * 32), d.zeros(tokens * gate_dim * 2)
        d.run("nemo_gdp_prep", -(-tokens * heads // 8), 256, [pconv, pdb, palog, pbias, pprep, u32(heads), u32(kd), u32(vd), u32(nh), pcu])
        d.run("nemo_gdp_scan", -(-heads * vd // 8), 64, [pconv, pprep, ph2, pgate, pout2, u32(heads), u32(kd), u32(vd), u32(nh), u32(stride), pcu])
        d.run("nemo_gdp_norm", -(-tokens * heads // 8), 256, [pout2, ponorm, u32(heads), u32(vd), f32(eps), pcu])
        convs, outs = [], []
        for t in range(real):
            window = np.concatenate([state, mixed[t, :cdim][None]], axis=0)
            conv = r16(silu(np.einsum("dk,kd->d", conv_w, window)))
            state = window[1:]
            convs.append(conv)
            q = conv[:q_dim].reshape(heads, kd).astype(np.float64)
            k = conv[q_dim : q_dim + k_dim].reshape(heads, nh, kd).astype(np.float64)
            v = conv[q_dim + k_dim :].reshape(heads, nh, vd).astype(np.float64)
            beta = sigmoid(db[t, heads:]).reshape(heads, nh)
            xg = db[t, :heads].astype(np.float64) + dt_bias
            g = -np.exp(a_log.astype(np.float64)) * np.log1p(np.exp(xg))
            for j in range(nh):
                kj = k[:, j] / np.sqrt((k[:, j] ** 2).sum(-1, keepdims=True) + 1e-6)
                if j == 0:
                    h = h * np.exp(g)[:, None, None]
                vv = (v[:, j] - np.einsum("hvk,hk->hv", h, kj)) * beta[:, j : j + 1]
                h = h + vv[:, :, None] * kj[:, None, :]
            qn = q / np.sqrt((q**2).sum(-1, keepdims=True) + 1e-6) * kd**-0.5
            o = r16(np.einsum("hvk,hk->hv", h, qn).astype(F32))
            o = r16(o * silu(mixed[t, cdim:].reshape(heads, vd)))
            var = np.mean(o.astype(np.float64) ** 2, axis=-1, keepdims=True)
            outs.append(r16(o * (1.0 / np.sqrt(var + eps)).astype(F32) * onorm.reshape(heads, vd)))
        tag = f"chunk of {real}"
        # Over a long chunk some of the many outputs nearly cancel and are a few more steps off.
        tol = {"min_exact": 0.9, "max_steps": 4.0} if real < 60 else {"min_exact": 0.995, "max_steps": 64.0}
        close_bf16(f"gdp_conv {tag}", d.get(pconv, tokens * cdim, BF16)[: real * cdim], np.stack(convs))
        close_bf16(f"gdp_conv state {tag}", d.get(pstate, 3 * cdim, BF16), state, min_exact=1.0, max_steps=0.0)
        close_bf16(f"gdp_recur {tag}", d.get(pout, tokens * gate_dim, BF16)[: real * gate_dim], np.stack(outs), **tol)
        close_f32(f"gdp_recur state {tag}", d.get(ph, heads * vd * kd, F32), h, tol=1e-4)
        close_bf16(f"gdp_scan {tag}", d.get(pout2, tokens * gate_dim, BF16)[: real * gate_dim], np.stack(outs), **tol)
        close_f32(f"gdp_scan state {tag}", d.get(ph2, heads * vd * kd, F32), h, tol=1e-4)


def attend(q: np.ndarray, keys: np.ndarray, vals: np.ndarray) -> np.ndarray:
    scores = (q.astype(np.float64) @ keys.astype(np.float64).T) * q.shape[-1] ** -0.5
    prob = np.exp(scores - scores.max(-1, keepdims=True))
    prob /= prob.sum(-1, keepdims=True)
    return r16((prob @ vals.astype(np.float64)).astype(F32))


def decode_attention(d: Dev, pq: ctypes.c_void_p, pk: ctypes.c_void_p, pv: ctypes.c_void_p, pos: int, max_ctx: int, stride: int, sel: np.ndarray | None, topk: int, suffix: str = "") -> np.ndarray:
    """One token through the three decode-step attention kernels (`suffix` "_8": over byte rows)."""
    ppos, pcu = d.put(np.array([pos], np.int32), np.int32), cu(d, 1)
    psel = d.put(sel if sel is not None else np.zeros(topk, np.int32), np.int32)
    pprob, pout = d.zeros(topk * 16 * 4), d.zeros(4096 * 2)
    d.run("nemo_dsa_score1" + suffix, -(-topk // 64), 256, [pq, pk, ppos, pprob, u32(max_ctx), u32(stride), pcu, psel, u32(topk)])
    d.run("nemo_dsa_soft1", 4, 512, [pprob, ppos, u32(max_ctx), pcu, u32(topk)])
    d.run("nemo_dsa_value1" + suffix, 8, 256, [pprob, pv, ppos, pout, u32(max_ctx), pcu, psel, u32(topk)])
    out = d.get(pout, 4096, BF16).reshape(16, 256)
    d.release(5)
    return out


def unbyte_rows(raw: np.ndarray, hd: int) -> np.ndarray:
    """Values of byte cache rows: E4M3 codes times 2^(exponent byte - 127) per 128."""
    rows = raw.reshape(-1, hd + 16)
    mag = np.where((rows[:, :hd] >> 3) & 15 != 0, (8 + (rows[:, :hd] & 7)) * 2.0 ** (((rows[:, :hd] >> 3) & 15).astype(np.int32) - 10), (rows[:, :hd] & 7) * 2.0**-9)
    val = np.where(rows[:, :hd] & 128 != 0, -mag, mag)
    scale = 2.0 ** (rows[:, hd : hd + hd // 128].astype(np.int32) - 127)
    scale[rows[:, hd : hd + hd // 128] == 0] = 0.0
    return (val * np.repeat(scale, 128, axis=1)).astype(F32)


def test_dsa(d: Dev, rng: np.random.Generator) -> None:
    """KV append and attention over chunks; every token sees the rows up to its own.
    The byte-row kernels must give the BF16 FP8 path's bits exactly."""
    heads, hd, max_ctx, total, chunk = 16, 256, 1024, 900, 150
    stride = heads * hd + 2 * hd
    for fp8 in (1, 0):
        pk, pv = d.zeros(max_ctx * hd * 2), d.zeros(max_ctx * hd * 2)
        pk8, pv8 = d.zeros(max_ctx * (hd + 16)), d.zeros(max_ctx * (hd + 16))
        psel = d.zeros(chunk * 2048 * 4)
        keys = np.zeros((total, hd), F32)
        vals = np.zeros((total, hd), F32)
        for start in range(0, total, chunk):
            qkv = bf(rng, chunk, stride, scale=3.0)
            real = chunk if start else chunk - 3
            if start == 300:  # zero rows, and rows whose scale is below the normal range
                qkv[5, heads * hd :] = 0.0
                qkv[6, heads * hd : heads * hd + hd] = r16((qkv[6, heads * hd : heads * hd + hd] * 2.0**-125).astype(F32))
                qkv[7, heads * hd + hd :] = r16((-qkv[7, heads * hd + hd :] * 2.0**-118).astype(F32))
            for t in range(chunk):
                keys[start + t] = kv_quant(qkv[t, heads * hd : heads * hd + hd]) if fp8 else qkv[t, heads * hd : heads * hd + hd]
                vals[start + t] = kv_quant(qkv[t, heads * hd + hd :]) if fp8 else qkv[t, heads * hd + hd :]
            pqkv, ppos, pcu = d.put(qkv, BF16), d.put(np.arange(start, start + chunk, dtype=np.int32), np.int32), cu(d, real)
            pout = d.zeros(chunk * heads * hd * 2)
            d.run("nemo_dsa_append", chunk, 32, [ctypes.c_void_p(pqkv.value + heads * hd * 2), pk, pv, ppos, u32(hd), u32(max_ctx), u32(fp8), u32(stride), pcu])
            d.run("nemo_dsa_chunk", chunk, 256, [pqkv, pk, pv, ppos, pout, u32(max_ctx), u32(stride), pcu, psel, u32(2048)])
            got = d.get(pout, chunk * heads * hd, BF16).reshape(chunk, heads, hd)
            if fp8:
                pout8 = d.zeros(chunk * heads * hd * 2)
                d.run("nemo_dsa_append8", chunk, 32, [ctypes.c_void_p(pqkv.value + heads * hd * 2), pk8, pv8, ppos, u32(hd), u32(max_ctx), u32(stride), pcu])
                d.run("nemo_dsa_chunk8", chunk, 256, [pqkv, pk8, pv8, ppos, pout8, u32(max_ctx), u32(stride), pcu, psel, u32(2048)])
                same = d.get(pout8, chunk * heads * hd, np.uint16).tobytes() == d.get(pout, chunk * heads * hd, np.uint16).tobytes()
                assert same, f"dsa_chunk8 differs from dsa_chunk at chunk {start}"
                for t in (0, real // 2, real - 1):
                    a = decode_attention(d, ctypes.c_void_p(pqkv.value + t * stride * 2), pk, pv, start + t, max_ctx, stride, None, 2048)
                    b = decode_attention(d, ctypes.c_void_p(pqkv.value + t * stride * 2), pk8, pv8, start + t, max_ctx, stride, None, 2048, "_8")
                    assert a.view(np.uint32).tobytes() == b.view(np.uint32).tobytes(), f"dsa_score1_8/value1_8 differ at {start + t}"
                d.release(1)
            if start in (0, 450, 750):
                for t in (0, 1, real - 1):
                    n = start + t + 1
                    want = attend(qkv[t, : heads * hd].reshape(heads, hd), keys[:n], vals[:n])
                    close_bf16(f"dsa_chunk(fp8_kv={fp8}, pos={n - 1})", got[t], want, min_exact=0.9, max_steps=4.0)
                    one = decode_attention(d, ctypes.c_void_p(pqkv.value + t * stride * 2), pk, pv, n - 1, max_ctx, stride, None, 2048)
                    close_bf16(f"dsa_score/soft/value(fp8_kv={fp8}, pos={n - 1})", one, want, min_exact=0.9, max_steps=4.0)
            if start == 0:
                # the three padding rows of the first chunk wrote nothing; the reference keeps zeros there
                assert not d.get(pk, total * hd, BF16)[real * hd : chunk * hd].any(), "padding rows were appended"
                keys[real:chunk], vals[real:chunk] = 0.0, 0.0
            d.release(4)
        close_bf16(f"dsa_append(fp8_kv={fp8}) keys", d.get(pk, total * hd, BF16), keys, min_exact=1.0, max_steps=0.0)
        if fp8:
            for name, p16, p8 in (("keys", pk, pk8), ("values", pv, pv8)):
                raw = d.get(p8, total * (hd + 16), np.uint8)
                want = d.get(p16, total * hd, np.uint16).reshape(total, hd)
                got16 = (unbyte_rows(raw, hd).view(np.uint32) >> 16).astype(np.uint16)
                assert np.array_equal(got16, want), f"dsa_append8 {name}: {int((got16 != want).sum())} values differ"
            print("  dsa byte rows: append, chunk, score1/value1 bit-identical to the BF16 rows")


def layernorm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float) -> np.ndarray:
    v = x.astype(np.float64)
    mean = v.mean(-1, keepdims=True)
    var = ((v - mean) ** 2).mean(-1, keepdims=True)
    return r16(((v - mean) / np.sqrt(var + eps) * weight + bias).astype(F32))


def test_index(d: Dev, rng: np.random.Generator) -> None:
    """Sparse-attention index: keys, scores, top-k selection, and attention over the selection."""
    heads, hd, max_ctx, topk, eps, dim = 4, 128, 512, 24, 1e-6, 3072
    qheads, qhd = 16, 256
    x = bf(rng, 3, dim)
    wb = bf(rng, 2 * dim)
    pout = d.zeros(3 * dim * 2)
    d.run("nemo_layernorm", 3, 1024, [d.put(x, BF16), d.put(wb, BF16), pout, u32(dim), f32(eps)])
    close_bf16("layernorm", d.get(pout, 3 * dim, BF16), layernorm(x, wb[:dim], wb[dim:], eps))

    stride, chunk, total = hd + heads, 40, 120
    norm_wb = bf(rng, 2 * hd)
    pic = d.zeros(max_ctx * (hd + 16))  # byte rows: codes, exponent, padding
    pk, pv = d.put(bf(rng, max_ctx, qhd, scale=2.0), BF16), d.put(bf(rng, max_ctx, qhd, scale=2.0), BF16)
    kcache = d.get(pk, max_ctx * qhd, BF16).reshape(max_ctx, qhd)
    vcache = d.get(pv, max_ctx * qhd, BF16).reshape(max_ctx, qhd)
    index = np.zeros((total, hd), F32)
    for start in range(0, total, chunk):
        kw = bf(rng, chunk, stride, scale=2.0)
        q = bf(rng, chunk, heads * hd, scale=2.0)
        if start == 40:
            q[5] = 0.0  # every score equal: the earliest rows must win
        pos = np.arange(start, start + chunk, dtype=np.int32)
        pkw, pq, ppos, pcu = d.put(kw, BF16), d.put(q, BF16), d.put(pos, np.int32), cu(d, chunk)
        pscore, psel = d.zeros(chunk * max_ctx * 4), d.zeros(chunk * topk * 4)
        d.run("nemo_idx_append", chunk, hd, [pkw, d.put(norm_wb, BF16), pic, ppos, u32(hd), u32(max_ctx), u32(stride), f32(eps), pcu])
        index[start : start + chunk] = kv_quant(layernorm(kw[:, :hd], norm_wb[:hd], norm_wb[hd:], eps))
        d.drv.launch(MOD, "nemo_idx_score", (-(-max_ctx // 256), chunk, 1), (256, 1, 1), [pq, pkw, pic, ppos, pscore, u32(heads), u32(hd), u32(topk), u32(max_ctx), u32(stride), pcu, u32(0)])
        d.run("nemo_idx_select", chunk, 1024, [pscore, ppos, psel, u32(topk), u32(max_ctx), pcu, u32(0)])
        # The same in two passes over the chunk's tokens, sharing one score buffer.
        half, psel2 = chunk // 2, d.zeros(chunk * topk * 4)
        pscore2 = d.zeros(half * max_ctx * 4)
        for first in (0, half):
            d.drv.launch(MOD, "nemo_idx_score", (-(-max_ctx // 256), half, 1), (256, 1, 1), [pq, pkw, pic, ppos, pscore2, u32(heads), u32(hd), u32(topk), u32(max_ctx), u32(stride), pcu, u32(first)])
            d.run("nemo_idx_select", half, 1024, [pscore2, ppos, psel2, u32(topk), u32(max_ctx), pcu, u32(first)])
        assert d.get(psel2, chunk * topk, np.int32).tolist() == d.get(psel, chunk * topk, np.int32).tolist(), "selection differs by pass size"
        d.release(2)
        # Prompt chunks: the scores on the tensor cores (16 tokens a block), and the selection from them.
        pscore3, psel3 = d.zeros(chunk * max_ctx * 4), d.zeros(chunk * topk * 4)
        d.drv.launch(MOD, "nemo_idx_score_tc", (-(-max_ctx // 128), -(-chunk // 16), 1), (128, 1, 1), [pq, pkw, pic, ppos, pscore3, u32(heads), u32(hd), u32(topk), u32(max_ctx), u32(stride), pcu, u32(0)])
        d.run("nemo_idx_select", chunk, 1024, [pscore3, ppos, psel3, u32(topk), u32(max_ctx), pcu, u32(0)])
        tc_score = d.get(pscore3, chunk * max_ctx, F32).reshape(chunk, max_ctx)
        tc_sel = d.get(psel3, chunk * topk, np.int32).reshape(chunk, topk)
        d.release(2)
        qq = bf(rng, chunk, qheads * qhd)
        pattn = d.zeros(chunk * qheads * qhd * 2)
        pqq = d.put(qq, BF16)
        d.run("nemo_dsa_chunk", chunk, 256, [pqq, pk, pv, ppos, pattn, u32(max_ctx), u32(qheads * qhd), pcu, psel, u32(topk)])
        got_score = d.get(pscore, chunk * max_ctx, F32).reshape(chunk, max_ctx)
        got_sel = d.get(psel, chunk * topk, np.int32).reshape(chunk, topk)
        got_attn = d.get(pattn, chunk * qheads * qhd, BF16).reshape(chunk, qheads, qhd)
        worst, worst_tc, checked = 0.0, 0.0, 0
        for t in range(chunk):
            n = start + t + 1
            if n <= topk:
                continue
            qd = kv_quant(q[t].reshape(heads, hd)).astype(np.float64)
            w = kw[t, hd:].astype(np.float64) * (heads * hd) ** -0.5
            want = (w[:, None] * np.maximum(qd @ index[:n].astype(np.float64).T, 0.0)).sum(0)
            worst = max(worst, float(np.abs(got_score[t, :n] - want).max() / (np.abs(want).max() + 1e-30)))
            worst_tc = max(worst_tc, float(np.abs(tc_score[t, :n] - want).max() / (np.abs(want).max() + 1e-30)))
            best_tc = np.sort(np.lexsort((np.arange(n), -tc_score[t, :n]))[:topk])
            assert tc_sel[t].tolist() == best_tc.tolist(), (start, t, "tensor-core selection")
            # Selection is checked against the kernel's own scores: exact, ties to the earliest rows.
            best = np.sort(np.lexsort((np.arange(n), -got_score[t, :n]))[:topk])
            assert got_sel[t].tolist() == best.tolist(), (start, t, got_sel[t].tolist(), best.tolist())
            checked += 1
            if t in (0, chunk - 1) or (start == 40 and t == 5):
                want_attn = attend(qq[t].reshape(qheads, qhd), kcache[best], vcache[best])
                close_bf16(f"dsa_chunk over selection (pos={n - 1})", got_attn[t], want_attn, min_exact=0.9, max_steps=4.0)
                one = decode_attention(d, ctypes.c_void_p(pqq.value + t * qheads * qhd * 2), pk, pv, n - 1, max_ctx, qheads * qhd, got_sel[t], topk)
                close_bf16(f"dsa_score/soft/value over selection (pos={n - 1})", one, want_attn, min_exact=0.9, max_steps=4.0)
        if start == 40:
            assert got_sel[5].tolist() == list(range(topk)), got_sel[5].tolist()
        ok = worst <= 2e-5 and worst_tc <= 2e-5
        print(f"  idx_score/idx_select chunk at {start}: {checked} tokens, score max rel err {worst:.2e} (tensor cores {worst_tc:.2e}), selections exact {'PASS' if ok else 'FAIL'}")
        assert ok
        d.release(8)
    close_bf16("idx_append keys", unbyte_rows(d.get(pic, total * (hd + 16), np.uint8), hd), index, min_exact=0.99, max_steps=1.0)


def cache_model(state: dict, layer: int, ids: np.ndarray, slots: np.ndarray, n_exp: int, num_slots: int, promote_max: int, decay: float, margin: float) -> list[tuple[int, int]]:
    """NumPy model of nemo_moe_cache for one layer and step; returns the (expert, slot) promotions."""
    freq, owner, cmap = state["freq"], state["owner"], state["map"]
    chosen = ids[ids >= 0]
    cnt = np.bincount(chosen, minlength=n_exp)
    freq[layer] = (freq[layer].astype(np.float64) * float(F32(decay)) + cnt).astype(F32)  # one fused multiply-add
    missed = sorted({int(e) for e, s in zip(ids.ravel(), slots.ravel()) if e >= 0 and s < 0}, key=lambda e: (-float(freq[layer, e]), e))
    busy = {int(s) for s in slots.ravel() if s >= 0}
    score = [(-1.0 if owner[s] == 0 else float(freq.ravel()[owner[s] - 1]), s) for s in range(num_slots) if s not in busy]
    out = []
    for e, (v, slot) in zip(missed[:promote_max], sorted(score)[:promote_max]):
        if owner[slot] != 0 and not (freq[layer, e] > F32(v) + F32(margin)):
            continue
        if owner[slot] != 0:
            cmap.ravel()[owner[slot] - 1] = 0
        owner[slot] = layer * n_exp + e + 1
        cmap[layer, e] = slot + 1
        out.append((e, slot))
    return out


def test_moe(d: Dev, rng: np.random.Generator) -> None:
    n_exp, top_k, latent, scale, stride = 512, 10, 768, 3.16, 16
    tokens, real = 3, 2  # the last token is padding
    logits = (rng.standard_normal((tokens, n_exp)) * 2).astype(F32)
    logits[0, 17] = logits[0, 400] = 9.0  # a tie among the chosen: the lower index ranks first
    bias = (rng.standard_normal(n_exp) * 0.05).astype(F32)
    bias[17] = bias[400]
    lat = bf(rng, tokens, latent)
    want_id = np.full((tokens, stride), -1, np.int32)
    want_w = np.zeros((tokens, stride))
    for t in range(real):
        score = sigmoid(logits[t].astype(np.float64))
        top = np.argsort(-(score.astype(F32) + bias), kind="stable")[:top_k]
        want_id[t, :top_k] = top
        want_w[t, :top_k] = score[top] / score[top].sum() * scale
    cmap = np.zeros(n_exp, np.int32)
    cached = want_id[0, [0, 3, 4]].tolist() + want_id[1, [9]].tolist()
    for i, e in enumerate(cached):
        cmap[e] = 40 + i + 1
    want_slot = np.where(want_id >= 0, cmap[np.maximum(want_id, 0)] - 1, -1).astype(np.int32)
    want_mb = np.where(want_slot >= 0, -1, want_id).astype(np.int32)
    pid, pslot, pw = d.zeros(tokens * stride * 4), d.zeros(tokens * stride * 4), d.zeros(tokens * stride * 4)
    px, pids = d.zeros(tokens * latent * 4), d.put(np.full((tokens, stride), 77, np.int32), np.int32)
    d.run("nemo_moe_route_dec", tokens, 512, [d.put(logits, F32), d.put(bias, F32), d.put(lat, BF16), d.put(cmap, np.int32), pid, pslot, pw, px, pids, u32(n_exp), u32(top_k), u32(latent), f32(scale), u32(stride), cu(d, real)])
    got = [d.get(q, tokens * stride, np.int32).reshape(tokens, stride) for q in (pid, pslot, pids)]
    ok = got[0].tolist() == want_id.tolist() and got[1].tolist() == want_slot.tolist() and got[2].tolist() == want_mb.tolist()
    print(f"  moe_route_dec ids, cache slots, mailbox ids, padding: {'PASS' if ok else 'FAIL'}")
    assert ok
    close_f32("moe_route_dec weights", d.get(pw, tokens * stride, F32).reshape(tokens, stride), want_w)
    close_f32("moe_route_dec latent", d.get(px, real * latent, F32), lat[:real], tol=0.0)

    y = (rng.standard_normal((3, latent)) * 40).astype(F32)
    weight = bf(rng, latent)
    pout = d.zeros(3 * latent * 2)
    d.run("nemo_rms_f32", 3, 256, [d.put(y, F32), d.put(weight, BF16), pout, u32(latent), f32(1e-5)])
    close_bf16("rms_f32", d.get(pout, 3 * latent, BF16), np.stack([rms(y[t], weight, 1e-5) for t in range(3)]))

    # The output of each pair comes from the GPU if it has a slot, from the CPU otherwise.
    ygpu = rng.standard_normal((tokens, top_k, latent)).astype(F32)
    ycpu = rng.standard_normal((tokens, top_k, latent)).astype(F32)
    psum = d.zeros(tokens * latent * 4)
    d.run("nemo_exp_sum_mix", -(-tokens * latent // 256), 256, [d.put(ygpu, F32), d.put(ycpu, F32), pid, pslot, pw, psum, u32(latent), u32(top_k), u32(stride), u32(tokens)])
    w32 = d.get(pw, tokens * stride, F32).reshape(tokens, stride)
    want_sum = np.zeros((tokens, latent))
    for t in range(real):
        for j in range(top_k):
            want_sum[t] += float(w32[t, j]) * (ygpu if want_slot[t, j] >= 0 else ycpu)[t, j]
    got_sum = d.get(psum, tokens * latent, F32).reshape(tokens, latent)
    close_f32("exp_sum_mix", got_sum, want_sum, tol=2e-5)
    assert not got_sum[real:].any(), "the padding token produced output"


def test_cache(d: Dev, rng: np.random.Generator) -> None:
    """The cache bookkeeping over many steps against a NumPy model, the doorbell, promotion copies and release."""
    n_exp, top_k, stride, layers, num_slots, promote_max = 512, 10, 16, 3, 40, 2
    decay, margin = 0.5 ** (1 / 8), 1.0
    state = {"freq": np.zeros((layers, n_exp), F32), "owner": np.zeros(num_slots, np.int32), "map": np.zeros((layers, n_exp), np.int32)}
    pmap, pown, pfreq = d.zeros(layers * n_exp * 4), d.zeros(num_slots * 4), d.zeros(layers * n_exp * 4)
    prank = d.zeros(n_exp * 4)
    d.run("nemo_lex_lut", n_exp // 256, 256, [prank, u32(n_exp)])
    rank = np.argsort(np.array(sorted(range(n_exp), key=str)))
    preq = d.zeros(promote_max * 8)
    pdone, pready = d.zeros(8), d.zeros(8)
    hot = [rng.choice(n_exp, size=40, replace=False) for _ in range(layers)]
    promoted = rings = moved = 0
    for step in range(120):
        tokens = 1 + step % 2
        for layer in range(layers):
            ids = np.full((tokens, stride), -1, np.int32)
            for t in range(tokens):
                pool = hot[layer] if rng.random() < 0.8 else np.arange(n_exp)
                ids[t, :top_k] = rng.choice(pool, size=top_k, replace=False)
            slots = np.where(ids >= 0, state["map"][layer][np.maximum(ids, 0)] - 1, -1).astype(np.int32)
            d.drv.copy_htod(pdone.value, np.array([7], np.uint64).tobytes())
            d.drv.copy_htod(pready.value, np.array([0], np.uint64).tobytes())
            pslot, pmb = d.put(slots, np.int32), d.put(np.where(slots < 0, ids, -1), np.int32)
            d.run("nemo_moe_cache", 1, 512, [d.put(ids, np.int32), pslot, pmb, prank, pmap, pown, pfreq, preq, pdone, pready, u32(layer), u32(n_exp), u32(stride), u32(num_slots), u32(promote_max), f32(decay), f32(margin), u32(tokens)])
            got_slot, got_mb = (d.get(p, tokens * stride, np.int32).reshape(tokens, stride) for p in (pslot, pmb))
            d.release(3)
            before = slots.copy()
            want = cache_model(state, layer, ids, slots, n_exp, num_slots, promote_max, decay, margin)
            for e, slot in want:  # the promoted experts' pairs are the GPU's from this step on
                slots[ids == e] = slot
            assert (got_slot == slots).all() and (got_mb == np.where((ids >= 0) & (slots < 0), ids, -1)).all(), f"pairs at step {step}"
            moved += int((slots != before).sum())
            missing = bool(((ids >= 0) & (slots < 0)).any())
            done, ready = int(d.get(pdone, 1, np.uint64)[0]), int(d.get(pready, 1, np.uint64)[0])
            assert (done, ready) == ((0, (layer + 1) << 48) if missing else (1, 0)), f"doorbell at step {step}: done {done}, ready {ready:#x}"
            rings += missing
            req = d.get(preq, promote_max * 2, np.int32).reshape(promote_max, 2)
            got = [(int(r), int(s)) for r, s in req if r >= 0]
            assert got == [(int(rank[e]), s) for e, s in want], f"promotions at step {step} layer {layer}: {got} vs {want}"
            promoted += len(got)
        for name, ptr, dt in (("map", pmap, np.int32), ("owner", pown, np.int32), ("freq", pfreq, F32)):
            assert d.get(ptr, state[name].size, dt).tobytes() == state[name].tobytes(), f"cache table `{name}` differs at step {step}"
    full = int((state["owner"] != 0).sum())
    ok = promoted > num_slots and full == num_slots and rings > 0 and moved >= promoted
    print(f"  moe_cache: tables match the model over 120 steps ({promoted} promotions, {full}/{num_slots} slots used, {rings} worker calls) {'PASS' if ok else 'FAIL'}")
    assert ok
    # A step whose pairs are all cached marks the layer done without ringing the worker.
    held = np.flatnonzero(state["map"][0])[:top_k]
    ids = np.full((1, stride), -1, np.int32)
    ids[0, : len(held)] = held
    slots = np.where(ids >= 0, state["map"][0][np.maximum(ids, 0)] - 1, -1).astype(np.int32)
    d.drv.copy_htod(pdone.value, np.array([0], np.uint64).tobytes())
    d.drv.copy_htod(pready.value, np.array([0], np.uint64).tobytes())
    d.run("nemo_moe_cache", 1, 512, [d.put(ids, np.int32), d.put(slots, np.int32), d.put(np.full((1, stride), -1), np.int32), prank, pmap, pown, pfreq, preq, pdone, pready, u32(0), u32(n_exp), u32(stride), u32(num_slots), u32(promote_max), f32(decay), f32(margin), u32(1)])
    cache_model(state, 0, ids, slots, n_exp, num_slots, promote_max, decay, margin)
    ok = len(held) >= 3 and int(d.get(pdone, 1, np.uint64)[0]) == 1 and int(d.get(pready, 1, np.uint64)[0]) == 0
    print(f"  moe_cache: all pairs cached, worker not rung {'PASS' if ok else 'FAIL'}")
    assert ok

    # Promotion copies exactly the requested records into their slots.
    rec, n_rec = 4096 + 48, 9
    table = rng.integers(0, 256, size=(n_rec, rec), dtype=np.uint8)
    parts = [d.put(np.full((n, rec), 0xAA, np.uint8), np.uint8) for n in (6, 512, 512)]  # 6 base slots, then 2 x 512
    req = np.array([[7, 4], [-1, -1], [2, 0], [3, 6 + 2], [8, 6 + 512 + 1]], np.int32)
    ptable = [d.put(table[:5], np.uint8), d.put(table[5:], np.uint8)]
    d.drv.launch(MOD, "nemo_exp_promote", (1, 5, 1), (256, 1, 1), [*ptable, *parts, d.put(req, np.int32), u32(5), u32(rec), u32(6)])
    pool = np.concatenate([d.get(p, 6 * rec, np.uint8).reshape(6, rec) for p in parts])
    want = np.full((18, rec), 0xAA, np.uint8)
    want[[4, 0, 6 + 2, 12 + 1]] = table[[7, 2, 3, 8]]
    ok = (pool == want).all()
    print(f"  exp_promote (split buffers, pool parts, only requested slots): {'PASS' if ok else 'FAIL'}")
    assert ok

    # Releasing the tail forgets what was cached there and nothing else.
    first = 25
    d.run("nemo_cache_release", 1, 256, [pmap, pown, u32(first), u32(num_slots)])
    for slot in range(first, num_slots):
        state["map"].ravel()[state["owner"][slot] - 1] = 0
        state["owner"][slot] = 0
    ok = d.get(pmap, layers * n_exp, np.int32).tobytes() == state["map"].tobytes() and d.get(pown, num_slots, np.int32).tobytes() == state["owner"].tobytes()
    print(f"  cache_release: {'PASS' if ok else 'FAIL'}")
    assert ok and int((state["map"] != 0).sum()) == first

    # A prompt's use counts, then the refill of the released slots: the most used uncached records.
    need = np.zeros(n_exp, np.uint32)
    need[rng.choice(n_exp, 60, replace=False)] = rng.integers(1, 5 << 20, 60)
    need[rank[[5, 9, 11]]] = 7 << 20  # equal counts: the lowest (layer, expert) first
    n_real = 37
    pcu = cu(d, n_real)
    off = 1 * n_exp * 4  # layer 1
    d.run("nemo_moe_count", 2, 256, [d.put(need, np.uint32), prank, ctypes.c_void_p(pfreq.value + off), u32(n_exp), f32(decay), pcu])
    state["freq"][1] = state["freq"][1] * F32(decay) ** n_real + need[rank] * F32(2.0**-20)
    got_freq = d.get(pfreq, layers * n_exp, F32)
    close_f32("moe_count", got_freq, state["freq"], tol=1e-6)
    for room, label in ((num_slots - first, "a partial"), (2000, "a larger")):
        total = first + room
        before = state["map"].copy()
        pmap2 = d.put(before, np.int32)
        pown2 = d.put(np.concatenate([state["owner"][:first], np.zeros(room, np.int32)]), np.int32)
        preq2 = d.zeros(room * 16)
        args = [pfreq, prank, pmap2, pown2, preq2, u32(layers * n_exp), u32(n_exp), u32(first), u32(total)]
        d.run("nemo_cache_refill", 1, 1024, [*args, u32(n_real), pcu])
        assert (d.get(preq2, room * 4, np.int32).reshape(-1, 4)[:, 0] == -1).all(), "a full chunk must not refill"
        d.run("nemo_cache_refill", 1, 1024, [*args, u32(n_real + 1), pcu])
        key = np.where(before.ravel() == 0, got_freq, 0.0)
        best = np.sort(np.lexsort((np.arange(key.size), -key))[:room])
        best = best[key[best] > 0]
        want = np.array([[e // n_exp, rank[e % n_exp], first + i] for i, e in enumerate(best)], np.int32)
        got = d.get(preq2, room * 4, np.int32).reshape(-1, 4)
        gmap, gown = d.get(pmap2, layers * n_exp, np.int32), d.get(pown2, total, np.int32)
        ok = got[: len(want), :3].tolist() == want.tolist() and (got[len(want) :, 0] == -1).all()
        ok &= all(gmap[e] == first + i + 1 and gown[first + i] == e + 1 for i, e in enumerate(best)) and int((gmap != 0).sum()) == first + len(best)
        print(f"  cache_refill of {label} tail ({len(best)} of {room} slots): {'PASS' if ok else 'FAIL'}")
        assert ok

    # The copy behind it: four layers, the second and the last split over two host buffers.
    host = [rng.integers(0, 256, size=(n, rec), dtype=np.uint8) for n in (9, 4, 5, 9, 2, 7)]
    phost = [d.put(h, np.uint8).value for h in host]
    parts = [d.put(np.full((6, rec), 0xAA, np.uint8), np.uint8) for _ in range(3)]
    req = np.array([[0, 8, 1, 0], [1, 3, 6, 0], [1, 4, 7, 0], [-1, 0, 2, 0], [2, 0, 6 + 512, 0], [3, 1, 3, 0], [3, 2, 4, 0]], np.int32)

    class HostRecords(ctypes.Structure):
        _fields_ = [("bufs", ctypes.c_uint64 * 32), ("parts", ctypes.c_uint64 * 3), ("req", ctypes.c_uint64), ("nums", ctypes.c_uint32 * 6)]

    arg = HostRecords((ctypes.c_uint64 * 32)(*phost), (ctypes.c_uint64 * 3)(*(p.value for p in parts)), d.put(req, np.int32).value, (ctypes.c_uint32 * 6)(1, 3, 4, 2, rec, 6))
    d.drv.launch(MOD, "nemo_cache_fill", (-(-rec // (16 * 256)), len(req), 1), (256, 1, 1), [arg])
    pool = np.stack([d.get(p, 6 * rec, np.uint8).reshape(6, rec) for p in parts])
    want = np.full((3, 6, rec), 0xAA, np.uint8)
    want[0, 1], want[1, 0], want[1, 1], want[2, 0] = host[0][8], host[1][3], host[2][0], host[3][0]
    want[0, 3], want[0, 4] = host[4][1], host[5][0]
    ok = (pool == want).all()
    print(f"  cache_fill (layers, two split layers, pool parts): {'PASS' if ok else 'FAIL'}")
    assert ok


def test_q8(d: Dev, rng: np.random.Generator) -> None:
    """Products and BF16 unpacking of weights stored one byte a value, against scripts/quantise_dense.py."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import quantise_dense as q8

    for kind in ("e4m3", "int8"):
        flag = 1 if kind == "int8" else 0
        for n, k in ((37, 768), (16, 3072), (9, 4096), (8, 96), (11, 8192), (9, 6144), (10, 12288)):
            codes = rng.integers(0, 256, size=(n, k), dtype=np.uint8)
            if kind == "e4m3":
                codes[(codes & 0x7F) == 0x7F] = 0  # NaN codes do not occur
            exps = rng.integers(112, 124, size=(n, k // 32), dtype=np.uint8)
            exps[0, 0] = 0  # a zero block
            w = q8.decode(codes, exps, kind).astype(np.float64)
            x = bf(rng, k)
            want = w @ x.astype(np.float64)
            pc, pe, px = d.put(codes, np.uint8), d.put(exps, np.uint8), d.put(x, BF16)
            py = d.zeros(n * 4)
            one = cu(d, 1)
            d.run("nemo_q8_gemm", -(-n // 8), 256, [pc, pe, px, py, u32(n), u32(k), u32(flag | 2), one, u32(1)])
            single = d.get(py, n, F32)
            close_f32(f"q8_gemm {kind} [{n}, {k}] f32", single, want, tol=2e-5)
            d.run("nemo_q8_gemm", -(-n // 8), 256, [pc, pe, px, py, u32(n), u32(k), u32(flag), one, u32(1)])
            close_bf16(f"q8_gemm {kind} [{n}, {k}] bf16", d.get(py, n, BF16), r16(want.astype(F32)))
            # A row's bits must not depend on how many rows go with it: a speculative step
            # has to choose the tokens that single steps would.
            for rows in (2, 3, 4):
                xs = np.stack([bf(rng, k) for _ in range(rows - 1)] + [x])
                pys = d.put(np.full((4, n), 7.0, F32), F32)
                d.run("nemo_q8_gemm", -(-n // 8), 256, [pc, pe, d.put(xs, BF16), pys, u32(n), u32(k), u32(flag | 2), cu(d, rows), u32(4)])
                ys = d.get(pys, 4 * n, F32).reshape(4, n)
                assert ys[rows - 1].tobytes() == single.tobytes(), f"{kind} [{n}, {k}]: a row of {rows} differs from the row alone"
                assert (ys[rows:] == 7.0).all(), "wrote behind the last row"
                d.release(3)
            print(f"  q8_gemm {kind} [{n}, {k}]: 2, 3 and 4 rows give the bits of one: PASS")
            pout = d.zeros(n * k * 2)
            words = n * k // 8
            d.run("nemo_q8_unpack", -(-words // 256), 256, [pc, pe, pout, u32(words), u32(flag)])
            got = d.get(pout, n * k, BF16).astype(np.float64).reshape(n, k)
            ok = np.array_equal(got, w)
            print(f"  q8_unpack {kind} [{n}, {k}] is the exact BF16 form: {'PASS' if ok else 'FAIL'}")
            assert ok
            d.release(6)


def test_keep_rollback(d: Dev, rng: np.random.Generator) -> None:
    """A step of 4 tokens with some taken back leaves the bits of the tokens kept, fed one at a time."""
    heads, kd, vd, nh, eps, rows = 24, 128, 64, 3, 1e-5, 4
    gate_dim, cdim = heads * vd, heads * kd + heads * nh * (kd + vd)
    stride, hsize = cdim + gate_dim, heads * vd * kd
    mixed, db = bf(rng, rows, stride), bf(rng, rows, heads * (1 + nh))
    weights = [d.put(bf(rng, cdim, 4, scale=0.5), BF16), d.put(bf(rng, heads, scale=0.5), BF16), d.put(bf(rng, heads), BF16), d.put(bf(rng, gate_dim), BF16)]
    pw, palog, pbias, ponorm = weights
    state0, h0 = bf(rng, 3, cdim), rng.standard_normal(hsize).astype(F32)
    tail = [u32(heads), u32(kd), u32(vd), u32(nh), f32(eps), u32(stride)]

    def step(pstate: ctypes.c_void_p, ph: ctypes.c_void_p, at: int, n: int, keep: tuple | None) -> np.ndarray:
        pm, pdb, pc, pout, pcu = d.put(mixed[at : at + n], BF16), d.put(db[at : at + n], BF16), d.zeros(n * cdim * 2), d.zeros(n * gate_dim * 2), cu(d, n)
        pgate, sfx = ctypes.c_void_p(pm.value + cdim * 2), "_keep" if keep else ""
        d.drv.launch(MOD, "nemo_gdp_conv" + sfx, (-(-cdim // 256), 1, 1), (256, 1, 1), [pm, pstate, pw, pc, *([keep[0]] if keep else []), u32(cdim), u32(stride), pcu])
        d.run("nemo_gdp_recur" + sfx, heads, vd * 8, [pc, pdb, palog, pbias, ph, *([keep[1]] if keep else []), pgate, ponorm, pout, *tail, pcu])
        out = d.get(pout, n * gate_dim, BF16)
        d.release(5)
        return out

    ps, ph = d.put(state0, BF16), d.put(h0, F32)
    alone = [(state0.tobytes(), h0.tobytes())]
    outs = []
    for t in range(rows):
        outs.append(step(ps, ph, t, 1, None))
        alone.append((d.get(ps, 3 * cdim, BF16).tobytes(), d.get(ph, hsize, F32).tobytes()))
    for n in range(1, rows + 1):
        for taken in range(1, n + 1):
            ps, ph = d.put(state0, BF16), d.put(h0, F32)
            kc, kh = d.zeros((rows + 2) * cdim * 2), d.zeros(rows * hsize * 4)
            out = step(ps, ph, 0, n, (kc, kh))
            real, acc = cu(d, n), cu(d, taken)
            words = cdim * 2 // 16
            d.run("nemo_spec_rollback", -(-3 * words // 256), 256, [ps, kc, u32(1), u32(3), u32(words), u32(rows + 2), ctypes.c_int32(0), real, acc])
            hwords = hsize * 4 // 16
            d.run("nemo_spec_rollback", -(-hwords // 256), 256, [ph, kh, u32(1), u32(1), u32(hwords), u32(rows - 1), ctypes.c_int32(-1), real, acc])
            got = (d.get(ps, 3 * cdim, BF16).tobytes(), d.get(ph, hsize, F32).tobytes())
            assert out.tobytes() == np.concatenate(outs[:n]).tobytes(), f"{n} tokens: outputs"
            assert got[0] == alone[taken][0], f"{taken} of {n} tokens kept: conv state"
            assert got[1] == alone[taken][1], f"{taken} of {n} tokens kept: recurrent state"
            d.release(6)
    print("  gdp_*_keep, spec_rollback: every (tokens, kept) pair up to 4 gives the bits of single steps: PASS")


def test_spec(d: Dev, rng: np.random.Generator) -> None:
    """Guessing, checking and the MTP layer's input."""
    # Start of a step.
    pids, preal, pdraft = d.put(np.full(4, 9, np.int64), np.int64), d.zeros(8), d.zeros(8)
    d.run("nemo_spec_begin", 1, 32, [d.put(np.array([77, 5, 5, 5], np.int64), np.int64), pids, preal, pdraft, u32(4)])
    assert d.get(pids, 4, np.int64).tolist() == [77, 0, 0, 0]
    assert d.get(preal, 2, np.int32).tolist() == [0, 1] and d.get(pdraft, 2, np.int32).tolist() == [0, 1]

    # Guesses: joined probability against the two bounds; a stopped chain stays stopped.
    n, pprob = 5000, d.zeros(4)
    logits = rng.standard_normal(n).astype(F32)
    logits[[4321, 1234]] = 9.0  # a tie: the lowest id
    p = np.exp(logits.astype(np.float64) - 9.0)
    p = 1.0 / p.sum()
    pl = d.put(logits, F32)
    for join, nxt, want in ((p * 0.99, p * 0.99, (1234, 2, 1)), (p * 0.99, p * 1.01, (1234, 2, 0)), (p * 1.01, p * 1.01, (0, 1, 0))):
        d.run("nemo_spec_begin", 1, 32, [d.put(np.array([77], np.int64), np.int64), pids, preal, pdraft, u32(4)])
        d.run("nemo_spec_guess", 1, 1024, [pl, u32(n), u32(1), pids, preal, pdraft, pprob, f32(join), f32(nxt)])
        got = (int(d.get(pids, 4, np.int64)[1]), int(d.get(preal, 2, np.int32)[1]), int(d.get(pdraft, 2, np.int32)[1]))
        assert got == want, (got, want)
        assert abs(float(d.get(pprob, 1, F32)[0]) - p) < 1e-5
        d.run("nemo_spec_guess", 1, 1024, [pl, u32(n), u32(2), pids, preal, pdraft, pprob, f32(p * p * 0.99), f32(1.0)])
        assert int(d.get(preal, 2, np.int32)[1]) == (3 if want[2] else want[1])
    print("  spec_begin, spec_guess: PASS")

    # The trunk's choices and how many tokens stand.
    vocab, rows, eos = 16384, 4, 2
    cases = [([5, 6, 7], 4, 4), ([5, 6, 7], 3, 3), ([5, 9, 7], 4, 2), ([8, 6, 7], 4, 1), ([eos, 6, 7], 4, 1), ([5, 6, 7], 1, 1)]
    for guess, real, count in cases:
        tops = [5, 6, 7, 16383]
        if guess[0] == eos:
            tops[0] = eos
        lg = rng.standard_normal((rows, vocab)).astype(F32)
        for r, t in enumerate(tops):
            lg[r, t] = 50.0
        lg[3, 4096] = 50.0  # a tie across parts: the lowest id
        tops[3] = 4096
        part, ptok, pcount, pacc = d.zeros(rows * 4 * 8), d.zeros(rows * 8), d.zeros(4), d.zeros(8)
        pr, pi = cu(d, real), d.put(np.array([1, *guess], np.int64), np.int64)
        d.drv.launch(MOD, "nemo_spec_argmax", (4, rows, 1), (256, 1, 1), [d.put(lg, F32), pr, part, u32(vocab)])
        d.run("nemo_spec_accept", 1, 32, [part, u32(4), pi, pr, ptok, pcount, pacc, u32(rows), ctypes.c_int32(eos)])
        got = d.get(ptok, rows, np.int64).tolist()
        assert int(d.get(pcount, 1, np.int32)[0]) == count and d.get(pacc, 2, np.int32).tolist() == [0, count], (guess, real, count)
        assert got == tops[:count] + [0] * (rows - count), (got, tops, count)
    print("  spec_argmax, spec_accept: PASS")

    # The MTP layer's input and its residual steps.
    dim, eps, vocab = 3072, 1e-5, 11
    embed, before, hidden = bf(rng, vocab, dim), bf(rng, dim), bf(rng, 3, dim)
    ne, nh = bf(rng, dim), bf(rng, dim)
    ids = np.array([4, 10, 0], np.int64)
    out = d.put(np.full((3, 2 * dim), 3.0, F32), BF16)
    d.run("nemo_mtp_input", 3, 256, [d.put(ids, np.int64), cu(d, 2), d.put(embed, BF16), d.put(before, BF16), d.put(hidden, BF16), d.put(ne, BF16), d.put(nh, BF16), out, u32(dim), f32(eps)])
    got = d.get(out, 6 * dim, BF16).reshape(3, 2 * dim)
    prev = np.stack([before, hidden[0]])
    want = np.concatenate([np.stack([rms(v, ne, eps) for v in embed[ids[:2]]]), np.stack([rms(v, nh, eps) for v in prev])], axis=1)
    close_bf16("mtp_input", got[:2].ravel(), want.ravel())
    assert (got[2] == 3.0).all(), "wrote a row that is not there"
    x, a, b, w = bf(rng, 2, dim), bf(rng, 2, dim), bf(rng, 2, dim), bf(rng, dim)
    for terms in (0, 1, 2):
        px, po = d.put(x, BF16), d.zeros(2 * dim * 2)
        d.run("nemo_add_norm", 2, 256, [px, d.put(a, BF16), d.put(b, BF16), d.put(w, BF16), po, u32(terms), u32(dim), f32(eps)])
        add = [0, a.astype(F32), a.astype(F32) + b.astype(F32)][terms]
        s = r16(x.astype(F32) + add)
        close_bf16(f"add_norm sum, {terms} terms", d.get(px, 2 * dim, BF16), s.ravel(), min_exact=1.0, max_steps=0.0)
        close_bf16(f"add_norm, {terms} terms", d.get(po, 2 * dim, BF16), np.stack([rms(v, w, eps) for v in s]).ravel())


def check_groups(d: Dev, rng: np.random.Generator) -> None:
    """Batches of a chunk big enough for several parts: every pair once, one expert a batch, parts of 10,240 pairs."""
    n_rec, k, stride, tok, part, rows = 40, 10, 16, 3000, 10240, 160 + 40 + 1
    slots = np.full((tok, stride), -1, np.int32)
    for t in range(tok - 7):
        slots[t, :k] = rng.choice(n_rec, size=k, replace=False)
    parts = -(-tok * k // part)
    porder, pbatch = d.zeros(tok * k * 4), d.put(np.full((parts, rows, 4), 77, np.int32), np.int32)
    d.run("nemo_exp_group", 1, 1024, [d.put(slots, np.int32), porder, pbatch, u32(n_rec), u32(k), u32(stride), u32(tok), u32(rows)])
    order, table = d.get(porder, tok * k, np.int32), d.get(pbatch, parts * rows * 4, np.int32).reshape(parts, rows, 4)
    seen: list[int] = []
    for p in range(parts):
        for slot, first, count, local in table[p, 1 : 1 + table[p, 0, 0]]:
            assert 1 <= count <= 64 and local == first - p * part and 0 <= local <= part - count, (p, slot, first, count, local)
            pairs = order[first : first + count]
            assert (slots[pairs // k, pairs % k] == slot).all(), "a batch mixes experts"
            seen += pairs.tolist()
    ok = sorted(seen) == list(range((tok - 7) * k))
    print(f"  exp_group: {tok * k} pairs in {parts} parts {'PASS' if ok else 'FAIL'}")
    assert ok


def test_gpu_experts(d: Dev, rng: np.random.Generator) -> None:
    """Chunk routing and the GPU routed experts against the CPU kernel's NumPy reference."""
    n_exp, top_k, stride, scale = 512, 10, 16, 3.16
    prank = d.zeros(n_exp * 4)
    d.run("nemo_lex_lut", n_exp // 256, 256, [prank, u32(n_exp)])
    order = sorted(range(n_exp), key=str)  # storage order of the records
    rank = np.argsort(np.array(order))
    got_rank = d.get(prank, n_exp, np.int32)
    ok = got_rank.tolist() == rank.tolist()
    print(f"  lex_lut: {'PASS' if ok else 'FAIL'}")
    assert ok

    tokens, real = 64, 61
    logits = (rng.standard_normal((tokens, n_exp)) * 2).astype(F32)
    logits[3, 17] = logits[3, 400] = 9.0  # a tie among the chosen: the lower index ranks first
    bias = (rng.standard_normal(n_exp) * 0.05).astype(F32)
    bias[17] = bias[400]
    pslot, ppw, pneed = d.zeros(tokens * stride * 4), d.zeros(tokens * stride * 4), d.zeros(n_exp * 4)
    plog, pbias, pcu = d.put(logits, F32), d.put(bias, F32), cu(d, real)
    want_slot = np.full((tokens, stride), -1, np.int32)
    want_w = np.zeros((tokens, stride), np.float64)
    for t in range(real):
        score = sigmoid(logits[t].astype(np.float64))
        top = np.argsort(-(score.astype(F32) + bias), kind="stable")[:top_k]
        want_slot[t, :top_k] = rank[top]
        want_w[t, :top_k] = score[top] / score[top].sum() * scale
    decay = 0.5 ** (1 / 64)
    for rep in range(20):  # repeated: the ranking must not depend on thread timing
        d.run("nemo_zero_u32", n_exp // 256, 256, [pneed, u32(n_exp)])
        d.run("nemo_moe_route", tokens, 512, [plog, pbias, prank, pslot, ppw, pneed, u32(n_exp), u32(top_k), f32(scale), u32(stride), f32(decay), pcu])
        got_slot = d.get(pslot, tokens * stride, np.int32).reshape(tokens, stride)
        assert got_slot.tolist() == want_slot.tolist(), f"moe_route slots differ on repeat {rep}"
        got_w = d.get(ppw, tokens * stride, F32).reshape(tokens, stride)
        assert np.abs(got_w - want_w).max() <= 2e-5, f"moe_route weights differ on repeat {rep}"
        use = d.get(pneed, n_exp, np.uint32)
        assert rep == 0 or use.tolist() == need.tolist(), f"use counts differ on repeat {rep}"
        need = use
    want_need = np.zeros(n_exp)
    for t in range(real):
        want_need[want_slot[t, :top_k]] += decay ** (real - 1 - t)
    ok = ((need > 0) == (want_need > 0)).all() and np.abs(need * 2.0**-20 - want_need).max() < 1e-4
    print(f"  moe_route: slots, weights, tie order and use counts over 20 repeats {'PASS' if ok else 'FAIL'}")
    assert ok

    # Small expert records, same layout as the checkpoint's; records 0..4 in one buffer, the rest in another.
    from test_nemo_moe_cpu import act, by_columns, fp4_matvec  # noqa: PLC0415

    latent, hidden, n_rec, k, tok = 256, 4096, 12, 5, 90
    n1, s1, n2 = hidden * latent // 2, hidden * latent // 32, latent * hidden // 2
    rec = n1 + s1 + n2 + latent * hidden // 32
    table = rng.integers(0, 256, size=(n_rec, rec), dtype=np.uint8)
    table[:, n1 : n1 + s1] = rng.integers(118, 124, size=(n_rec, s1), dtype=np.uint8)
    table[:, n1 + s1 + n2 :] = rng.integers(118, 124, size=(n_rec, rec - n1 - s1 - n2), dtype=np.uint8)
    slots = np.full((tok, stride), -1, np.int32)
    w = np.zeros((tok, stride), F32)
    for t in range(tok - 1):  # the last token is padding
        slots[t, :k] = rng.choice([0, 2, 3, 4, 5, 7], size=k, replace=False)  # runs of more than 64 pairs
        w[t, :k] = rng.random(k)
    slots[0, :k] = [0, 2, 3, 9, 11]  # two records with a single pair
    need = np.zeros(n_rec, np.uint32)
    need[slots[slots >= 0]] = 1
    ppool = d.put(np.full((n_rec, rec), 0xAA, np.uint8), np.uint8)
    fetch = [d.put(table[:5], np.uint8), d.put(table[5:], np.uint8), ppool, d.put(need, np.uint32), u32(n_rec), u32(5), u32(rec)]
    d.drv.launch(MOD, "nemo_exp_fetch", (7, 1, 1), (128, 1, 1), fetch)
    pool = d.get(ppool, n_rec * rec, np.uint8).reshape(n_rec, rec)
    ok = all((pool[r] == table[r]).all() if need[r] else (pool[r] == 0xAA).all() for r in range(n_rec))
    print(f"  exp_fetch (split buffers, only needed records): {'PASS' if ok else 'FAIL'}")
    assert ok
    check_groups(d, rng)
    x = r16(rng.standard_normal((tok, latent)).astype(F32) * 2.0)
    pslots, pw = d.put(slots, np.int32), d.put(w, F32)
    for quant in (False, True):
        xin = act_quant(x) if quant else x  # the latent arrives already quantised
        phid, pyp, py = d.zeros(tok * k * hidden * 2), d.zeros(tok * k * latent * 4), d.zeros(tok * latent * 4)
        batches = -(-tok * k // 64) + n_rec
        porder, pbatch = d.zeros(tok * k * 4), d.zeros((batches + 1) * 16)
        d.run("nemo_exp_group", 1, 1024, [pslots, porder, pbatch, u32(n_rec), u32(k), u32(stride), u32(tok), u32(batches + 1)])
        d.drv.launch(MOD, "nemo_exp_w1", (hidden // 256, batches, 1), (256, 1, 1), [ppool, porder, pbatch, d.put(xin, BF16), phid, u32(latent), u32(hidden), u32(k), u32(2 if quant else 0), u32(rec)])
        d.drv.launch(MOD, "nemo_exp_w2", (latent // 256, batches, 1), (256, 1, 1), [ppool, porder, pbatch, phid, pyp, u32(latent), u32(hidden), u32(rec)])
        d.run("nemo_exp_sum", -(-tok * latent // 256), 256, [pyp, pslots, pw, py, u32(latent), u32(k), u32(stride), u32(tok)])
        got = d.get(py, tok * latent, F32).reshape(tok, latent)
        done = (slots[:, :k] >= 0).reshape(-1)
        # The halves apart: a hidden value next to a rounding tie may go the other way, which is
        # right for the first half but moves the second one's output by far more than its own error.
        hid, part_of = d.get(phid, tok * k * hidden, BF16).reshape(-1, hidden), d.get(porder, tok * k, np.int32)
        where = {int(p): i for i, p in enumerate(part_of[: int(done.sum())])}  # one part: hid is in batch order
        want, want_hid, got_hid = np.zeros((tok, latent)), [], []
        for t in range(tok - 1):
            for j in range(k):
                record, h = table[slots[t, j]], hid[where[t * k + j]]
                v = act(fp4_matvec(record[:n1].reshape(hidden, -1), record[n1 : n1 + s1].reshape(hidden, -1), xin[t]).astype(F32))
                want_hid.append(act_quant(v) if quant else v)
                got_hid.append(h)
                want[t] += float(w[t, j]) * fp4_matvec(record[n1 + s1 : n1 + s1 + n2].reshape(latent, -1), record[n1 + s1 + n2 :].reshape(latent, -1), h)
        same = np.stack(got_hid) == np.stack(want_hid)
        print(f"  exp_w1 quant={quant}: {100 * same.mean():.4f}% of the hidden values identical {'PASS' if same.mean() > 0.9999 else 'FAIL'}")
        assert same.mean() > 0.9999
        pflip, pyp2 = d.put(by_columns(table, latent, hidden), np.uint8), d.zeros(tok * k * latent * 4)
        d.drv.launch(MOD, "nemo_exp_w2_cols", (latent // 256, batches, 1), (256, 1, 1), [pflip, porder, pbatch, phid, pyp2, u32(latent), u32(hidden), u32(rec)])
        a, b = (d.get(p, tok * k * latent, F32).reshape(-1, latent)[done] for p in (pyp, pyp2))
        assert a.tobytes() == b.tobytes(), "exp_w2_cols differs from exp_w2"
        print(f"  exp_w2_cols quant={quant}: the bits of exp_w2: PASS")
        # Tensor-core sums (exact products, F32 sums in the hardware's order) over 4,096 columns.
        close_f32(f"exp_group/exp_w1/exp_w2/exp_sum quant={quant}", got, want, tol=5e-6)
        assert not got[tok - 1].any(), "the padding token produced output"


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
        for test in (test_fp8_round, test_wide, test_act_quant, test_gdp, test_dsa, test_index, test_moe, test_cache, test_q8, test_keep_rollback, test_spec, test_gpu_experts):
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
