#!/usr/bin/env python3
"""Pure-NumPy decode-only reference for NemoChonk-Nano-95B-A7B (text path).

Reads the published `consolidated-*.safetensors` shards through `np.memmap` and
evaluates one token at a time. It is the numerical oracle for the kern-edge
package: slow (seconds per token), but independent of every kernel in
`kernels/`. The maths follows vLLM PR #75326
(`vllm/models/mistral/mistral_large5/nvidia/`); see `docs/architecture.md`.

Usage:
  refmodel.py --ckpt DIR --tokens 1,5,9 --steps 16        # greedy continuation
  refmodel.py --ckpt DIR --tokens 1,5,9,... --nll         # teacher-forced NLL
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import sys
import time

import ml_dtypes
import numpy as np

BF16 = ml_dtypes.bfloat16
E4M3 = ml_dtypes.float8_e4m3fn
F32 = np.float32

# FP4 E2M1 code -> value (bit 3 is the sign).
_FP4 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=F32)
_NIB = np.concatenate([_FP4, -_FP4])


def nibble_lut(low_first: bool) -> np.ndarray:
    """256x2 table: packed byte -> the two FP4 values it holds, in element order."""
    b = np.arange(256)
    lo, hi = _NIB[b & 15], _NIB[b >> 4]
    return np.stack([lo, hi] if low_first else [hi, lo], axis=1).astype(F32)


def r16(x: np.ndarray) -> np.ndarray:
    """Round float32 to bfloat16 (nearest even) and widen back."""
    return np.asarray(x, dtype=F32).astype(BF16).astype(F32)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def silu(x):
    return x * sigmoid(x).astype(F32)


def to_e4m3(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -448.0, 448.0).astype(E4M3).astype(F32)


def act_quant(x: np.ndarray) -> np.ndarray:
    """MXFP8 dynamic activation quantisation: block 32, E8M0 scale >= amax/448."""
    y = np.asarray(x, dtype=F32).reshape(-1, 32)
    amax = (np.abs(y).max(axis=1) * F32(1.0 / 448.0)).astype(F32)
    bits = amax.view(np.int32)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    e8m0 = np.minimum(exponent + round_up.astype(np.int32), 254)
    inv = np.where(e8m0 == 0, 0.0, np.ldexp(1.0, 127 - e8m0)).astype(F32)
    q = to_e4m3(y * inv[:, None])
    scale = np.where(e8m0 == 0, 0.0, np.ldexp(1.0, e8m0 - 127)).astype(F32)
    return (q * scale[:, None]).reshape(np.shape(x))


def kv_quant(x: np.ndarray) -> np.ndarray:
    """Reference FP8 KV row: one power-of-two scale per 128 values."""
    y = np.asarray(x, dtype=F32).reshape(-1, 128)
    scale = (np.abs(y).max(axis=1) / F32(448.0)).astype(F32)
    bits = (scale.view(np.uint32) + np.uint32(0x7FFFFF)) & np.uint32(0x7F800000)
    scale = bits.view(F32)
    inv = np.where(scale == 0.0, 0.0, 1.0 / np.where(scale == 0.0, 1.0, scale))
    return (to_e4m3(y * inv[:, None].astype(F32)) * scale[:, None]).reshape(np.shape(x))


class Checkpoint:
    def __init__(self, directory: str) -> None:
        self.tensors: dict[str, tuple[np.memmap, str, list[int], list[int]]] = {}
        shards = sorted(glob.glob(os.path.join(directory, "*.safetensors")))
        if not shards:
            raise SystemExit(f"no .safetensors under {directory}")
        for path in shards:
            with open(path, "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(n))
            header.pop("__metadata__", None)
            mm = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
            for name, meta in header.items():
                self.tensors[name] = (mm, meta["dtype"], meta["shape"], meta["data_offsets"])
        with open(os.path.join(directory, "params.json")) as f:
            self.params = json.load(f)
        self._cache: dict[str, np.ndarray] = {}

    def has(self, name: str) -> bool:
        return name in self.tensors

    def raw(self, name: str) -> np.ndarray:
        mm, _, shape, (a, b) = self.tensors[name]
        return np.asarray(mm[a:b])

    def f32(self, name: str, cache: bool = True) -> np.ndarray:
        if name in self._cache:
            return self._cache[name]
        mm, dtype, shape, (a, b) = self.tensors[name]
        buf = np.asarray(mm[a:b])
        if dtype == "BF16":
            out = buf.view(BF16).astype(F32)
        elif dtype == "F32":
            out = buf.view(F32).copy()
        else:
            raise ValueError(f"{name}: unexpected dtype {dtype}")
        out = out.reshape(shape)
        if cache:
            self._cache[name] = out
        return out

    def fp8_weight(self, name: str, exact: bool) -> np.ndarray:
        """A `<name>.weight` that ships with `<name>.qscale_weight`: the reference
        serves clamp(W / scale) in E4M3 times the block scale (block 1 x 32)."""
        key = name + ".weight#fp8"
        if key in self._cache:
            return self._cache[key]
        w = self.f32(name + ".weight", cache=False)
        if exact and self.has(name + ".qscale_weight"):
            s = np.repeat(self.f32(name + ".qscale_weight", cache=False), 32, axis=1)
            w = to_e4m3(w / s) * s
        self._cache[key] = w
        return w


class Model:
    def __init__(self, ckpt: Checkpoint, args: argparse.Namespace) -> None:
        self.c = ckpt
        p = ckpt.params
        self.args = args
        self.dim = p["dim"]
        self.eps = p["norm_eps"]
        self.max_forget = p["residual"]["wide_residual"]["retention"]["max_forget"]
        self.nres = p["residual"]["wide_residual"]["num_residuals"]
        self.clamp = p["squared_relu_tanh_clamp_scale"]
        moe = p["moe"]
        self.topk = moe["num_experts_per_tok"]
        self.routed_scale = moe["routed_scale"]
        self.bias_on_logits = moe["router_bias_space"] == "logit"
        gdp = p["gdp"]
        self.kh, self.vh = gdp["n_qk_heads"], gdp["n_v_heads"]
        self.kd, self.vd = gdp["qk_head_dim"], gdp["v_head_dim"]
        self.nh = gdp["num_householder"]
        self.conv_k = gdp["conv_kernel_size"]
        self.heads, self.head_dim = p["n_heads"], p["head_dim"]
        dsa = p["dsa"]
        self.dsa_topk = getattr(args, "dsa_topk", None) or dsa["topk"]
        self.iheads, self.ihd, self.ieps = dsa["n_heads"], dsa["head_dim"], dsa["norm_eps"]
        self.lut = nibble_lut(not args.high_nibble_first)
        # Blocks: one mixer plus at most one FFN.
        self.blocks: list[dict] = []
        for idx, sym in enumerate(p["hybrid_layer_pattern"]):
            if sym in "M*":
                self.blocks.append({"mixer": sym, "mix_idx": idx, "ffn": None, "ffn_idx": None})
            else:
                assert self.blocks and self.blocks[-1]["ffn"] is None, f"bad pattern at {idx}"
                self.blocks[-1]["ffn"] = sym
                # MoE tensors sit under the mixer's sublayer index (shortcut MoE),
                # dense FFN tensors under their own.
                self.blocks[-1]["ffn_idx"] = self.blocks[-1]["mix_idx"] if sym == "E" else idx
        if args.num_blocks:
            self.blocks = self.blocks[: args.num_blocks]
        self.state: list[dict] = [{} for _ in self.blocks]
        self.stats = {"experts": 0}

    # ---- helpers -------------------------------------------------------
    def act(self, x: np.ndarray) -> np.ndarray:
        c = F32(self.clamp)
        y = np.maximum(c * np.tanh(np.asarray(x, dtype=F32) / c), 0.0)
        return r16(y * y)

    def aq(self, x: np.ndarray) -> np.ndarray:
        return act_quant(x) if self.args.act_quant else x

    def rms(self, x: np.ndarray, weight: str, eps: float | None = None) -> np.ndarray:
        x = r16(x)
        var = np.mean(x.astype(np.float64) ** 2)
        return r16(x * F32(1.0 / np.sqrt(var + (eps or self.eps))) * self.c.f32(weight))

    def read(self, streams: np.ndarray, logit: str, norm: str) -> np.ndarray:
        f = r16(sigmoid(self.c.f32(logit)).astype(F32))
        return self.rms(f @ streams, norm)

    def write(self, streams: np.ndarray, update: np.ndarray, prefix: str) -> np.ndarray:
        w = (2.0 * sigmoid(self.c.f32(prefix + ".writer.write_logit"))).astype(F32)
        ret = (1.0 - self.max_forget * sigmoid(-self.c.f32(prefix + ".writer.discount.retention_logit"))).astype(F32)
        return r16(streams * ret[:, None] + update[None, :].astype(F32) * w[:, None])

    # ---- mixers --------------------------------------------------------
    def gdp(self, bi: int, x: np.ndarray) -> np.ndarray:
        c, pre, st = self.c, f"layers.{self.blocks[bi]['mix_idx']}.attention.", self.state[bi]
        q_dim, k_dim, v_dim = self.kh * self.kd, self.kh * self.nh * self.kd, self.vh * self.nh * self.vd
        mixed = np.concatenate([r16(c.f32(pre + n + ".weight") @ x) for n in ("wq", "wk", "wv")])
        gate = r16(c.f32(pre + "wo_gate.weight") @ x)
        decay = r16(c.f32(pre + "w_decay.weight") @ x)
        beta = sigmoid(r16(c.f32(pre + "w_beta.weight") @ x)).astype(F32).reshape(self.vh, self.nh)
        # Depthwise causal conv over [q | k | v], newest input on the last tap.
        if "conv" not in st:
            st["conv"] = np.zeros((self.conv_k - 1, mixed.size), dtype=F32)
            st["h"] = np.zeros((self.vh, self.vd, self.kd), dtype=F32)
        if "conv_w" not in st:
            st["conv_w"] = np.concatenate([c.f32(pre + n + "_conv1d.weight") for n in "qkv"])
        window = np.concatenate([st["conv"], mixed[None]], axis=0)  # [K, dim]
        taps = st["conv_w"].T if not self.args.conv_reversed else st["conv_w"].T[::-1]
        mixed_c = r16(silu(np.einsum("kd,kd->d", taps, window)))
        st["conv"] = window[1:]
        q = mixed_c[:q_dim].reshape(self.kh, self.kd)
        k = mixed_c[q_dim : q_dim + k_dim].reshape(self.kh, self.nh, self.kd)
        v = mixed_c[q_dim + k_dim :].reshape(self.vh, self.nh, self.vd)
        xg = decay.astype(np.float64) + c.f32(pre + "decay.dt_bias")
        softplus = np.where(xg <= 20.0, np.log1p(np.exp(np.minimum(xg, 20.0))), xg)
        g = (-np.exp(c.f32(pre + "decay.A_log").astype(np.float64)) * softplus).astype(F32)
        h = st["h"]
        for j in range(self.nh):
            kj = k[:, j] / np.sqrt((k[:, j] ** 2).sum(-1, keepdims=True) + 1e-6)
            if j == 0:
                h = h * np.exp(g)[:, None, None]
            vv = (v[:, j] - np.einsum("hvk,hk->hv", h, kj)) * beta[:, j : j + 1]
            h = h + vv[:, :, None] * kj[:, None, :]
        st["h"] = h.astype(F32)
        qn = q / np.sqrt((q**2).sum(-1, keepdims=True) + 1e-6) * F32(self.kd**-0.5)
        o = r16(np.einsum("hvk,hk->hv", h, qn))  # [heads, v_dim]
        o = r16(o * silu(gate.reshape(self.vh, self.vd)))
        var = np.mean(o.astype(np.float64) ** 2, axis=-1, keepdims=True)
        o = r16(o * (1.0 / np.sqrt(var + self.eps)).astype(F32) * c.f32(pre + "o_norm.weight").reshape(self.vh, self.vd))
        return r16(c.f32(pre + "wo.weight") @ o.reshape(-1))

    def layernorm(self, x: np.ndarray, prefix: str) -> np.ndarray:
        v = np.asarray(x, dtype=np.float64)
        mean = v.mean()
        var = ((v - mean) ** 2).mean()
        return r16(((v - mean) / np.sqrt(var + self.ieps) * self.c.f32(prefix + ".weight") + self.c.f32(prefix + ".bias")).astype(F32))

    def index_select(self, pre: str, st: dict, x: np.ndarray) -> np.ndarray | None:
        """Rows the sparse attention attends, or None for all of them.

        Every token stores an index key (LayerNorm of wk x, as an FP8 row). Past
        `topk` cached tokens, the current token scores every key with
        sum_h w_h / sqrt(heads * dim) * relu(fp8(q_h) . key) and keeps the best `topk`
        (earliest rows first among equal scores).
        """
        c = self.c
        st.setdefault("ik", []).append(kv_quant(self.layernorm(r16(c.f32(pre + "wk.weight") @ x), pre + "k_norm")))
        n = len(st["ik"])
        if n <= self.dsa_topk:
            return None
        weights = r16(c.f32(pre + "weights_proj.weight") @ x).astype(np.float64) * (self.iheads * self.ihd) ** -0.5
        q_in = self.aq(self.layernorm(x, pre + "q_input_norm"))
        q = kv_quant(r16(c.fp8_weight(pre + "wq_b", self.args.fp8_weights) @ q_in).reshape(self.iheads, self.ihd))
        dots = np.maximum(q.astype(np.float64) @ np.stack(st["ik"]).T.astype(np.float64), 0.0)  # [heads, n]
        score = (weights[:, None] * dots).sum(axis=0).astype(F32)
        st["last_score"] = score
        best = np.lexsort((np.arange(n), -score))[: self.dsa_topk]
        return np.sort(best)

    def dsa(self, bi: int, x: np.ndarray) -> np.ndarray:
        c, pre, st = self.c, f"layers.{self.blocks[bi]['mix_idx']}.attention.", self.state[bi]
        fp8 = self.args.fp8_weights
        xq = self.aq(x)
        q = r16(c.fp8_weight(pre + "wq", fp8) @ xq).reshape(self.heads, self.head_dim)
        k = r16(c.fp8_weight(pre + "wk", fp8) @ xq)
        v = r16(c.fp8_weight(pre + "wv", fp8) @ xq)
        if self.args.fp8_kv:
            k, v = kv_quant(k), kv_quant(v)
        st.setdefault("k", []).append(k)
        st.setdefault("v", []).append(v)
        keys, vals = np.stack(st["k"]), np.stack(st["v"])  # [T, 256]
        sel = self.index_select(pre + "indexer.", st, x)
        st["last_sel"] = sel
        if sel is not None:
            keys, vals = keys[sel], vals[sel]
        scores = (q @ keys.T).astype(np.float64) * self.head_dim**-0.5  # [heads, T]
        scores -= scores.max(axis=-1, keepdims=True)
        prob = np.exp(scores)
        prob /= prob.sum(axis=-1, keepdims=True)
        o = r16((prob @ vals.astype(np.float64)).astype(F32)).reshape(-1)
        return r16(c.fp8_weight(pre + "wo", fp8) @ self.aq(o))

    # ---- feed-forward --------------------------------------------------
    def mlp(self, prefix: str, x: np.ndarray) -> np.ndarray:
        fp8 = self.args.fp8_weights
        hidden = self.act(r16(self.c.fp8_weight(prefix + ".w1", fp8) @ self.aq(x)))
        return r16(self.c.fp8_weight(prefix + ".w2", fp8) @ self.aq(hidden))

    def expert_matvec(self, name: str, x: np.ndarray) -> np.ndarray:
        """y = W x for a packed MXFP4 matrix with one E8M0 scale per 32 inputs."""
        raw = self.c.raw(name + ".weight")
        _, _, shape, _ = self.c.tensors[name + ".weight"]
        out_dim, in_dim = shape[0], shape[1] * 2
        w = self.lut[raw].reshape(out_dim, in_dim // 32, 32)
        partial = np.einsum("obi,bi->ob", w, x.reshape(-1, 32).astype(F32))
        scale = np.ldexp(F32(1.0), self.c.raw(name + ".weight_scale").astype(np.int32) - 127)
        return (partial * scale.reshape(out_dim, in_dim // 32)).sum(axis=1).astype(F32)

    def moe(self, bi: int, shortcut: np.ndarray, ffn_in: np.ndarray) -> np.ndarray:
        c, pre = self.c, f"layers.{self.blocks[bi]['ffn_idx']}."
        logits = c.f32(pre + "gate.weight") @ shortcut
        scores = sigmoid(logits)
        bias = c.f32(pre + "router_biases").astype(np.float64)
        keys = (logits + bias) if self.bias_on_logits else (scores + bias)
        top = np.argsort(-keys, kind="stable")[: self.topk]
        weights = scores[top] / scores[top].sum() * self.routed_scale
        latent = r16(c.f32(pre + "routed_expert_down_proj.weight") @ shortcut)
        lat_q = self.aq(latent)
        routed = np.zeros(latent.size, dtype=np.float64)
        for e, wgt in zip(top, weights):
            hidden = self.act(self.expert_matvec(f"{pre}experts.{e}.w1", lat_q))
            routed += wgt * self.expert_matvec(f"{pre}experts.{e}.w2", self.aq(hidden))
            self.stats["experts"] += 1
        self.state[bi]["last_experts"] = top.tolist()
        routed = self.rms(routed.astype(F32), pre + "routed_expert_norm.weight")
        routed = r16(c.f32(pre + "routed_expert_up_proj.weight") @ routed)
        return routed.astype(F32) + self.mlp(pre + "shared_experts", ffn_in)

    # ---- one token -----------------------------------------------------
    def step(self, token: int, dump: dict | None = None) -> np.ndarray:
        c = self.c
        emb = c.raw("tok_embeddings.weight").view(BF16).reshape(-1, self.dim)[token].astype(F32)
        streams = np.tile(emb, (self.nres, 1))
        for bi, blk in enumerate(self.blocks):
            pm = f"layers.{blk['mix_idx']}."
            x = self.read(streams, pm + "attention_connection.reader.read_logit", pm + "attention_norm.weight")
            shortcut = None
            if blk["ffn"] == "E":
                shortcut = self.read(streams, pm + "shortcut_moe_reader.read_logit", pm + "shortcut_moe_pre_norm.weight")
            update = self.gdp(bi, x) if blk["mixer"] == "M" else self.dsa(bi, x)
            streams = self.write(streams, update, pm + "attention_connection")
            if blk["ffn"] is not None:
                pf = f"layers.{blk['ffn_idx']}."
                ffn_in = self.read(streams, pf + "ffn_connection.reader.read_logit", pf + "ffn_norm.weight")
                if blk["ffn"] == "E":
                    update = self.moe(bi, shortcut, ffn_in)
                else:
                    update = self.mlp(pf + "ffn.ffn", ffn_in)
                streams = self.write(streams, update, pf + "ffn_connection")
            if dump is not None:
                dump[f"block{bi:02d}.streams"] = streams.copy()
        hidden = self.read(streams, "wide_residual_readout.read_logit", "norm.weight")
        if dump is not None:
            dump["final.hidden"] = hidden.copy()
        return (c.f32("output.weight") @ hidden).astype(F32)


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokens", required=True, help="comma-separated token ids, or @file with one JSON list")
    ap.add_argument("--steps", type=int, default=0, help="greedy tokens to generate after the prompt")
    ap.add_argument("--nll", action="store_true", help="report teacher-forced NLL over --tokens")
    ap.add_argument("--num-blocks", type=int, default=0, help="truncate the trunk (debug)")
    ap.add_argument("--dump-dir", default=None, help="write per-step .npz with block streams and logits")
    ap.add_argument("--no-act-quant", dest="act_quant", action="store_false")
    ap.add_argument("--no-fp8-weights", dest="fp8_weights", action="store_false")
    ap.add_argument("--no-fp8-kv", dest="fp8_kv", action="store_false")
    ap.add_argument("--dsa-topk", type=int, default=None, help="override dsa.topk (exercise the indexer on short contexts)")
    ap.add_argument("--high-nibble-first", action="store_true", help="probe: other MXFP4 nibble order")
    ap.add_argument("--conv-reversed", action="store_true", help="probe: other conv tap order")
    ap.add_argument("--out", default=None, help="write a JSON summary here")
    args = ap.parse_args()

    if args.tokens.startswith("@"):
        with open(args.tokens[1:]) as f:
            tokens = [int(t) for t in json.load(f)]
    else:
        tokens = [int(t) for t in args.tokens.split(",") if t.strip()]
    ckpt = Checkpoint(args.ckpt)
    model = Model(ckpt, args)
    if args.dump_dir:
        os.makedirs(args.dump_dir, exist_ok=True)

    nll: list[float] = []
    ranks: list[int] = []
    out_tokens: list[int] = []
    seq = list(tokens)
    total = len(tokens) + args.steps
    t0 = time.time()
    for pos in range(total):
        tok = seq[pos]
        dump: dict | None = {} if args.dump_dir else None
        logits = model.step(tok, dump)
        if not np.isfinite(logits).all():
            raise SystemExit(f"non-finite logits at position {pos}")
        logp = log_softmax(logits)
        top = int(np.argmax(logits))
        if pos + 1 < len(tokens):
            nxt = tokens[pos + 1]
            nll.append(float(-logp[nxt]))
            ranks.append(int((logits > logits[nxt]).sum()))
        else:
            if pos + 1 < total:
                seq.append(top)
                out_tokens.append(top)
        if dump is not None:
            dump["logits"] = logits
            np.savez(os.path.join(args.dump_dir, f"step{pos:04d}.npz"), **dump)
        top5 = np.argsort(-logits)[:5].tolist()
        print(
            f"pos {pos:4d} tok {tok:7d} top5 {top5} "
            + (f"nll_next {nll[-1]:.3f} rank {ranks[-1]} " if pos + 1 < len(tokens) else "")
            + f"[{time.time() - t0:.1f}s]",
            file=sys.stderr,
            flush=True,
        )
    summary = {
        "prompt_tokens": tokens,
        "generated": out_tokens,
        "mean_nll": float(np.mean(nll)) if nll else None,
        "top1_rate": float(np.mean([r == 0 for r in ranks])) if ranks else None,
        "nll": nll,
        "seconds_per_token": (time.time() - t0) / max(total, 1),
        "flags": {k: getattr(args, k) for k in ("act_quant", "fp8_weights", "fp8_kv", "high_nibble_first", "conv_reversed", "num_blocks")},
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "nll"}))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
