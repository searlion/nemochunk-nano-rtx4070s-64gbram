"""edge-1 manifest for the NemoChonk-Nano-95B-A7B text trunk.

Every dense weight is resident in VRAM. The routed experts stay in host RAM in
the checkpoint's packed MXFP4 layout, one copy, used two ways:

- `decode` (one token): the GPU evaluates the chosen experts whose records are
  in its VRAM cache and the CPU worker the others, while the GPU does the
  block's mixer and shared expert. Both sides give the same bits for a pair, so
  the cache changes speed only. Topology `uva` only; without it the worker
  evaluates all ten.
- `spec` (with `spec_tokens` > 1): the decode step for the last token and up to
  `spec_tokens` - 1 guesses of the model's MTP layer, which runs first in the
  same graph. A row's numbers do not depend on the rows beside it, so the tokens
  written are those `decode` would write.
- `prefill` (a chunk of tokens, topology `uva` only): the GPU copies a layer's
  records from pinned host memory into the tail of the cache pool, ahead of the
  layers' work if the profile has two such tails (`fetch_ahead`), and evaluates
  them itself; no CPU worker is involved.

Topology `cpu_all` leaves the experts in an unpinned page-cache mapping
(`pin_strategy: "none"`), which the GPU cannot read: prompts are then walked
through the decode graph one token at a time. See docs/architecture.md for the maths.

Standard library only (the scripts must not depend on NumPy or kern-edge sources).
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Callable

MIXERS = {"M": "gdp", "*": "dsa"}
FFNS = {"-": "dense", "E": "moe"}
MAX_EXPERT_BUFS = 32
CPU_ARGS_BYTES = 8 * MAX_EXPERT_BUFS + 3 * 8 + 8 + 10 * 4
PAIR_STRIDE = 16  # slots per token in the (token, expert) pair tables
EXP_ROWS = 32  # output rows per block of the decode-step expert kernels (16 threads each)
TILE_ROWS, TILE_PAIRS = 256, 64  # output rows and pairs of one expert per block of the chunk's expert kernels
PART_PAIRS = 10240  # (token, expert) pairs of a chunk evaluated per pass: kPartPairs in nemo_core.cu
SCRATCH_SLOTS = 512  # pool slots a prefill chunk uses for the records of one layer
SCORE_VALUES = 1 << 25  # scores (tokens of a chunk x cached tokens) the sparse-attention indexer ranks per pass
FETCH_BLOCKS = 56  # blocks of the copy kernel for the records a small chunk asks for
CONV_TOKENS = 64  # kConvTokens in nemo_core.cu
PREFETCH_TOKENS = 1024  # from this chunk size on, a layer's records are all copied, ahead of the routing
PROMOTE_MAX = 2  # records a decode step may bring into the cache per layer, for itself and later ones
PROMOTE_BLOCKS = 3  # blocks copying one of them
CACHE_DECAY = 0.5 ** (1.0 / 32.0)  # use counts halve every 32 steps
CACHE_MARGIN = -1e9  # a record replaces a cached one only if used this much more: always, as the step itself gains
DRAFT_VOCAB = 65536  # tokens a guess can be: the lowest ids, which are the most frequent (95% of text)
DRAFT_JOIN, DRAFT_NEXT = 0.5, 0.7  # a guess joins the step, and another is tried behind it, from these probabilities on
EOS = 2  # </s>


def read_headers(checkpoint: Path) -> dict[str, dict[str, Any]]:
    """Tensor name -> {dtype, shape, shard, begin, end} for every shard in the directory."""
    tensors: dict[str, dict[str, Any]] = {}
    shards = sorted(checkpoint.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"No .safetensors files under `{checkpoint}`.")
    for shard_idx, path in enumerate(shards):
        with path.open("rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        for name, meta in header.items():
            tensors[name] = {
                "dtype": meta["dtype"],
                "shape": meta["shape"],
                "shard": shard_idx,
                "begin": meta["data_offsets"][0],
                "end": meta["data_offsets"][1],
            }
    return tensors


def parse_blocks(pattern: str) -> list[dict[str, Any]]:
    """One block per mixer sublayer, with at most one feed-forward attached."""
    blocks: list[dict[str, Any]] = []
    for idx, sym in enumerate(pattern):
        if sym in MIXERS:
            blocks.append({"mixer": MIXERS[sym], "mix": idx, "ffn": "none", "ffn_idx": idx})
        elif sym in FFNS and blocks and blocks[-1]["ffn"] == "none":
            blocks[-1]["ffn"] = FFNS[sym]
            # MoE tensors sit under the mixer's sublayer index, dense FFN tensors under their own.
            blocks[-1]["ffn_idx"] = blocks[-1]["mix"] if sym == "E" else idx
        else:
            raise SystemExit(f"Unexpected {sym!r} at position {idx} of hybrid_layer_pattern.")
    return blocks


def expert_buffers(tensors: dict[str, dict[str, Any]], layer: str, num_experts: int) -> list[list[str]]:
    """Bind lists for one MoE layer's expert records, split into file-contiguous runs.

    The checkpoint stores each expert as [w1.weight | w1.weight_scale | w2.weight |
    w2.weight_scale] and the experts of a layer back to back in lexicographic order
    of the expert number. Binding in exactly that order lets the runtime map the
    records straight from the shard; the CPU kernel assumes this order.
    """
    parts = ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")
    runs: list[list[str]] = []
    prev: dict[str, Any] | None = None
    for expert in sorted(range(num_experts), key=str):
        names = [f"{layer}.experts.{expert}.{part}" for part in parts]
        for name in names:
            meta = tensors.get(name)
            if meta is None:
                raise SystemExit(f"Checkpoint lacks `{name}`.")
            if meta["dtype"] != "U8":
                raise SystemExit(f"`{name}` is {meta['dtype']}, expected packed U8.")
        first = tensors[names[0]]
        contiguous = prev is not None and prev["shard"] == first["shard"] and prev["end"] == first["begin"]
        for a, b in zip(names, names[1:]):
            if tensors[a]["shard"] != tensors[b]["shard"] or tensors[a]["end"] != tensors[b]["begin"]:
                raise SystemExit(f"Expert record `{names[0]}` is not contiguous in its shard.")
        if not contiguous:
            runs.append([])
        runs[-1].extend(names)
        prev = tensors[names[-1]]
    if len(runs) > 2:
        raise SystemExit(f"{layer} experts form {len(runs)} runs; at most one split is supported.")
    return runs


class Emitter:
    """Collects manifest sections and the decode call list."""

    def __init__(self, mb: Any, tensors: dict[str, dict[str, Any]], fp8_weights: bool, dense_q8: str = "off") -> None:
        self.mb = mb
        self.tensors = tensors
        self.fp8_weights = fp8_weights
        self.dense_q8 = dense_q8
        self.q8: dict[str, int] = {}  # weight stored one byte a value -> 0 (E4M3 codes) or 1 (integers)
        self.calls: list[dict[str, Any]] = []
        self.weights: set[str] = set()
        self.derive_calls: list[dict[str, Any]] = []
        self.round_ops: set[int] = set()

    def fp8_weight(self, name: str, shape: list[int], stems: list[str]) -> str:
        """BF16 weight snapped at load to the FP8 values the reference serves.

        `stems` are checkpoint names without `.weight`; each ships a
        `.qscale_weight` holding one power-of-two scale per row per 32 inputs.
        """
        if name in self.weights:
            return name
        self.weight(name, "bf16", shape, [f"{s}.weight" for s in stems])
        if not self.fp8_weights:
            return name
        rows, cols = shape
        nblk = rows * cols // 32
        scale = f"src.{name}.qscale"
        for s in stems:
            meta = self.tensors.get(f"{s}.qscale_weight")
            if meta is None or meta["dtype"] != "F32" or meta["shape"][1] * 32 != cols:
                raise SystemExit(f"`{s}.qscale_weight` is missing or not F32 [rows, {cols // 32}].")
        self.mb.add_buffer(scale, {"arena": "vram", "dtype": "f32", "shape": [rows, cols // 32], "kind": "source", "bind": [f"{s}.qscale_weight" for s in stems]})
        op = f"fp8_round_{nblk}"
        if nblk not in self.round_ops:
            self.mb.add_op(op, {"params": ["inout buffer<bf16>@vram", "in buffer<f32>@vram", "u32"], "impl": {"launches": [module_launch("nemo_fp8_round_w", -(-nblk // 256), 256)]}})
            self.round_ops.add(nblk)
        self.derive_calls.append({"label": f"round.{name}", "op": op, "args": [{"buf": name}, {"buf": scale}, {"u32": nblk}]})
        return name

    def dense(self, name: str, shape: list[int], stems: list[str], fp8: bool = False) -> str:
        """The weight of a matrix product: `stems` are checkpoint names without `.weight`.

        `fp8`: the reference serves it in FP8 (see fp8_weight). With `dense_q8`
        it is stored as one byte a value plus one exponent byte per row per 32
        inputs, from the tensors scripts/quantise_dense.py writes: the FP8 ones
        exactly ("fp8"), the others as 8-bit integers too ("all").
        """
        if name in self.weights:
            return name
        rows, cols = shape
        packed = self.dense_q8 == "all" or (self.dense_q8 == "fp8" and fp8 and self.fp8_weights)
        if not packed or cols % 32:
            return self.fp8_weight(name, shape, stems) if fp8 else self.weight(name, "bf16", shape, [f"{s}.weight" for s in stems])
        kind = "e4m3" if fp8 and self.fp8_weights else "int8"
        for s in stems:
            if f"{s}.weight" not in self.tensors:
                raise SystemExit(f"Checkpoint lacks `{s}.weight` (needed by `{name}`).")
        base = f"q8:{kind}:{'|'.join(stems)}"
        for buf_name, tensor, buf_shape in ((name, f"{base}:codes", [rows, cols]), (f"{name}.e", f"{base}:exps", [rows, cols // 32])):
            meta = self.tensors.get(tensor)  # absent until quantise_dense.py has run on this manifest
            if meta is not None and (meta["dtype"] != "U8" or list(meta["shape"]) != buf_shape):
                raise SystemExit(f"`{tensor}` is {meta['dtype']} {meta['shape']}, `{buf_name}` expects U8 {buf_shape}: rerun scripts/quantise_dense.py.")
            self.mb.add_buffer(buf_name, {"arena": "vram", "dtype": "u8", "shape": buf_shape, "kind": "weight", "bind": [tensor]})
        self.weights.add(name)
        self.q8[name] = 0 if kind == "e4m3" else 1
        return name

    def column_records(self, name: str, tnames: list[str], latent: int, hidden: int) -> None:
        """Expert records whose W2 lies by columns, from the tensors of an `expert_buffers` run.

        A product then reads only the columns that meet a nonzero input. The
        tensors come from scripts/quantise_dense.py, as those of `dense` do.
        """
        size = hidden * latent // 2 + hidden // 32 * latent
        bind: list[str] = []
        for i in range(0, len(tnames), 4):
            cols = f"cols:{tnames[i + 2].removesuffix('.weight')}"
            meta = self.tensors.get(cols)
            if meta is not None and (meta["dtype"] != "U8" or list(meta["shape"]) != [size]):
                raise SystemExit(f"`{cols}` is {meta['dtype']} {meta['shape']}, expected U8 {[size]}: rerun scripts/quantise_dense.py.")
            bind += [tnames[i], tnames[i + 1], cols]
        self.mb.add_buffer(name, {"arena": "ram_exp", "dtype": "u8", "shape": [len(tnames) // 4, 2 * size], "kind": "weight", "bind": bind})
        self.weights.add(name)

    def weight(self, name: str, dtype: str, shape: list[int], bind: list[str], arena: str = "vram") -> str:
        if name in self.weights:
            return name
        want = {"bf16": "BF16", "f32": "F32", "u8": "U8"}[dtype]
        elems = 0
        for tname in bind:
            meta = self.tensors.get(tname)
            if meta is None:
                raise SystemExit(f"Checkpoint lacks `{tname}` (needed by `{name}`).")
            if meta["dtype"] != want:
                raise SystemExit(f"`{tname}` is {meta['dtype']}, `{name}` expects {want}.")
            count = 1
            for d in meta["shape"]:
                count *= d
            elems += count
        declared = 1
        for d in shape:
            declared *= d
        if elems != declared:
            raise SystemExit(f"`{name}` declares {declared} elements but binds {elems}.")
        self.mb.add_buffer(name, {"arena": arena, "dtype": dtype, "shape": shape, "kind": "weight", "bind": bind})
        self.weights.add(name)
        return name

    def call(self, label: str, op: str, args: list[dict[str, Any]], **extra: Any) -> None:
        self.calls.append({"label": label, "op": op, **extra, "args": args})


def buf(name: str, offset: int = 0) -> dict[str, Any]:
    return {"buf": name, "offset": offset} if offset else {"buf": name}


def u32(value: int) -> dict[str, Any]:
    return {"u32": int(value)}


def f32(value: float) -> dict[str, Any]:
    return {"f32": float(value)}


def module_launch(entry: str, grid: int, block: int) -> dict[str, Any]:
    return {"module": "nemo_core", "entry": entry, "grid": [grid, 1, 1], "block": [block, 1, 1]}


def build_manifest(
    mb: Any,
    *,
    params: dict[str, Any],
    tensors: dict[str, dict[str, Any]],
    build_index: dict[str, Any],
    max_context: int,
    num_blocks: int | None,
    act_quant: bool,
    fp8_kv: bool,
    fp8_weights: bool,
    pin_experts: bool = False,
    max_tokens: int = 1,
    dsa_topk: int | None = None,
    cache_slots: int = 0,
    dense_q8: str = "off",
    fetch_ahead: bool = False,
    spec_tokens: int = 0,
    expert_cols: bool = False,
) -> dict[str, Any]:
    mods = build_index.get("modules", {})
    for req in ("nemo_core", "nemo_moe_cpu"):
        if req not in mods:
            raise SystemExit(f"Module `{req}` missing from build_index.json; run `scripts/build.py` first.")

    dim = int(params["dim"])
    vocab = int(params["vocab_size"])
    eps = float(params["norm_eps"])
    wide = params["residual"]["wide_residual"]
    nres = int(wide["num_residuals"])
    max_forget = float(wide["retention"]["max_forget"])
    clamp = float(params["squared_relu_tanh_clamp_scale"])
    dense_hidden = int(params["hidden_dim"])
    moe = params["moe"]
    n_exp, top_k = int(moe["num_experts"]), int(moe["num_experts_per_tok"])
    latent, ehid = int(moe["expert_latent_dim"]), int(moe["expert_hidden_dim"])
    shared_hidden = ehid * int(moe["num_shared_experts"])
    routed_scale = float(moe["routed_scale"])
    if moe["router_bias_space"] != "score":
        raise SystemExit("Only router_bias_space = 'score' is implemented.")
    gdp = params["gdp"]
    kh, vh = int(gdp["n_qk_heads"]), int(gdp["n_v_heads"])
    kd, vd, nh = int(gdp["qk_head_dim"]), int(gdp["v_head_dim"]), int(gdp["num_householder"])
    if kh != vh or int(gdp["conv_kernel_size"]) != 4:
        raise SystemExit("GDP kernels assume equal key/value head counts and a conv kernel of 4.")
    q_dim, k_dim, v_dim, gate_dim = kh * kd, kh * nh * kd, vh * nh * vd, vh * vd
    cdim = q_dim + k_dim + v_dim
    heads, head_dim = int(params["n_heads"]), int(params["head_dim"])
    dsa_q = heads * head_dim
    dsa = params["dsa"]
    # Sparse attention attends the `topk` best cached tokens as ranked by each
    # layer's indexer; up to `topk` tokens of context that is every token.
    topk = int(dsa_topk if dsa_topk is not None else dsa["topk"])
    iheads, ihd, ieps = int(dsa["n_heads"]), int(dsa["head_dim"]), float(dsa["norm_eps"])
    use_index = max_context > topk
    score_tokens = min(1024, SCORE_VALUES // max_context)
    if kd > 128 or kd % 8 or heads % 4:
        raise SystemExit("Kernel limits: GDP key dim <= 128 and a multiple of 8, attention heads a multiple of 4.")
    if head_dim != 256 or n_exp > 512 or top_k > 16 or topk > 2048 or ihd != 128 or iheads > 8:
        raise SystemExit("Kernel limits: head_dim 256, at most 512 experts, top_k <= 16, dsa topk <= 2048, index head 128.")
    if ehid != 4096 or latent % 256 or latent > 768:
        raise SystemExit("GPU expert kernels assume expert hidden 4096 and a latent of at most 768, a multiple of 256.")
    gpu_prefill = pin_experts and max_tokens > 1
    if max_tokens > 1 and not pin_experts:
        raise SystemExit("Chunked prefill needs the experts readable by the GPU: use topology `uva`.")
    # The pool holds the decode cache. A prefill chunk borrows its tail: SCRATCH_SLOTS slots for the
    # records of the layer at hand and, with `fetch_ahead`, as many for the next layer's, which are
    # copied meanwhile. The tail parts are buffers of their own because the verifier checks
    # concurrent access per buffer.
    regions = (2 if fetch_ahead else 1) if gpu_prefill else 0
    pool_slots = max(int(cache_slots), regions * SCRATCH_SLOTS) if pin_experts else 0
    base_slots = pool_slots - regions * SCRATCH_SLOTS
    if cache_slots and not pin_experts:
        raise SystemExit("The VRAM expert cache needs the experts readable by the GPU: use topology `uva`.")
    if pool_slots > 8192:
        raise SystemExit("Kernel limit: at most 8192 expert cache slots.")

    # K rows in a speculative step; the MTP layer is kept up to date by every program then.
    spec_k = int(spec_tokens) if spec_tokens > 1 else 0
    if spec_k and (not gpu_prefill or not pool_slots or num_blocks is not None):
        raise SystemExit("Speculative decoding needs the whole model, topology `uva`, chunked prefill and an expert cache.")
    if spec_k > 4:
        raise SystemExit("Kernel limit: at most 4 tokens in a speculative step.")
    rows_max = max(spec_k, 1)  # rows of the buffers a step without chunks uses

    blocks = parse_blocks(params["hybrid_layer_pattern"])
    if num_blocks is not None:
        blocks = blocks[:num_blocks]
    gdp_blocks = [b for b in blocks if b["mixer"] == "gdp"]
    dsa_blocks = [b for b in blocks if b["mixer"] == "dsa"]
    moe_blocks = [b for b in blocks if b["ffn"] == "moe"]
    # The MTP layer comes after the trunk's in the expert cache and in the KV buffers.
    moe_layers, dsa_layers = len(moe_blocks) + (1 if spec_k else 0), len(dsa_blocks) + (1 if spec_k else 0)
    byte_layers, kv_row8 = (len(dsa_blocks) if fp8_kv else 0), head_dim + 16

    def kv_cache(di: int) -> tuple[dict[str, Any], dict[str, Any], bool]:
        """K and V cache rows of attention layer `di` (the MTP layer last), and whether they are bytes."""
        if di < byte_layers:
            off = di * max_context * kv_row8
            return buf("st.dsa_k8", off), buf("st.dsa_v8", off), True
        off = (di - byte_layers) * max_context * head_dim * 2
        return buf("st.dsa_k", off), buf("st.dsa_v", off), False
    rec_bytes = 2 * (ehid * latent // 2) + ehid * latent // 32 + latent * ehid // 32

    mb.set_moe(num_experts_per_layer=n_exp, top_k=top_k)
    # Reasoning arrives inline between [THINK] and [/THINK]. Mistral's
    # [TOOL_CALLS]name[ARGS]{json} format matches none of the runtime's tool parsers.
    mb.set_chat(tool_parser="none", reasoning_parser="think_tags", reasoning_open="[THINK]", reasoning_close="[/THINK]")
    mb.add_constant("DIM", dim)
    mb.add_constant("VOCAB", vocab)
    mb.add_calib("CPU_WORKERS", {"dtype": "u32", "default": 5, "min": 1, "max": 128, "role": "cpu_workers"})

    mb.add_arena("vram", {"tier": "vram_static"})
    mb.add_arena(
        "ram_pool",
        {"tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill", "respect_ram_budget": True},
    )
    mb.add_arena(
        "ram_exp",
        {"tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "pin_after_fill" if pin_experts else "none", "respect_ram_budget": True},
    )
    mb.add_arena("mailbox", {"tier": "host_mapped", "numa": "gpu_local", "coherent": True})

    tok_buckets = sorted({b for b in (1, rows_max, 16, 64, 256, 512, 1024, 2048, max_tokens) if b <= max_tokens})
    mb.add_var("tokens", {"max": max_tokens, "role": "total_tokens", "graph_mode": "bucket", "buckets": tok_buckets})
    mb.add_var("seqs", {"max": 1, "role": "num_seqs", "graph_mode": "update_node"})
    ctx_buckets = sorted({b for b in (256, 512, 1024, 2048, 8192, 32768, 131072, max_context) if b <= max_context})
    mb.add_var("max_ctx", {"max": max_context, "role": "max_context", "graph_mode": "update_node", "buckets": ctx_buckets})

    for name in ("nemo_core", "nemo_moe_cpu"):
        m = mods[name]
        mb.add_module(name, {"target": m["target"], "source": m["artifact_filename"], "sha256": m["sha256"]})

    if dense_q8 not in ("off", "fp8", "all"):
        raise SystemExit(f"dense_q8 must be off, fp8 or all, not `{dense_q8}`.")
    em = Emitter(mb, tensors, fp8_weights, dense_q8)

    def work(name: str, dtype: str, shape: list[Any], **extra: Any) -> str:
        mb.add_buffer(name, {"arena": "vram", "dtype": dtype, "shape": shape, "kind": "workspace", **extra})
        return name

    def per_tokens(rows: Any, n: int, per_block: int) -> Any:
        """Grid size covering `rows * n` items at `per_block` a block; `rows` is a number or "tokens"."""
        return {"ceil_div": [{"mul": ["tokens", n]}, per_block]} if rows == "tokens" else -(-rows * n // per_block)

    # ---- serving-protocol buffers --------------------------------------
    mb.add_buffer("token_ids", {"arena": "vram", "dtype": "i64", "shape": ["tokens"], "kind": "input", "fill": "input_tokens"})
    mb.add_buffer("position", {"arena": "vram", "dtype": "i32", "shape": ["tokens"], "kind": "input", "fill": "position"})
    # [0, number of real tokens]: a chunk shorter than its bucket is padded.
    mb.add_buffer("cu_seqlens", {"arena": "vram", "dtype": "i32", "shape": [2], "kind": "input", "fill": "cu_seqlens"})
    mb.add_buffer("logits", {"arena": "vram", "dtype": "f32", "shape": [1, "VOCAB"], "kind": "output", "fill": "logits"})

    # ---- workspaces ----------------------------------------------------
    work("streams", "bf16", ["tokens", nres, "DIM"])
    for name in ("x_mix", "x_q", "mix_out", "hidden"):
        work(name, "bf16", ["tokens", "DIM"])
    work("hidden_last", "bf16", [1, "DIM"])
    if gdp_blocks:
        work("gdp_qkvg", "bf16", ["tokens", cdim + gate_dim])
        work("gdp_db", "bf16", ["tokens", vh * (1 + nh)])
        work("gdp_conv", "bf16", ["tokens", cdim])
        work("gdp_o", "bf16", ["tokens", gate_dim])
        work("gdp_prep", "f32", ["tokens", vh, 8])
        mb.add_buffer("st.gdp_conv", {"arena": "vram", "dtype": "bf16", "shape": [len(gdp_blocks), 3, cdim], "kind": "carry"})
        mb.add_buffer("st.gdp_h", {"arena": "vram", "dtype": "f32", "shape": [len(gdp_blocks), vh, vd, kd], "kind": "carry"})
    if dsa_blocks:
        work("dsa_qkv", "bf16", ["tokens", dsa_q + 2 * head_dim])
        work("dsa_o", "bf16", ["tokens", dsa_q])
        work("dsa_oq", "bf16", ["tokens", dsa_q])
        work("dsa_sel", "i32", ["tokens", topk])
        # FP8 caches hold a byte a value plus an exponent byte per 128 (the reference's FP8
        # cache row); the MTP layer's cache, which is not FP8, stays BF16.
        if byte_layers:
            for name in ("st.dsa_k8", "st.dsa_v8"):
                mb.add_buffer(name, {"arena": "vram", "dtype": "u8", "shape": [byte_layers, max_context, kv_row8], "kind": "carry"})
        if dsa_layers > byte_layers:
            for name in ("st.dsa_k", "st.dsa_v"):
                mb.add_buffer(name, {"arena": "vram", "dtype": "bf16", "shape": [dsa_layers - byte_layers, max_context, head_dim], "kind": "carry"})
        if use_index:
            # index keys as the reference's FP8 rows: ihd codes, an exponent byte, padding
            mb.add_buffer("st.dsa_i", {"arena": "vram", "dtype": "u8", "shape": [dsa_layers, max_context, ihd + 16], "kind": "carry"})
            work("idx_x", "bf16", ["tokens", "DIM"])
            work("idx_xq", "bf16", ["tokens", "DIM"])
            work("idx_q", "bf16", ["tokens", iheads * ihd])
            work("idx_kw", "bf16", ["tokens", ihd + iheads])
            work("idx_score", "f32", [min(max_tokens, score_tokens), max_context])
        work("dsa_prob", "f32", [rows_max, topk, heads])
    if any(b["ffn"] != "none" for b in blocks):
        hid = max([dense_hidden] * any(b["ffn"] == "dense" for b in blocks) + [shared_hidden] * bool(moe_blocks))
        work("x_ffn", "bf16", ["tokens", "DIM"])
        work("ffn_h", "bf16", ["tokens", hid])
        work("ffn_hq", "bf16", ["tokens", hid])
        work("ffn_out", "bf16", ["tokens", "DIM"])
    if moe_blocks:
        work("x_sc", "bf16", ["tokens", "DIM"])
        work("router_logits", "f32", ["tokens", n_exp])
        work("moe_latent", "bf16", ["tokens", latent])
        work("routed_n", "bf16", ["tokens", latent])
        work("routed_up", "bf16", ["tokens", "DIM"])
        for name in ("mb.ready", "mb.done"):
            mb.add_buffer(name, {"arena": "mailbox", "dtype": "u64", "shape": [1], "align": 64, "reset_before_exec": 0, "kind": "workspace"})
        # One decode step's work for the CPU: latent inputs, the experts it has to
        # evaluate per token (-1: none) and their outputs, one row per pair.
        mb.add_buffer("mb.x", {"arena": "mailbox", "dtype": "f32", "shape": [rows_max, latent], "align": 64, "kind": "workspace"})
        mb.add_buffer("mb.ids", {"arena": "mailbox", "dtype": "i32", "shape": [rows_max, PAIR_STRIDE], "align": 64, "kind": "workspace"})
        mb.add_buffer("mb.y", {"arena": "mailbox", "dtype": "f32", "shape": [rows_max, top_k, latent], "align": 64, "kind": "workspace"})
        work("pair_id", "i32", ["tokens", PAIR_STRIDE])
        work("pair_slot", "i32", ["tokens", PAIR_STRIDE])
        work("pair_w", "f32", ["tokens", PAIR_STRIDE])
        work("routed_y", "f32", ["tokens", latent])
        # The expert cache: all zeros is the empty cache, so a reset that does not
        # preserve it needs no init call. See nemo_moe_cache in nemo_core.cu.
        keep = {"arena": "vram", "kind": "carry", "preserve_on_reset": True}
        mb.add_buffer("exp.map", {**keep, "dtype": "i32", "shape": [moe_layers, n_exp]})
        mb.add_buffer("exp.freq", {**keep, "dtype": "f32", "shape": [moe_layers, n_exp]})
        mb.add_buffer("exp.owner", {**keep, "dtype": "i32", "shape": [max(pool_slots, 1)], "fill": "cache_slot_owner"})
        work("exp_req", "i32", [PROMOTE_MAX, 2])
        if pool_slots:
            mb.add_buffer("exp.rank", {"arena": "vram", "dtype": "i32", "shape": [n_exp], "kind": "carry"})
            mb.add_buffer("exp.pool", {**keep, "dtype": "u8", "shape": [max(base_slots, 1), rec_bytes]})
            for r in range(regions):
                mb.add_buffer(f"exp.scratch{r}", {**keep, "dtype": "u8", "shape": [SCRATCH_SLOTS, rec_bytes]})
            work("moe_latent_q", "bf16", ["tokens", latent])
            work("exp_hid", "bf16", [min(max_tokens * top_k, PART_PAIRS), ehid])
            work("exp_ypair", "f32", ["tokens", top_k, latent])
        if gpu_prefill:
            work("exp_need", "u32", [n_exp])
            work("exp_order", "i32", ["tokens", top_k])
            work("exp_batch", "i32", [-(-max_tokens * top_k // PART_PAIRS), -(-PART_PAIRS // TILE_PAIRS) + n_exp + 1, 4])
            work("exp_fill", "i32", [regions * SCRATCH_SLOTS, 4])

    if spec_k:
        mb.add_buffer("output_tokens", {"arena": "vram", "dtype": "i64", "shape": [max_tokens], "kind": "output", "fill": "output_tokens"})
        mb.add_buffer("accepted_count", {"arena": "vram", "dtype": "i32", "shape": [1], "kind": "output", "fill": "accepted_count"})
        work("spec_ids", "i64", [spec_k])
        for name in ("spec_real", "spec_draft", "spec_accepted"):  # [0, tokens], as cu_seqlens
            work(name, "i32", [2])
        work("spec_prob", "f32", [1])
        work("spec_logits", "f32", [spec_k, "VOCAB"])
        work("spec_best", "f32", [spec_k, -(-vocab // 4096), 2])
        work("spec_keep_conv", "bf16", [len(gdp_blocks), 3 + spec_k - 1, cdim])
        work("spec_keep_h", "f32", [len(gdp_blocks), spec_k - 1, vh, vd, kd])
        work("draft_logits", "f32", [1, DRAFT_VOCAB])
        work("mtp_in", "bf16", ["tokens", 2 * dim])
        work("mtp_x", "bf16", ["tokens", "DIM"])
        work("mtp_out", "bf16", [1, "DIM"])
        # The trunk's output for the last token, which the MTP layer reads beside the next one.
        mb.add_buffer("st.mtp_h", {"arena": "vram", "dtype": "bf16", "shape": [1, "DIM"], "kind": "carry"})

    # ---- ops -------------------------------------------------------------
    bf, fl, iv = "buffer<bf16>@vram", "buffer<f32>@vram", "buffer<i32>@vram"
    mb.add_op("gemm", {"params": [f"in {bf}", f"in {bf}", f"out {bf}", "u32", "u32", "u32"], "impl": {"launches": [{"entry": "extern:cublaslt_bf16_tn"}]}})
    mb.add_op("gemm_f32", {"params": [f"in {bf}", f"in {bf}", f"out {fl}", "u32", "u32", "u32"], "impl": {"launches": [{"entry": "extern:cublaslt_bf16_tn_f32"}]}})

    def launch(entry: str, grid: Any, block: int, min_tokens: int = 1, max_toks: int | None = None) -> dict[str, Any]:
        doc = {"module": "nemo_core", "entry": entry, "grid": grid if isinstance(grid, list) else [grid, 1, 1], "block": [block, 1, 1]}
        if min_tokens > 1 or max_toks is not None:  # only for chunks of this many tokens
            doc["when"] = {"var": "tokens", **({"min": min_tokens} if min_tokens > 1 else {}), **({"max": max_toks} if max_toks is not None else {})}
        return doc

    # Ops whose grid depends on the number of rows: "tokens" in a prompt chunk, a fixed number in
    # the other programs. `rop` gives the op for the program being emitted, declaring it when new.
    row_ops: dict[str, tuple[list[str], Callable[[Any], dict[str, Any]]]] = {}
    declared: set[str] = set()
    rows: Any = "tokens"

    def rop(name: str) -> str:
        full = name if rows == "tokens" else f"{name}_x{rows}"
        if full not in declared:
            op_params, impl = row_ops[name]
            mb.add_op(full, {"params": op_params, "impl": {"launches": [impl(rows)]}})
            declared.add(full)
        return full

    row_ops["embed_wide"] = (
        ["in buffer<i64>@vram", f"in {iv}", "in buffer<bf16>@ram_pool", f"out {bf}", "u32", "u32", "u32", "u32", "u32"],
        lambda n: launch("nemo_embed_wide", per_tokens(n, dim, 256), 256),
    )
    row_ops["wide_read"] = ([f"in {bf}", f"in {bf}", f"in {bf}", f"out {bf}", "u32", "u32", "f32"], lambda n: launch("nemo_wide_read", n, 512))
    row_ops["wide_write"] = (
        [f"inout {bf}", f"in {bf}", f"in {bf}", f"in {bf}", f"in {bf}", "u32", "u32", "f32", "u32", "u32"],
        lambda n: launch("nemo_wide_write", per_tokens(n, dim, 256), 256),
    )
    mb.add_op("gather_last", {"params": [f"in {bf}", f"out {bf}", "u32", f"in {iv}"], "impl": {"launches": [launch("nemo_gather_last", -(-dim // 256), 256)]}})

    def act_op(n: int) -> str:
        if n % 32:
            raise SystemExit(f"act_quant width {n} is not a multiple of 32.")
        row_ops[f"act_quant_{n}"] = ([f"in {bf}", f"out {bf}", "u32", "f32", "u32", "u32"], lambda r: launch("nemo_act_quant", per_tokens(r, n // 32, 128), 128))
        return rop(f"act_quant_{n}")

    q_mode = 2 if act_quant else 0

    def quantise(label: str, src: str, dst: str, n: int, act: bool = False) -> str:
        """Emit act and/or MXFP8 quantisation; returns the buffer holding the result."""
        mode = (1 if act else 0) | q_mode
        if mode == 0:
            return src
        em.call(label, act_op(n), [buf(src), buf(dst), u32(n), f32(clamp), u32(mode), n_rows()])
        return dst

    def n_rows() -> dict[str, Any]:
        return {"var": "tokens"} if rows == "tokens" else u32(rows)

    cu = buf("cu_seqlens")
    if gdp_blocks:
        mb.add_op("zero_bf16", {"params": [f"out {bf}", "u32"], "impl": {"launches": [launch("nemo_zero_u32", -(-(len(gdp_blocks) * 3 * cdim // 2) // 256), 256)]}})
        mb.add_op("zero_f32", {"params": [f"out {fl}", "u32"], "impl": {"launches": [launch("nemo_zero_u32", -(-(len(gdp_blocks) * vh * vd * kd) // 256), 256)]}})
        row_ops["gdp_conv"] = (
            [f"in {bf}", f"inout {bf}", f"in {bf}", f"out {bf}", "u32", "u32", f"in {iv}"],
            lambda n: launch("nemo_gdp_conv", [-(-cdim // 256), per_tokens(n, 1, CONV_TOKENS), 1], 256),
        )
        recur_params = [f"in {bf}", f"in {bf}", f"in {bf}", f"in {bf}", f"inout {fl}", f"in {bf}", f"in {bf}", f"out {bf}", "u32", "u32", "u32", "u32", "f32", "u32", f"in {iv}"]
        mb.add_op("gdp_recur", {"params": recur_params, "impl": {"launches": [launch("nemo_gdp_recur", vh, vd * 8)]}})
        if spec_k:
            conv = launch("nemo_gdp_conv_keep", -(-cdim // 256), 256)
            mb.add_op("gdp_conv_keep", {"params": [f"in {bf}", f"inout {bf}", f"in {bf}", f"out {bf}", f"out {bf}", "u32", "u32", f"in {iv}"], "impl": {"launches": [conv]}})
            mb.add_op("gdp_recur_keep", {"params": [*recur_params[:5], f"out {fl}", *recur_params[5:]], "impl": {"launches": [launch("nemo_gdp_recur_keep", vh, vd * 8)]}})
        if gpu_prefill:
            if kd != 128 or vd % 32 or nh != 3:
                raise SystemExit("The chunked GDP kernels assume a key dim of 128, 3 reflections and a value dim that is a multiple of 32.")
            if max_tokens > CONV_TOKENS:
                state = launch("nemo_gdp_conv_state", -(-cdim // 256), 256, min_tokens=CONV_TOKENS + 1)
                mb.add_op("gdp_conv_state", {"params": [f"in {bf}", f"inout {bf}", "u32", "u32", f"in {iv}"], "impl": {"launches": [state]}})
            mb.add_op("gdp_prep", {"params": [f"in {bf}", f"in {bf}", f"in {bf}", f"in {bf}", f"out {fl}", "u32", "u32", "u32", "u32", f"in {iv}"], "impl": {"launches": [launch("nemo_gdp_prep", per_tokens("tokens", vh, 8), 256)]}})
            mb.add_op(
                "gdp_scan",
                {
                    "params": [f"in {bf}", f"in {fl}", f"inout {fl}", f"in {bf}", f"out {bf}", "u32", "u32", "u32", "u32", "u32", f"in {iv}"],
                    "impl": {"launches": [launch("nemo_gdp_scan", -(-vh * vd // 8), 64)]},
                },
            )
            mb.add_op("gdp_norm", {"params": [f"inout {bf}", f"in {bf}", "u32", "u32", "f32", f"in {iv}"], "impl": {"launches": [launch("nemo_gdp_norm", per_tokens("tokens", vh, 8), 256)]}})
    if dsa_blocks:
        row_ops["dsa_append"] = ([f"in {bf}", f"inout {bf}", f"inout {bf}", f"in {iv}", "u32", "u32", "u32", "u32", f"in {iv}"], lambda n: launch("nemo_dsa_append", n, 32))
        u8c = "buffer<u8>@vram"
        row_ops["dsa_append8"] = ([f"in {bf}", f"inout {u8c}", f"inout {u8c}", f"in {iv}", "u32", "u32", "u32", f"in {iv}"], lambda n: launch("nemo_dsa_append8", n, 32))
        row_ops["dsa_score8"] = (
            [f"in {bf}", f"in {u8c}", f"in {iv}", f"out {fl}", "u32", "u32", f"in {iv}", f"in {iv}", "u32"],
            lambda n: launch("nemo_dsa_score1_8", [-(-topk // 64), n, 1], 256),
        )
        row_ops["dsa_value8"] = (
            [f"in {fl}", f"in {u8c}", f"in {iv}", f"out {bf}", "u32", f"in {iv}", f"in {iv}", "u32"],
            lambda n: launch("nemo_dsa_value1_8", [head_dim // 32, n, 1], 256),
        )
        if heads != 16:
            raise SystemExit("The attention kernels assume 16 query heads.")
        row_ops["dsa_score"] = (
            [f"in {bf}", f"in {bf}", f"in {iv}", f"out {fl}", "u32", "u32", f"in {iv}", f"in {iv}", "u32"],
            lambda n: launch("nemo_dsa_score1", [-(-topk // 64), n, 1], 256),
        )
        row_ops["dsa_soft"] = ([f"inout {fl}", f"in {iv}", "u32", f"in {iv}", "u32"], lambda n: launch("nemo_dsa_soft1", [heads // 4, n, 1], 512))
        row_ops["dsa_value"] = (
            [f"in {fl}", f"in {bf}", f"in {iv}", f"out {bf}", "u32", f"in {iv}", f"in {iv}", "u32"],
            lambda n: launch("nemo_dsa_value1", [head_dim // 32, n, 1], 256),
        )
        if gpu_prefill and not byte_layers:  # the trunk's layers in prompt chunks; the MTP layer is never chunked
            mb.add_op(
                "dsa_chunk",
                {
                    "params": [f"in {bf}", f"in {bf}", f"in {bf}", f"in {iv}", f"out {bf}", "u32", "u32", f"in {iv}", f"in {iv}", "u32"],
                    "impl": {"launches": [launch("nemo_dsa_chunk", "tokens", 256)]},
                },
            )
        if gpu_prefill and byte_layers:
            mb.add_op(
                "dsa_chunk8",
                {
                    "params": [f"in {bf}", f"in {u8c}", f"in {u8c}", f"in {iv}", f"out {bf}", "u32", "u32", f"in {iv}", f"in {iv}", "u32"],
                    "impl": {"launches": [launch("nemo_dsa_chunk8", "tokens", 256)]},
                },
            )
        if use_index:
            row_ops["layernorm"] = ([f"in {bf}", f"in {bf}", f"out {bf}", "u32", "f32"], lambda n: launch("nemo_layernorm", n, 1024))
            row_ops["idx_append"] = ([f"in {bf}", f"in {bf}", f"inout {u8c}", f"in {iv}", "u32", "u32", "u32", "f32", f"in {iv}"], lambda n: launch("nemo_idx_append", n, ihd))
            if iheads != 4 or ihd != 128:
                raise SystemExit("nemo_idx_score_tc assumes 4 index heads of 128.")

            # score_tokens tokens of a chunk a pass: the scores take max_context values a token.
            def pass_rows(n: Any) -> Any:
                return score_tokens if n == "tokens" and max_tokens > score_tokens else n  # the kernels stop at the chunk's end

            for i in range(-(-max_tokens // score_tokens)):
                score_params = [f"in {bf}", f"in {bf}", f"in {u8c}", f"in {iv}", f"out {fl}", "u32", "u32", "u32", "u32", "u32", f"in {iv}", "u32"]
                row_ops[f"idx_score_{i}"] = (
                    score_params,
                    lambda n, i=i: launch("nemo_idx_score", [-(-max_context // 256), pass_rows(n), 1], 256, min_tokens=i * score_tokens + 1),
                )
                # prompt chunks: the same scores on the tensor cores
                row_ops[f"idx_score_tc_{i}"] = (
                    score_params,
                    lambda n, i=i: launch(
                        "nemo_idx_score_tc",
                        [-(-max_context // 128), {"ceil_div": [pass_rows(n), 16]} if pass_rows(n) == "tokens" else -(-pass_rows(n) // 16), 1],
                        128,
                        min_tokens=i * score_tokens + 1,
                    ),
                )
                row_ops[f"idx_select_{i}"] = (
                    [f"in {fl}", f"in {iv}", f"out {iv}", "u32", "u32", f"in {iv}", "u32"],
                    lambda n, i=i: launch("nemo_idx_select", pass_rows(n), 1024, min_tokens=i * score_tokens + 1),
                )

    expert_bufs: list[str] = []
    slot_bufs: list[tuple[str, str, int]] = []  # per MoE slot: first buffer, second buffer, records in the first
    splits: list[tuple[int, int]] = []  # MoE slots whose records lie in two buffers, records in the first
    if moe_blocks:
        mb_f, mb_i, mb_u = "buffer<f32>@mailbox", "buffer<i32>@mailbox", "buffer<u64>@mailbox"
        u8v, u8h, uv = "buffer<u8>@vram", "buffer<u8>@ram_exp", "buffer<u32>@vram"
        # Always all rows of the CPU worker's mailbox: rows behind the step's tokens are marked empty.
        mb.add_op(
            "moe_route_dec",
            {
                "params": [f"in {fl}", f"in {fl}", f"in {bf}", f"in {iv}", f"out {iv}", f"out {iv}", f"out {fl}", f"out {mb_f}", f"out {mb_i}", "u32", "u32", "u32", "f32", "u32", f"in {iv}"],
                "impl": {"launches": [launch("nemo_moe_route_dec", rows_max, 512)]},
            },
        )
        mb.add_op(
            "moe_cache",
            {
                "params": [f"in {iv}", f"inout {iv}", f"inout {mb_i}", f"in {iv}", f"inout {iv}", f"inout {iv}", f"inout {fl}", f"out {iv}", f"out {mb_u}", f"out {mb_u}", "u32", "u32", "u32", "u32", "u32", "f32", "f32", "u32"],
                "impl": {"launches": [launch("nemo_moe_cache", 1, 512)]},
            },
        )
        mb.add_op("moe_wait", {"params": [f"in {mb_u}"], "impl": {"launches": [{"entry": "memop:wait_u64_ge", "args": [{"param": 0}, {"u64": 1}]}]}})
        row_ops["exp_sum_mix"] = (
            [f"in {fl}", f"in {mb_f}", f"in {iv}", f"in {iv}", f"in {fl}", f"out {fl}", "u32", "u32", "u32", "u32"],
            lambda n: launch("nemo_exp_sum_mix", per_tokens(n, latent, 256), 256),
        )
        row_ops["rms_f32_v"] = ([f"in {fl}", f"in {bf}", f"out {bf}", "u32", "f32"], lambda n: launch("nemo_rms_f32", n, 256))
        if pool_slots:
            mb.add_op("lex_lut", {"params": [f"out {iv}", "u32"], "impl": {"launches": [launch("nemo_lex_lut", -(-n_exp // 256), 256)]}})
            row_ops["exp_w1_one"] = (
                [f"in {u8v}", f"in {u8v}", f"in {u8v}", f"in {iv}", f"in {bf}", f"out {bf}", "u32", "u32", "u32", "u32", "u32", "u32", "u32"],
                lambda n: launch("nemo_exp_w1_one", [ehid // EXP_ROWS, n * top_k, 1], 512),
            )
            row_ops["exp_w2_one"] = (
                [f"in {u8v}", f"in {u8v}", f"in {u8v}", f"in {iv}", f"in {bf}", f"out {fl}", "u32", "u32", "u32", "u32", "u32", "u32"],
                lambda n: launch("nemo_exp_w2_cols_one", [latent // 256, n * top_k, 1], 128) if expert_cols else launch("nemo_exp_w2_one", [latent // EXP_ROWS, n * top_k, 1], 512),
            )
            mb.add_op(
                "exp_promote",
                {
                    "params": [f"in {u8h}", f"in {u8h}", f"inout {u8v}", f"inout {u8v}", f"inout {u8v}", f"in {iv}", "u32", "u32", "u32"],
                    "impl": {"launches": [launch("nemo_exp_promote", [PROMOTE_BLOCKS, PROMOTE_MAX, 1], 256)]},
                },
            )

        expert_layers = [(f"layers.{b['ffn_idx']}", str(b["ffn_idx"])) for b in moe_blocks] + ([("mtp_layers.0", "mtp")] if spec_k else [])
        for slot, (layer, short) in enumerate(expert_layers):
            runs = expert_buffers(tensors, layer, n_exp)
            if len(runs) == 2:
                splits.append((slot, len(runs[0]) // 4))
            names = []
            for part, tnames in enumerate(runs):
                name = f"ram.exp.{short}" + ("" if len(runs) == 1 else "ab"[part])
                if expert_cols:
                    em.column_records(name, tnames, latent, ehid)
                else:
                    em.weight(name, "u8", [len(tnames) // 4, rec_bytes], tnames, arena="ram_exp")
                expert_bufs.append(name)
                names.append(name)
            slot_bufs.append((names[0], names[-1], len(runs[0]) // 4))
        if len(expert_bufs) > MAX_EXPERT_BUFS:
            raise SystemExit(f"{len(expert_bufs)} expert buffers exceed the kernel's {MAX_EXPERT_BUFS} slots.")
        if len(splits) > 2:
            raise SystemExit("More than two MoE layers straddle a shard boundary.")
        splits += [(0xFFFFFFFF, 0)] * (2 - len(splits))
        split_fields = [s for s, _ in splits] + [n for _, n in splits]
        nb = len(expert_bufs)
        fields = [{"at": 8 * i, "param": i} for i in range(nb)]
        base = 8 * MAX_EXPERT_BUFS
        fields += [{"at": base + 8 * i, "param": nb + i} for i in range(4)]  # x, ids, y, watch_value
        scalars = [latent, ehid, top_k, n_exp, *split_fields, (1 if act_quant else 0) | (2 if expert_cols else 0), rows_max]
        fields += [{"at": base + 32 + 4 * i, "u32": v} for i, v in enumerate(scalars)]
        mb.add_op(
            "moe_cpu",
            {
                "params": ["in buffer<u8>@ram_exp"] * nb + [f"in {mb_f}", f"in {mb_i}", f"out {mb_f}", "u64"],
                "impl": {"launches": [{"module": "nemo_moe_cpu", "entry": "nemo_moe_routed", "params": [f"bytes<{CPU_ARGS_BYTES}>"], "args": [{"pack": {"size": CPU_ARGS_BYTES, "fields": fields}}]}]},
            },
        )
        mb.add_worker(
            "moe_worker",
            {
                "device": "cpu",
                "numa": "gpu_local",
                "threads": {"calib": "CPU_WORKERS"},
                "spin_budget": 32768,
                "watch": {"buf": "mb.ready", "mode": "nonzero_u64", "clear_on_ack": True},
                "reads": expert_bufs + ["mb.x", "mb.ids"],
                "writes": ["mb.y"],
                "op": "moe_cpu",
                "args": [{"buf": b} for b in expert_bufs] + [{"buf": "mb.x"}, {"buf": "mb.ids"}, {"buf": "mb.y"}, {"watch_value": True}],
                "signal": {"buf": "mb.done", "mode": "store_release_u64", "value": 1},
            },
        )
        if gpu_prefill:
            scratch_slots = regions * SCRATCH_SLOTS
            mb.add_op("cache_release", {"params": [f"inout {iv}", f"inout {iv}", "u32", "u32"], "impl": {"launches": [launch("nemo_cache_release", -(-scratch_slots // 256), 256)]}})
            mb.add_op("moe_count", {"params": [f"in {uv}", f"in {iv}", f"inout {fl}", "u32", "f32", f"in {iv}"], "impl": {"launches": [launch("nemo_moe_count", -(-n_exp // 256), 256)]}})
            mb.add_op(
                "cache_refill",
                {
                    "params": [f"in {fl}", f"in {iv}", f"inout {iv}", f"inout {iv}", f"out {iv}", "u32", "u32", "u32", "u32", "u32", f"in {iv}"],
                    "impl": {"launches": [launch("nemo_cache_refill", 1, 1024)]},
                },
            )
            hosts = 8 * MAX_EXPERT_BUFS
            fill_fields = [{"at": 8 * i, "param": i} for i in range(nb)] + [{"at": hosts + 8 * i, "param": nb + i} for i in range(4)]
            fill_fields += [{"at": hosts + 32 + 4 * i, "u32": v} for i, v in enumerate((*split_fields, rec_bytes, base_slots))]
            fill = launch("nemo_cache_fill", [-(-rec_bytes // (16 * 256)), scratch_slots, 1], 256)
            mb.add_op(
                "cache_fill",
                {
                    "params": [f"in {u8h}"] * nb + [f"inout {u8v}"] * 3 + [f"in {iv}"],
                    "impl": {"launches": [{**fill, "params": [f"bytes<{hosts + 56}>"], "args": [{"pack": {"size": hosts + 56, "fields": fill_fields}}]}]},
                },
            )
            mb.add_op("zero_need", {"params": [f"out {uv}", "u32"], "impl": {"launches": [launch("nemo_zero_u32", -(-n_exp // 256), 256)]}})
            mb.add_op(
                "moe_route",
                {
                    "params": [f"in {fl}", f"in {fl}", f"in {iv}", f"out {iv}", f"out {fl}", f"inout {uv}", "u32", "u32", "f32", "u32", "f32", f"in {iv}"],
                    "impl": {"launches": [launch("nemo_moe_route", "tokens", 512)]},
                },
            )
            # A large chunk uses nearly every record of a layer: copy them all without waiting for
            # the routing. A small one copies what the routing asks for.
            ahead_from = min(PREFETCH_TOKENS, max_tokens)
            copy_params = [f"in {u8h}", f"in {u8h}", f"out {u8v}", f"in {uv}", "u32", "u32", "u32"]
            mb.add_op("exp_fetch", {"params": copy_params, "impl": {"launches": [launch("nemo_exp_fetch", FETCH_BLOCKS, 128, max_toks=ahead_from - 1 if fetch_ahead else None)]}})
            if fetch_ahead:
                copy = {"entry": "extern:dma_gather_2d", "when": {"var": "tokens", "min": ahead_from}}  # the copy engine: no SM is busy with it
                mb.add_op("exp_fetch_all", {"params": [f"in {u8h}", f"out {u8v}", "u64"], "impl": {"launches": [copy]}})
            part_rows = -(-PART_PAIRS // TILE_PAIRS) + n_exp + 1
            mb.add_op("exp_group", {"params": [f"in {iv}", f"out {iv}", f"out {iv}", "u32", "u32", "u32", "u32", "u32"], "impl": {"launches": [launch("nemo_exp_group", 1, 1024)]}})
            parts = -(-max_tokens * top_k // PART_PAIRS)
            for i in range(parts):
                # The first pass of a small chunk has fewer batches than a full one.
                batches: Any = {"add": [{"ceil_div": [{"mul": ["tokens", top_k]}, TILE_PAIRS]}, n_exp]} if parts == 1 else part_rows - 1
                first = i * PART_PAIRS // top_k + 1
                mb.add_op(
                    f"exp_w1_{i}",
                    {
                        "params": [f"in {u8v}", f"in {iv}", f"in {iv}", f"in {bf}", f"out {bf}", "u32", "u32", "u32", "u32", "u32"],
                        "impl": {"launches": [launch("nemo_exp_w1", [ehid // TILE_ROWS, batches, 1], 256, min_tokens=first)]},
                    },
                )
                mb.add_op(
                    f"exp_w2_{i}",
                    {
                        "params": [f"in {u8v}", f"in {iv}", f"in {iv}", f"in {bf}", f"out {fl}", "u32", "u32", "u32"],
                        "impl": {"launches": [launch("nemo_exp_w2_cols" if expert_cols else "nemo_exp_w2", [latent // TILE_ROWS, batches, 1], 256, min_tokens=first)]},
                    },
                )
            mb.add_op(
                "exp_sum",
                {"params": [f"in {fl}", f"in {iv}", f"in {fl}", f"out {fl}", "u32", "u32", "u32", "u32"], "impl": {"launches": [launch("nemo_exp_sum", per_tokens("tokens", latent, 256), 256)]}},
            )

    em.weight("ram.embed", "bf16", [vocab, dim], ["tok_embeddings.weight"], arena="ram_pool")

    def logits3(name: str, prefix: str) -> str:
        """[read | write | retention] logits of one wide-residual connection."""
        return em.weight(name, "bf16", [3 * nres], [f"{prefix}.reader.read_logit", f"{prefix}.writer.write_logit", f"{prefix}.writer.discount.retention_logit"])

    def read(label: str, logit: dict[str, Any], norm: str, dst: str) -> None:
        em.call(label, rop("wide_read"), [buf("streams"), logit, buf(norm), buf(dst), {"constant": "DIM"}, u32(nres), f32(eps)])

    def write(label: str, conn: str, update: str, update2: str | None = None) -> None:
        em.call(
            label,
            rop("wide_write"),
            [buf("streams"), buf(update), buf(update2 or update), buf(conn, 2 * nres), buf(conn, 4 * nres), {"constant": "DIM"}, u32(nres), f32(max_forget), u32(1 if update2 else 0), n_rows()],
        )

    u8v = "buffer<u8>@vram"
    q8_ops: set[str] = set()
    chunked = False  # emitting the chunk program: products are GEMMs over many tokens
    scratch_elems = 0  # the largest weight a chunk unpacks

    def q8_gemm(label: str, x: dict[str, Any], w: str, out: dict[str, Any], n: int, k: int, f32_out: bool, max_rows: int) -> None:
        """A few rows' product straight from the one-byte weights: those the step's `cu` counts."""
        op = f"q8_gemm_{n}{'_f32' if f32_out else ''}"
        if op not in q8_ops:
            mb.add_op(op, {"params": [f"in {u8v}", f"in {u8v}", f"in {bf}", f"out {fl if f32_out else bf}", "u32", "u32", "u32", f"in {iv}", "u32"], "impl": {"launches": [launch("nemo_q8_gemm", -(-n // 8), 256)]}})
            q8_ops.add(op)
        em.call(label, op, [buf(w), buf(f"{w}.e"), x, out, u32(n), u32(k), u32(em.q8[w] | (2 if f32_out else 0)), cu, u32(max_rows)])

    def gemm(label: str, x: dict[str, Any], w: str, out: str | dict[str, Any], n: int, k: int, f32_out: bool = False) -> None:
        dst = buf(out) if isinstance(out, str) else out
        if w in em.q8 and not chunked:
            q8_gemm(label, x, w, dst, n, k, f32_out, rows)
            return
        if w in em.q8:
            # cuBLASLt wants BF16: the weights' exact BF16 form goes to a scratch buffer first.
            nonlocal scratch_elems
            scratch_elems = max(scratch_elems, n * k)
            words = n * k // 8
            op = f"q8_unpack_{words}"
            if op not in q8_ops:
                mb.add_op(op, {"params": [f"in {u8v}", f"in {u8v}", f"out {bf}", "u32", "u32"], "impl": {"launches": [launch("nemo_q8_unpack", -(-words // 256), 256)]}})
                q8_ops.add(op)
            em.call(f"{label}.unpack", op, [buf(w), buf(f"{w}.e"), buf("w_scratch"), u32(words), u32(em.q8[w])])
        em.call(label, "gemm_f32" if f32_out else "gemm", [x, buf("w_scratch" if w in em.q8 else w), dst, n_rows(), u32(n), u32(k)])

    def pool_parts() -> list[dict[str, Any]]:
        return [buf("exp.pool")] + [buf(f"exp.scratch{r}" if r < regions else "exp.pool") for r in range(2)]

    def route_step(tag: str, moe_slot: int, rbias: str) -> str:
        """Route a step's tokens and ring the CPU worker for the pairs the cache does not hold; the
        GPU does the rest of the block, its own pairs included, while the worker runs."""
        em.call(
            f"{tag}.route",
            "moe_route_dec",
            [buf("router_logits"), buf(rbias), buf("moe_latent"), buf("exp.map", moe_slot * n_exp * 4), buf("pair_id"), buf("pair_slot"), buf("pair_w"), buf("mb.x"), buf("mb.ids"), u32(n_exp), u32(top_k), u32(latent), f32(routed_scale), u32(PAIR_STRIDE), cu],
        )
        em.call(
            f"{tag}.publish",
            "moe_cache",
            [buf("pair_id"), buf("pair_slot"), buf("mb.ids"), buf("exp.rank" if pool_slots else "pair_id"), buf("exp.map"), buf("exp.owner"), buf("exp.freq"), buf("exp_req"), buf("mb.done"), buf("mb.ready"), u32(moe_slot), u32(n_exp), u32(PAIR_STRIDE), u32(pool_slots), u32(PROMOTE_MAX if pool_slots else 0), f32(CACHE_DECAY), f32(CACHE_MARGIN), u32(rows_max)],
            triggers_worker="moe_worker",
            bypass_signals=["mb.done"],
        )
        if not pool_slots:
            return ""
        host_a, host_b, first = slot_bufs[moe_slot]
        em.call(f"{tag}.promote", "exp_promote", [buf(host_a), buf(host_b), *pool_parts(), buf("exp_req"), u32(first), u32(rec_bytes), u32(base_slots)], lane=1, after=[len(em.calls) - 1])
        return quantise(f"{tag}.latent_quant", "moe_latent", "moe_latent_q", latent)

    def experts_step(tag: str, moe_slot: int, xq: str, rnorm: str) -> None:
        """The cached pairs on the GPU, then both sides' outputs summed."""
        if pool_slots:
            pool = pool_parts()
            copied = max(i for i, c in enumerate(em.calls) if c["op"] == "exp_promote")  # on a side lane
            em.call(f"{tag}.exp_w1", rop("exp_w1_one"), [*pool, buf("pair_slot"), buf(xq), buf("exp_hid"), u32(latent), u32(ehid), u32(top_k), u32(q_mode), u32(rec_bytes), u32(PAIR_STRIDE), u32(base_slots)], after=[copied])
            em.call(f"{tag}.exp_w2", rop("exp_w2_one"), [*pool, buf("pair_slot"), buf("exp_hid"), buf("exp_ypair"), u32(latent), u32(ehid), u32(top_k), u32(rec_bytes), u32(PAIR_STRIDE), u32(base_slots)])
        em.call(f"{tag}.wait_cpu", "moe_wait", [buf("mb.done")])
        em.call(
            f"{tag}.exp_sum",
            rop("exp_sum_mix"),
            [buf("exp_ypair" if pool_slots else "pair_w"), buf("mb.y"), buf("pair_id"), buf("pair_slot"), buf("pair_w"), buf("routed_y"), u32(latent), u32(top_k), u32(PAIR_STRIDE), n_rows()],
        )
        em.call(f"{tag}.routed_norm", rop("rms_f32_v"), [buf("routed_y"), buf(rnorm), buf("routed_n"), u32(latent), f32(eps)])

    def shared_experts(tag: str, stem: str) -> None:
        """x_ffn -> ffn_out."""
        w1 = em.dense(f"w.{tag}.sw1", [shared_hidden, dim], [f"{stem}.shared_experts.w1"], fp8=True)
        w2 = em.dense(f"w.{tag}.sw2", [dim, shared_hidden], [f"{stem}.shared_experts.w2"], fp8=True)
        xin = quantise(f"{tag}.shared_quant_in", "x_ffn", "x_q", dim)
        gemm(f"{tag}.shared_w1", buf(xin), w1, "ffn_h", shared_hidden, dim)
        hq = quantise(f"{tag}.shared_act", "ffn_h", "ffn_hq", shared_hidden, act=True)
        gemm(f"{tag}.shared_w2", buf(hq), w2, "ffn_out", dim, shared_hidden)

    def append_kv(tag: str, a: str, di: int, kv: dict[str, Any], stride: int, fp8: bool, pos: dict[str, Any]) -> None:
        """Keys, values and index keys of the tokens whose normed input is in x_mix."""
        k_rows, v_rows, as_bytes = kv_cache(di)
        if as_bytes != fp8:
            raise SystemExit(f"{tag}: the cache form does not match fp8_kv")
        if as_bytes:
            em.call(f"{tag}.kv_append", rop("dsa_append8"), [kv, k_rows, v_rows, pos, u32(head_dim), u32(max_context), u32(stride), cu])
        else:
            em.call(f"{tag}.kv_append", rop("dsa_append"), [kv, k_rows, v_rows, pos, u32(head_dim), u32(max_context), u32(0), u32(stride), cu])
        if use_index:
            # The indexer ranks every cached token; its key and head weights come from the
            # unquantised input, its query (see attention) from a LayerNorm of it.
            wikw = em.dense(f"w.{tag}.ikw", [ihd + iheads, dim], [f"{a}.indexer.wk", f"{a}.indexer.weights_proj"])
            wiknorm = em.weight(f"w.{tag}.iknorm", "bf16", [2 * ihd], [f"{a}.indexer.k_norm.weight", f"{a}.indexer.k_norm.bias"])
            gemm(f"{tag}.idx_kw", buf("x_mix"), wikw, "idx_kw", ihd + iheads, dim)
            em.call(f"{tag}.idx_append", rop("idx_append"), [buf("idx_kw"), buf(wiknorm), buf("st.dsa_i", di * max_context * (ihd + 16)), pos, u32(ihd), u32(max_context), u32(ihd + iheads), f32(ieps), cu])

    def attention(tag: str, a: str, di: int, fp8: bool, pos: dict[str, Any], split_qkv: bool) -> None:
        """x_mix -> mix_out, for attention layer `di` of the KV buffers with tensors under `a`."""
        kvw = dsa_q + 2 * head_dim
        wo = em.dense(f"w.{tag}.wo", [dim, dsa_q], [f"{a}.wo"], fp8=True)
        xin = quantise(f"{tag}.quant_in", "x_mix", "x_q", dim)
        if split_qkv:  # one row only: its three parts are neighbours in dsa_qkv
            gemm(f"{tag}.q", buf(xin), em.dense(f"w.{tag}.q", [dsa_q, dim], [f"{a}.wq"], fp8=True), "dsa_qkv", dsa_q, dim)
            gemm(f"{tag}.kv", buf(xin), em.dense(f"w.{tag}.kv", [2 * head_dim, dim], [f"{a}.wk", f"{a}.wv"], fp8=True), buf("dsa_qkv", dsa_q * 2), 2 * head_dim, dim)
        else:
            gemm(f"{tag}.qkv", buf(xin), em.dense(f"w.{tag}.qkv", [kvw, dim], [f"{a}.wq", f"{a}.wk", f"{a}.wv"], fp8=True), "dsa_qkv", kvw, dim)
        append_kv(tag, a, di, buf("dsa_qkv", dsa_q * 2), kvw, fp8, pos)
        if use_index:
            wiq = em.dense(f"w.{tag}.iq", [iheads * ihd, dim], [f"{a}.indexer.wq_b"], fp8=True)
            wiqnorm = em.weight(f"w.{tag}.iqnorm", "bf16", [2 * dim], [f"{a}.indexer.q_input_norm.weight", f"{a}.indexer.q_input_norm.bias"])
            em.call(f"{tag}.idx_norm", rop("layernorm"), [buf("x_mix"), buf(wiqnorm), buf("idx_x"), {"constant": "DIM"}, f32(ieps)])
            iq_in = quantise(f"{tag}.idx_quant", "idx_x", "idx_xq", dim)
            gemm(f"{tag}.idx_q", buf(iq_in), wiq, "idx_q", iheads * ihd, dim)
            for part in range(-(-max_tokens // score_tokens) if chunked else 1):
                first = part * score_tokens
                em.call(
                    f"{tag}.idx_score{part}",
                    rop(f"idx_score_tc_{part}" if chunked else f"idx_score_{part}"),
                    [buf("idx_q"), buf("idx_kw"), buf("st.dsa_i", di * max_context * (ihd + 16)), pos, buf("idx_score"), u32(iheads), u32(ihd), u32(topk), u32(max_context), u32(ihd + iheads), cu, u32(first)],
                )
                em.call(f"{tag}.idx_select{part}", rop(f"idx_select_{part}"), [buf("idx_score"), pos, buf("dsa_sel"), u32(topk), u32(max_context), cu, u32(first)])
        k_rows, v_rows, as_bytes = kv_cache(di)
        b8 = "8" if as_bytes else ""
        if chunked:
            em.call(f"{tag}.attend", f"dsa_chunk{b8}", [buf("dsa_qkv"), k_rows, v_rows, pos, buf("dsa_o"), u32(max_context), u32(kvw), cu, buf("dsa_sel"), u32(topk)])
        else:
            em.call(f"{tag}.score", rop(f"dsa_score{b8}"), [buf("dsa_qkv"), k_rows, pos, buf("dsa_prob"), u32(max_context), u32(kvw), cu, buf("dsa_sel"), u32(topk)])
            em.call(f"{tag}.softmax", rop("dsa_soft"), [buf("dsa_prob"), pos, u32(max_context), cu, u32(topk)])
            em.call(f"{tag}.value", rop(f"dsa_value{b8}"), [buf("dsa_prob"), v_rows, pos, buf("dsa_o"), u32(max_context), cu, buf("dsa_sel"), u32(topk)])
        oq = quantise(f"{tag}.quant_o", "dsa_o", "dsa_oq", dsa_q)
        gemm(f"{tag}.wo", buf(oq), wo, "mix_out", dim, dsa_q)

    # ---- the MTP layer: guesses for a speculative step ---------------------
    mtp, mtp_l = "mtp", "mtp_layers.0"
    if spec_k:
        row_ops["mtp_input"] = (
            ["in buffer<i64>@vram", f"in {iv}", "in buffer<bf16>@ram_pool", f"in {bf}", f"in {bf}", f"in {bf}", f"in {bf}", f"out {bf}", "u32", "f32"],
            lambda n: launch("nemo_mtp_input", n, 512),
        )
        row_ops["add_norm"] = ([f"inout {bf}", f"in {bf}", f"in {bf}", f"in {bf}", f"out {bf}", "u32", "u32", "f32"], lambda n: launch("nemo_add_norm", n, 512))

    def mtp_input(tag: str, ids: dict[str, Any], before: dict[str, Any], hidden: dict[str, Any]) -> None:
        """Tokens and the trunk's outputs before them -> mtp_x."""
        norm_e = em.weight("w.mtp.enorm", "bf16", [dim], ["mtp_norm_e.weight"])
        norm_h = em.weight("w.mtp.hnorm", "bf16", [dim], ["mtp_norm_h.weight"])
        wlin = em.dense("w.mtp.linear", [dim, 2 * dim], ["mtp_linear"], fp8=True)
        em.call(f"{tag}.input", rop("mtp_input"), [ids, cu, buf("ram.embed"), before, hidden, buf(norm_e), buf(norm_h), buf("mtp_in"), {"constant": "DIM"}, f32(eps)])
        if q_mode:
            em.call(f"{tag}.input_quant", act_op(2 * dim), [buf("mtp_in"), buf("mtp_inq"), u32(2 * dim), f32(clamp), u32(q_mode), n_rows()])
        gemm(f"{tag}.linear", buf("mtp_inq" if q_mode else "mtp_in"), wlin, "mtp_x", dim, 2 * dim)

    def add_norm(label: str, terms: list[str], norm: str, tensor: str, dst: str) -> None:
        """mtp_x += terms; dst = its RMSNorm."""
        weight = em.weight(norm, "bf16", [dim], [tensor])
        a, b = (terms + ["mix_out", "mix_out"])[:2]
        em.call(label, rop("add_norm"), [buf("mtp_x"), buf(a), buf(b), buf(weight), buf(dst), u32(len(terms)), {"constant": "DIM"}, f32(eps)])

    def mtp_follow(ids: dict[str, Any]) -> None:
        """Bring the MTP layer's KV rows up to the trunk: all it keeps of the tokens it makes no guess for."""
        if not spec_k:
            return
        mtp_input("follow", ids, buf("st.mtp_h"), buf("hidden"))
        add_norm("follow.norm", [], "w.mtp.anorm", f"{mtp_l}.attention_norm.weight", "x_mix")
        xin = quantise("follow.quant_in", "x_mix", "x_q", dim)
        gemm("follow.kv", buf(xin), em.dense("w.mtp.kv", [2 * head_dim, dim], [f"{mtp_l}.attention.wk", f"{mtp_l}.attention.wv"], fp8=True), "dsa_qkv", 2 * head_dim, dim)
        append_kv(mtp, f"{mtp_l}.attention", len(dsa_blocks), buf("dsa_qkv"), 2 * head_dim, False, buf("position"))

    def guess(i: int) -> None:
        """Guess the step's token i from the one before it."""
        tag = f"guess{i}"
        before = buf("st.mtp_h" if i == 1 else "mtp_out")
        mtp_input(tag, buf("spec_ids", 8 * (i - 1)), before, before)
        add_norm(f"{tag}.norm_routed", [], "w.mtp.snorm", f"{mtp_l}.shortcut_moe_pre_norm.weight", "x_sc")
        gemm(f"{tag}.router", buf("x_sc"), em.dense("w.mtp.gate", [n_exp, dim], [f"{mtp_l}.gate"]), "router_logits", n_exp, dim, f32_out=True)
        gemm(f"{tag}.down_proj", buf("x_sc"), em.dense("w.mtp.down", [latent, dim], [f"{mtp_l}.routed_expert_down_proj"]), "moe_latent", latent, dim)
        xq = route_step(tag, len(moe_blocks), em.weight("w.mtp.rbias", "f32", [n_exp], [f"{mtp_l}.router_biases"]))
        add_norm(f"{tag}.norm_mix", [], "w.mtp.anorm", f"{mtp_l}.attention_norm.weight", "x_mix")
        start = len(em.calls)
        attention(mtp, f"{mtp_l}.attention", len(dsa_blocks), False, buf("position", 4 * (i - 1)), split_qkv=True)
        add_norm(f"{tag}.norm_ffn", ["mix_out"], "w.mtp.fnorm", f"{mtp_l}.ffn_norm.weight", "x_ffn")
        shared_experts(mtp, mtp_l)
        for c in em.calls[start:]:
            c["label"] = c["label"].replace(f"{mtp}.", f"{tag}.", 1)
        experts_step(tag, len(moe_blocks), xq, em.weight("w.mtp.rnorm", "bf16", [latent], [f"{mtp_l}.routed_expert_norm.weight"]))
        gemm(f"{tag}.up_proj", buf("routed_n"), em.dense("w.mtp.up", [dim, latent], [f"{mtp_l}.routed_expert_up_proj"]), "routed_up", dim, latent)
        add_norm(f"{tag}.norm_out", ["ffn_out", "routed_up"], "w.mtp.norm", "mtp_norm.weight", "mtp_out")
        gemm(f"{tag}.head", buf("mtp_out"), em.dense("w.head", [vocab, dim], ["output"]), "draft_logits", DRAFT_VOCAB, dim, f32_out=True)
        em.call(tag, "spec_guess", [buf("draft_logits"), u32(DRAFT_VOCAB), u32(i), buf("spec_ids"), buf("spec_real"), buf("spec_draft"), buf("spec_prob"), f32(DRAFT_JOIN), f32(DRAFT_NEXT)])

    def emit_program(kind: str) -> list[dict[str, Any]]:
        """The calls of `prefill` (a chunk, all its experts on the GPU), `decode` (one token) or
        `spec` (one token and guesses behind it); the latter two use the CPU worker."""
        nonlocal chunked, rows, cu
        chunked = gpu_experts = kind == "prefill"
        ids = buf("token_ids")
        em.calls = []
        if kind == "spec":
            rows, cu, ids = 1, buf("spec_draft"), buf("spec_ids")
            em.call("begin", "spec_begin", [buf("token_ids"), ids, buf("spec_real"), cu, u32(spec_k)])
            for i in range(1, spec_k):
                guess(i)
            cu = buf("spec_real")
        else:
            cu = buf("cu_seqlens")
        rows = {"prefill": "tokens", "decode": 1, "spec": spec_k}[kind]
        layer_done: list[int] = []  # per MoE layer of a chunk: the call after which its records are free
        ahead: list[int] = []  # per MoE layer: the call copying its records ahead of the routing

        def fetch_all(slot: int) -> None:
            """Copy layer `slot`'s records as soon as the layer before last is done with the buffer."""
            if not fetch_ahead or slot >= len(moe_blocks):
                return
            host_a, host_b, first = slot_bufs[slot]
            after = [layer_done[slot - regions]] if slot >= regions else [release]
            dst = f"exp.scratch{slot % regions}"
            em.call(f"fetch_all.{slot}", "exp_fetch_all", [buf(host_a), buf(dst), {"u64": first * rec_bytes}], lane=1, after=after)
            if host_b != host_a:
                em.call(f"fetch_all.{slot}b", "exp_fetch_all", [buf(host_b), buf(dst, first * rec_bytes), {"u64": (n_exp - first) * rec_bytes}], lane=1)
            ahead.append(len(em.calls) - 1)

        if gpu_experts and moe_blocks:
            em.call("cache_release", "cache_release", [buf("exp.map"), buf("exp.owner"), u32(base_slots), u32(pool_slots)])
            release = 0
            for slot in range(regions):
                fetch_all(slot)
        em.call(
            "embed",
            rop("embed_wide"),
            [ids, cu, buf("ram.embed"), buf("streams"), {"constant": "DIM"}, u32(nres), n_rows(), {"var": "max_ctx"}, {"var": "seqs"}],
            update_on=["max_ctx", "seqs"],
        )
        for bi, blk in enumerate(blocks):
            tag = f"b{bi:02d}"
            pre = f"layers.{blk['mix']}"
            conn = logits3(f"w.{tag}.alog", f"{pre}.attention_connection")
            anorm = em.weight(f"w.{tag}.anorm", "bf16", [dim], [f"{pre}.attention_norm.weight"])
            read(f"{tag}.read_mix", buf(conn), anorm, "x_mix")

            if blk["ffn"] == "moe":
                moe_slot = moe_blocks.index(blk)
                slog = em.weight(f"w.{tag}.slog", "bf16", [nres], [f"{pre}.shortcut_moe_reader.read_logit"])
                snorm = em.weight(f"w.{tag}.snorm", "bf16", [dim], [f"{pre}.shortcut_moe_pre_norm.weight"])
                read(f"{tag}.read_shortcut", buf(slog), snorm, "x_sc")
                gate = em.dense(f"w.{tag}.gate", [n_exp, dim], [f"{pre}.gate"])
                down = em.dense(f"w.{tag}.down", [latent, dim], [f"{pre}.routed_expert_down_proj"])
                rbias = em.weight(f"w.{tag}.rbias", "f32", [n_exp], [f"{pre}.router_biases"])
                gemm(f"{tag}.router", buf("x_sc"), gate, "router_logits", n_exp, dim, f32_out=True)
                gemm(f"{tag}.down_proj", buf("x_sc"), down, "moe_latent", latent, dim)
                if gpu_experts:
                    host_a, host_b, first = slot_bufs[moe_slot]
                    scratch = f"exp.scratch{moe_slot % regions}"
                    em.call(f"{tag}.zero_need", "zero_need", [buf("exp_need"), u32(n_exp)])
                    em.call(
                        f"{tag}.route",
                        "moe_route",
                        [buf("router_logits"), buf(rbias), buf("exp.rank"), buf("pair_slot"), buf("pair_w"), buf("exp_need"), u32(n_exp), u32(top_k), f32(routed_scale), u32(PAIR_STRIDE), f32(CACHE_DECAY), cu],
                    )
                    # The host-to-VRAM copy of the records is bound by the PCIe link, not by the GPU: it
                    # runs on a side lane while lane 0 goes on; the expert kernels wait for it.
                    after = [len(em.calls) - 1] + ([ahead[moe_slot]] if fetch_ahead else [])
                    em.call(f"{tag}.fetch", "exp_fetch", [buf(host_a), buf(host_b), buf(scratch), buf("exp_need"), u32(n_exp), u32(first), u32(rec_bytes)], lane=2, after=after)
                    fetched = [len(em.calls) - 1]
                    em.call(f"{tag}.count", "moe_count", [buf("exp_need"), buf("exp.rank"), buf("exp.freq", moe_slot * n_exp * 4), u32(n_exp), f32(CACHE_DECAY), cu])
                    xq = quantise(f"{tag}.latent_quant", "moe_latent", "moe_latent_q", latent)
                    em.call(f"{tag}.group", "exp_group", [buf("pair_slot"), buf("exp_order"), buf("exp_batch"), u32(n_exp), u32(top_k), u32(PAIR_STRIDE), {"var": "tokens"}, u32(part_rows)])
                else:
                    xq = route_step(tag, moe_slot, rbias)

            if blk["mixer"] == "gdp":
                gi = gdp_blocks.index(blk)
                a = f"{pre}.attention"
                wqkvg = em.dense(f"w.{tag}.qkvg", [cdim + gate_dim, dim], [f"{a}.wq", f"{a}.wk", f"{a}.wv", f"{a}.wo_gate"])
                wdb = em.dense(f"w.{tag}.db", [vh * (1 + nh), dim], [f"{a}.w_decay", f"{a}.w_beta"])
                wconv = em.weight(f"w.{tag}.conv", "bf16", [cdim, 4], [f"{a}.q_conv1d.weight", f"{a}.k_conv1d.weight", f"{a}.v_conv1d.weight"])
                wdecay = em.weight(f"w.{tag}.decay", "bf16", [2 * vh], [f"{a}.decay.A_log", f"{a}.decay.dt_bias"])
                wonorm = em.weight(f"w.{tag}.onorm", "bf16", [gate_dim], [f"{a}.o_norm.weight"])
                wo = em.dense(f"w.{tag}.wo", [dim, gate_dim], [f"{a}.wo"])
                gemm(f"{tag}.qkvg", buf("x_mix"), wqkvg, "gdp_qkvg", cdim + gate_dim, dim)
                gemm(f"{tag}.decay_beta", buf("x_mix"), wdb, "gdp_db", vh * (1 + nh), dim)
                st_conv, st_h, stride = buf("st.gdp_conv", gi * 3 * cdim * 2), buf("st.gdp_h", gi * vh * vd * kd * 4), cdim + gate_dim
                recur_in = [buf("gdp_conv"), buf("gdp_db"), buf(wdecay), buf(wdecay, 2 * vh), st_h]
                recur_out = [buf("gdp_qkvg", cdim * 2), buf(wonorm), buf("gdp_o"), u32(vh), u32(kd), u32(vd), u32(nh), f32(eps), u32(stride), cu]
                if kind == "spec":
                    keep = buf("spec_keep_conv", gi * (3 + spec_k - 1) * cdim * 2)
                    em.call(f"{tag}.conv", "gdp_conv_keep", [buf("gdp_qkvg"), st_conv, buf(wconv), buf("gdp_conv"), keep, u32(cdim), u32(stride), cu])
                else:
                    em.call(f"{tag}.conv", rop("gdp_conv"), [buf("gdp_qkvg"), st_conv, buf(wconv), buf("gdp_conv"), u32(cdim), u32(stride), cu])
                if chunked:
                    if max_tokens > CONV_TOKENS:
                        em.call(f"{tag}.conv_state", "gdp_conv_state", [buf("gdp_qkvg"), st_conv, u32(cdim), u32(stride), cu])
                    em.call(f"{tag}.prep", "gdp_prep", [buf("gdp_conv"), buf("gdp_db"), buf(wdecay), buf(wdecay, 2 * vh), buf("gdp_prep"), u32(vh), u32(kd), u32(vd), u32(nh), cu])
                    em.call(f"{tag}.scan", "gdp_scan", [buf("gdp_conv"), buf("gdp_prep"), st_h, buf("gdp_qkvg", cdim * 2), buf("gdp_o"), u32(vh), u32(kd), u32(vd), u32(nh), u32(stride), cu])
                    em.call(f"{tag}.norm", "gdp_norm", [buf("gdp_o"), buf(wonorm), u32(vh), u32(vd), f32(eps), cu])
                elif kind == "spec":
                    em.call(f"{tag}.recur", "gdp_recur_keep", [*recur_in, buf("spec_keep_h", gi * (spec_k - 1) * vh * vd * kd * 4), *recur_out])
                else:
                    em.call(f"{tag}.recur", "gdp_recur", [*recur_in, *recur_out])
                gemm(f"{tag}.wo", buf("gdp_o"), wo, "mix_out", dim, gate_dim)
            else:
                attention(tag, f"{pre}.attention", dsa_blocks.index(blk), fp8_kv, buf("position"), split_qkv=False)
            write(f"{tag}.write_mix", conn, "mix_out")

            if blk["ffn"] == "none":
                continue
            fpre = f"layers.{blk['ffn_idx']}"
            fconn = logits3(f"w.{tag}.flog", f"{fpre}.ffn_connection")
            fnorm = em.weight(f"w.{tag}.fnorm", "bf16", [dim], [f"{fpre}.ffn_norm.weight"])
            read(f"{tag}.read_ffn", buf(fconn), fnorm, "x_ffn")
            if blk["ffn"] == "dense":
                w1 = em.dense(f"w.{tag}.w1", [dense_hidden, dim], [f"{fpre}.ffn.ffn.w1"], fp8=True)
                w2 = em.dense(f"w.{tag}.w2", [dim, dense_hidden], [f"{fpre}.ffn.ffn.w2"], fp8=True)
                xin = quantise(f"{tag}.ffn_quant_in", "x_ffn", "x_q", dim)
                gemm(f"{tag}.ffn_w1", buf(xin), w1, "ffn_h", dense_hidden, dim)
                hq = quantise(f"{tag}.ffn_act", "ffn_h", "ffn_hq", dense_hidden, act=True)
                gemm(f"{tag}.ffn_w2", buf(hq), w2, "ffn_out", dim, dense_hidden)
                write(f"{tag}.write_ffn", fconn, "ffn_out")
            else:
                rnorm = em.weight(f"w.{tag}.rnorm", "bf16", [latent], [f"{fpre}.routed_expert_norm.weight"])
                up = em.dense(f"w.{tag}.up", [dim, latent], [f"{fpre}.routed_expert_up_proj"])
                shared_experts(tag, fpre)
                if gpu_experts:
                    for part in range(parts):
                        table = buf("exp_batch", part * part_rows * 16)
                        em.call(
                            f"{tag}.exp_w1.{part}",
                            f"exp_w1_{part}",
                            [buf(scratch), buf("exp_order"), table, buf(xq), buf("exp_hid"), u32(latent), u32(ehid), u32(top_k), u32(q_mode), u32(rec_bytes)],
                            after=fetched if part == 0 else [],
                        )
                        em.call(f"{tag}.exp_w2.{part}", f"exp_w2_{part}", [buf(scratch), buf("exp_order"), table, buf("exp_hid"), buf("exp_ypair"), u32(latent), u32(ehid), u32(rec_bytes)])
                    layer_done.append(len(em.calls) - 1)
                    fetch_all(moe_slot + regions)
                    em.call(f"{tag}.exp_sum", "exp_sum", [buf("exp_ypair"), buf("pair_slot"), buf("pair_w"), buf("routed_y"), u32(latent), u32(top_k), u32(PAIR_STRIDE), {"var": "tokens"}])
                    em.call(f"{tag}.routed_norm", rop("rms_f32_v"), [buf("routed_y"), buf(rnorm), buf("routed_n"), u32(latent), f32(eps)])
                else:
                    experts_step(tag, moe_slot, xq, rnorm)
                gemm(f"{tag}.up_proj", buf("routed_n"), up, "routed_up", dim, latent)
                write(f"{tag}.write_ffn", fconn, "routed_up", "ffn_out")

        wread = em.weight("w.readout", "bf16", [nres], ["wide_residual_readout.read_logit"])
        wnorm = em.weight("w.norm", "bf16", [dim], ["norm.weight"])
        whead = em.dense("w.head", [vocab, dim], ["output"])
        read("readout", buf(wread), wnorm, "hidden")
        if kind == "spec":
            gemm("lm_head", buf("hidden"), whead, "spec_logits", vocab, dim, f32_out=True)
            em.call("argmax", "spec_argmax", [buf("spec_logits"), cu, buf("spec_best"), u32(vocab)])
            em.call("accept", "spec_accept", [buf("spec_best"), u32(-(-vocab // 4096)), ids, cu, buf("output_tokens"), buf("accepted_count"), buf("spec_accepted"), u32(spec_k), {"i32": EOS}])
            for name, state, keep, n_rows_, words, kept, first in (
                ("h", "st.gdp_h", "spec_keep_h", 1, vh * vd * kd // 4, spec_k - 1, -1),
                ("conv", "st.gdp_conv", "spec_keep_conv", 3, cdim // 8, 3 + spec_k - 1, 0),
            ):
                em.call(f"rollback.{name}", f"spec_rollback_{name}", [buf(state), buf(keep), u32(len(gdp_blocks)), u32(n_rows_), u32(words), u32(kept), {"i32": first}, cu, buf("spec_accepted")])
            mtp_follow(ids)
            em.call("mtp_h", "gather_last", [buf("hidden"), buf("st.mtp_h"), {"constant": "DIM"}, buf("spec_accepted")])
            return em.calls
        mtp_follow(ids)
        if spec_k:
            em.call("mtp_h", "gather_last", [buf("hidden"), buf("st.mtp_h"), {"constant": "DIM"}, cu])
        # Only the last real token's logits are wanted.
        em.call("last", "gather_last", [buf("hidden"), buf("hidden_last"), {"constant": "DIM"}, cu])
        if whead in em.q8:
            q8_gemm("lm_head", buf("hidden_last"), whead, buf("logits"), vocab, dim, True, 1)
        else:
            em.call("lm_head", "gemm_f32", [buf("hidden_last"), buf(whead), buf("logits"), u32(1), {"constant": "VOCAB"}, {"constant": "DIM"}])
        if gpu_experts and moe_blocks:
            # The prompt's last chunk hands the borrowed slots back filled with the records used most.
            em.call(
                "cache_refill",
                "cache_refill",
                [buf("exp.freq"), buf("exp.rank"), buf("exp.map"), buf("exp.owner"), buf("exp_fill"), u32(moe_layers * n_exp), u32(n_exp), u32(base_slots), u32(pool_slots), u32(max_tokens), cu],
                after=[i for i, c in enumerate(em.calls) if c.get("lane")][-1:],
            )
            pool = [buf("exp.pool")] + [buf(f"exp.scratch{r}" if r < regions else "exp.pool") for r in range(2)]
            em.call("cache_fill", "cache_fill", [buf(b) for b in expert_bufs] + pool + [buf("exp_fill")])
        return em.calls

    if spec_k:
        i64v, i32v = "buffer<i64>@vram", iv
        spec_ops: dict[str, tuple[list[str], dict[str, Any]]] = {
            "spec_begin": ([f"in {i64v}", f"out {i64v}", f"out {i32v}", f"out {i32v}", "u32"], launch("nemo_spec_begin", 1, 32)),
            "spec_guess": ([f"in {fl}", "u32", "u32", f"inout {i64v}", f"inout {i32v}", f"inout {i32v}", f"inout {fl}", "f32", "f32"], launch("nemo_spec_guess", 1, 1024)),
            "spec_argmax": ([f"in {fl}", f"in {i32v}", f"out {fl}", "u32"], launch("nemo_spec_argmax", [-(-vocab // 4096), spec_k, 1], 256)),
            "spec_accept": ([f"in {fl}", "u32", f"in {i64v}", f"in {i32v}", f"out {i64v}", f"out {i32v}", f"out {i32v}", "u32", "i32"], launch("nemo_spec_accept", 1, 32)),
        }
        rb = ["u32", "u32", "u32", "u32", "i32", f"in {i32v}", f"in {i32v}"]
        spec_ops["spec_rollback_h"] = ([f"inout {fl}", f"in {fl}", *rb], launch("nemo_spec_rollback", -(-len(gdp_blocks) * vh * vd * kd // 4 // 256), 256))
        spec_ops["spec_rollback_conv"] = ([f"inout {bf}", f"in {bf}", *rb], launch("nemo_spec_rollback", -(-len(gdp_blocks) * 3 * cdim // 8 // 256), 256))
        for name, (op_params, impl) in spec_ops.items():
            mb.add_op(name, {"params": op_params, "impl": {"launches": [impl]}})
        work("mtp_inq", "bf16", ["tokens", 2 * dim])

    decode_calls = emit_program("decode")
    prefill_calls = emit_program("prefill") if gpu_prefill else None
    spec_calls = emit_program("spec") if spec_k else None

    if scratch_elems:
        work("w_scratch", "bf16", [scratch_elems])
    if em.derive_calls:
        mb.add_program("derive", {"derive": True, "calls": em.derive_calls})
    init_calls: list[dict[str, Any]] = []
    if gdp_blocks:
        init_calls += [
            {"label": "zero_conv", "op": "zero_bf16", "args": [buf("st.gdp_conv"), u32(len(gdp_blocks) * 3 * cdim // 2)]},
            {"label": "zero_h", "op": "zero_f32", "args": [buf("st.gdp_h"), u32(len(gdp_blocks) * vh * vd * kd)]},
        ]
    if pool_slots and moe_blocks:
        init_calls.append({"label": "expert_rank", "op": "lex_lut", "args": [buf("exp.rank"), u32(n_exp)]})
    if init_calls:
        mb.add_program("init", {"init": True, "calls": init_calls})
    decode: dict[str, Any] = {"step": {"max_seqs": 1, "tokens_per_seq": 1}, "graph": True, "calls": decode_calls}
    if moe_blocks:
        decode["active_workers"] = ["moe_worker"]
    mb.add_program("decode", decode)
    if prefill_calls is not None:
        mb.add_program("prefill", {"step": {"max_seqs": 1, "tokens_per_seq": "var"}, "graph": True, "calls": prefill_calls})
    else:
        # `kern-edge serve` only feeds prompts through a variable-length program. Without
        # chunked prefill, expose the single-token graph under that role: with
        # `tokens.max == 1` the server walks the prompt one token at a time.
        mb.add_program("prefill", {**decode, "step": {"max_seqs": 1, "tokens_per_seq": "var"}})
    if spec_calls is not None:
        mb.add_program("spec", {"step": {"max_seqs": 1, "tokens_per_seq": spec_k}, "graph": True, "calls": spec_calls, "active_workers": ["moe_worker"]})
    doc = mb.build()
    # Workspaces that a profile's options leave unreferenced must not be declared.
    used = {a["buf"] for prog in doc["programs"].values() for c in prog["calls"] for a in c["args"] if "buf" in a}
    for worker in doc["workers"].values():
        used.update(worker["reads"] + worker["writes"] + [worker["watch"]["buf"], worker["signal"]["buf"]])
    for name in [n for n, b in doc["buffers"].items() if b["kind"] == "workspace" and n not in used]:
        del doc["buffers"][name]
    return doc
