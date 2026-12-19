"""edge-1 manifest for NemoChonk-Nano-95B-A7B: text trunk, single-token decode.

Topology `cpu_all`: every dense weight is resident in VRAM, the routed experts
stay in the checkpoint's own page-cache mapping (`pin_strategy: "none"`) and are
evaluated by the CPU worker, which runs while the GPU does the block's mixer and
shared expert. See docs/architecture.md for the maths.

Standard library only (the scripts must not depend on NumPy or kern-edge sources).
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

MIXERS = {"M": "gdp", "*": "dsa"}
FFNS = {"-": "dense", "E": "moe"}
MAX_EXPERT_BUFS = 32
CPU_ARGS_BYTES = 8 * MAX_EXPERT_BUFS + 4 * 8 + 8 + 8 * 4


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


def expert_buffers(tensors: dict[str, dict[str, Any]], layer: int, num_experts: int) -> list[list[str]]:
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
        names = [f"layers.{layer}.experts.{expert}.{part}" for part in parts]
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
        raise SystemExit(f"layers.{layer} experts form {len(runs)} runs; at most one split is supported.")
    return runs


class Emitter:
    """Collects manifest sections and the decode call list."""

    def __init__(self, mb: Any, tensors: dict[str, dict[str, Any]], fp8_weights: bool) -> None:
        self.mb = mb
        self.tensors = tensors
        self.fp8_weights = fp8_weights
        self.calls: list[dict[str, Any]] = []
        self.weights: set[str] = set()
        self.act_ops: set[int] = set()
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
    if max_context > 2048 or max_context > int(params["dsa"]["topk"]):
        raise SystemExit("This profile attends to every cached token: max_context must be <= 2048.")
    if head_dim != 256 or n_exp > 512 or top_k > 16:
        raise SystemExit("Kernel limits: head_dim 256, at most 512 experts, top_k <= 16.")

    blocks = parse_blocks(params["hybrid_layer_pattern"])
    if num_blocks is not None:
        blocks = blocks[:num_blocks]
    gdp_blocks = [b for b in blocks if b["mixer"] == "gdp"]
    dsa_blocks = [b for b in blocks if b["mixer"] == "dsa"]
    moe_blocks = [b for b in blocks if b["ffn"] == "moe"]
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
        {"tier": "host_pinned", "numa": "gpu_local", "pin_strategy": "none", "respect_ram_budget": True},
    )
    mb.add_arena("mailbox", {"tier": "host_mapped", "numa": "gpu_local", "coherent": True})

    mb.add_var("tokens", {"max": 1, "role": "total_tokens", "graph_mode": "bucket", "buckets": [1]})
    mb.add_var("seqs", {"max": 1, "role": "num_seqs", "graph_mode": "update_node"})
    ctx_buckets = sorted({b for b in (256, 512, 1024, 2048, max_context) if b <= max_context})
    mb.add_var("max_ctx", {"max": max_context, "role": "max_context", "graph_mode": "update_node", "buckets": ctx_buckets})

    for name in ("nemo_core", "nemo_moe_cpu"):
        m = mods[name]
        mb.add_module(name, {"target": m["target"], "source": m["artifact_filename"], "sha256": m["sha256"]})

    em = Emitter(mb, tensors, fp8_weights)

    def work(name: str, dtype: str, shape: list[Any], **extra: Any) -> str:
        mb.add_buffer(name, {"arena": "vram", "dtype": dtype, "shape": shape, "kind": "workspace", **extra})
        return name

    # ---- serving-protocol buffers --------------------------------------
    mb.add_buffer("token_ids", {"arena": "vram", "dtype": "i64", "shape": ["tokens"], "kind": "input", "fill": "input_tokens"})
    mb.add_buffer("position", {"arena": "vram", "dtype": "i32", "shape": ["tokens"], "kind": "input", "fill": "position"})
    mb.add_buffer("logits", {"arena": "vram", "dtype": "f32", "shape": ["tokens", "VOCAB"], "kind": "output", "fill": "logits"})

    # ---- workspaces ----------------------------------------------------
    work("streams", "bf16", [nres, "DIM"])
    for name in ("x_mix", "x_q", "mix_out", "hidden"):
        work(name, "bf16", ["tokens", "DIM"])
    if gdp_blocks:
        work("gdp_qkvg", "bf16", ["tokens", cdim + gate_dim])
        work("gdp_db", "bf16", ["tokens", vh * (1 + nh)])
        work("gdp_conv", "bf16", ["tokens", cdim])
        work("gdp_o", "bf16", ["tokens", gate_dim])
        mb.add_buffer("st.gdp_conv", {"arena": "vram", "dtype": "bf16", "shape": [len(gdp_blocks), 3, cdim], "kind": "carry"})
        mb.add_buffer("st.gdp_h", {"arena": "vram", "dtype": "f32", "shape": [len(gdp_blocks), vh, vd, kd], "kind": "carry"})
    if dsa_blocks:
        work("dsa_qkv", "bf16", ["tokens", dsa_q + 2 * head_dim])
        work("dsa_o", "bf16", ["tokens", dsa_q])
        work("dsa_oq", "bf16", ["tokens", dsa_q])
        for name in ("st.dsa_k", "st.dsa_v"):
            mb.add_buffer(name, {"arena": "vram", "dtype": "bf16", "shape": [len(dsa_blocks), max_context, head_dim], "kind": "carry"})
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
        mb.add_buffer("mb.x", {"arena": "mailbox", "dtype": "f32", "shape": [latent], "align": 64, "kind": "workspace"})
        mb.add_buffer("mb.ids", {"arena": "mailbox", "dtype": "i32", "shape": [16], "align": 64, "kind": "workspace"})
        mb.add_buffer("mb.w", {"arena": "mailbox", "dtype": "f32", "shape": [16], "align": 64, "kind": "workspace"})
        mb.add_buffer("mb.y", {"arena": "mailbox", "dtype": "f32", "shape": [latent], "align": 64, "kind": "workspace"})

    # ---- ops -------------------------------------------------------------
    bf, fl = "buffer<bf16>@vram", "buffer<f32>@vram"
    mb.add_op("gemm", {"params": [f"in {bf}", f"in {bf}", f"out {bf}", "u32", "u32", "u32"], "impl": {"launches": [{"entry": "extern:cublaslt_bf16_tn"}]}})
    mb.add_op("gemm_f32", {"params": [f"in {bf}", f"in {bf}", f"out {fl}", "u32", "u32", "u32"], "impl": {"launches": [{"entry": "extern:cublaslt_bf16_tn_f32"}]}})
    mb.add_op(
        "embed_wide",
        {
            "params": ["in buffer<i64>@vram", "in buffer<i32>@vram", "in buffer<bf16>@ram_pool", f"out {bf}", "u32", "u32", "u32", "u32"],
            "impl": {"launches": [module_launch("nemo_embed_wide", -(-dim // 256), 256)]},
        },
    )
    mb.add_op("wide_read", {"params": [f"in {bf}", f"in {bf}", f"in {bf}", f"out {bf}", "u32", "u32", "f32"], "impl": {"launches": [module_launch("nemo_wide_read", 1, 512)]}})
    mb.add_op(
        "wide_write",
        {
            "params": [f"inout {bf}", f"in {bf}", f"in {bf}", f"in {bf}", f"in {bf}", "u32", "u32", "f32", "u32"],
            "impl": {"launches": [module_launch("nemo_wide_write", -(-dim // 256), 256)]},
        },
    )

    def act_op(n: int) -> str:
        name = f"act_quant_{n}"
        if n not in em.act_ops:
            if n % 32:
                raise SystemExit(f"act_quant width {n} is not a multiple of 32.")
            mb.add_op(name, {"params": [f"in {bf}", f"out {bf}", "u32", "f32", "u32"], "impl": {"launches": [module_launch("nemo_act_quant", -(-(n // 32) // 128), 128)]}})
            em.act_ops.add(n)
        return name

    q_mode = 2 if act_quant else 0

    def quantise(label: str, src: str, dst: str, n: int, act: bool = False) -> str:
        """Emit act and/or MXFP8 quantisation; returns the buffer holding the result."""
        mode = (1 if act else 0) | q_mode
        if mode == 0:
            return src
        em.call(label, act_op(n), [buf(src), buf(dst), u32(n), f32(clamp), u32(mode)])
        return dst

    if gdp_blocks:
        mb.add_op("zero_bf16", {"params": [f"out {bf}", "u32"], "impl": {"launches": [module_launch("nemo_zero_u32", -(-(len(gdp_blocks) * 3 * cdim // 2) // 256), 256)]}})
        mb.add_op("zero_f32", {"params": [f"out {fl}", "u32"], "impl": {"launches": [module_launch("nemo_zero_u32", -(-(len(gdp_blocks) * vh * vd * kd) // 256), 256)]}})
        mb.add_op("gdp_conv", {"params": [f"in {bf}", f"inout {bf}", f"in {bf}", f"out {bf}", "u32"], "impl": {"launches": [module_launch("nemo_gdp_conv", -(-cdim // 256), 256)]}})
        mb.add_op(
            "gdp_recur",
            {
                "params": [f"in {bf}", f"in {bf}", f"in {bf}", f"in {bf}", f"inout {fl}", f"in {bf}", f"in {bf}", f"out {bf}", "u32", "u32", "u32", "u32", "f32"],
                "impl": {"launches": [module_launch("nemo_gdp_recur", vh, vd)]},
            },
        )
    if dsa_blocks:
        mb.add_op("dsa_append", {"params": [f"in {bf}", f"inout {bf}", f"inout {bf}", "in buffer<i32>@vram", "u32", "u32", "u32"], "impl": {"launches": [module_launch("nemo_dsa_append", 1, 32)]}})
        mb.add_op("dsa_attend", {"params": [f"in {bf}", f"in {bf}", f"in {bf}", "in buffer<i32>@vram", f"out {bf}", "u32", "u32"], "impl": {"launches": [module_launch("nemo_dsa_attend", heads, head_dim)]}})

    expert_bufs: list[str] = []
    split_slot, split_records = 0xFFFFFFFF, 0
    if moe_blocks:
        mb_f, mb_i, mb_u = "buffer<f32>@mailbox", "buffer<i32>@mailbox", "buffer<u64>@mailbox"
        mb.add_op(
            "moe_publish",
            {
                "params": [f"in {fl}", f"in {fl}", f"in {bf}", f"out {mb_f}", f"out {mb_i}", f"out {mb_f}", f"out {mb_u}", f"out {mb_u}", "u32", "u32", "u32", "u32", "f32"],
                "impl": {"launches": [module_launch("nemo_moe_publish", 1, 512)]},
            },
        )
        mb.add_op("moe_wait", {"params": [f"in {mb_u}"], "impl": {"launches": [{"entry": "memop:wait_u64_ge", "args": [{"param": 0}, {"u64": 1}]}]}})
        mb.add_op("rms_f32", {"params": [f"in {mb_f}", f"in {bf}", f"out {bf}", "u32", "f32"], "impl": {"launches": [module_launch("nemo_rms_f32", 1, 256)]}})

        for slot, blk in enumerate(moe_blocks):
            runs = expert_buffers(tensors, blk["ffn_idx"], n_exp)
            if len(runs) == 2:
                if split_slot != 0xFFFFFFFF:
                    raise SystemExit("More than one MoE layer straddles a shard boundary.")
                split_slot, split_records = slot, len(runs[0]) // 4
            for part, names in enumerate(runs):
                name = f"ram.exp.{blk['ffn_idx']}" + ("" if len(runs) == 1 else "ab"[part])
                em.weight(name, "u8", [len(names) // 4, rec_bytes], names, arena="ram_exp")
                expert_bufs.append(name)
        if len(expert_bufs) > MAX_EXPERT_BUFS:
            raise SystemExit(f"{len(expert_bufs)} expert buffers exceed the kernel's {MAX_EXPERT_BUFS} slots.")
        nb = len(expert_bufs)
        fields = [{"at": 8 * i, "param": i} for i in range(nb)]
        base = 8 * MAX_EXPERT_BUFS
        fields += [{"at": base + 8 * i, "param": nb + i} for i in range(5)]  # x, ids, w, y, watch_value
        scalars = [latent, ehid, top_k, n_exp, split_slot, split_records, 1 if act_quant else 0, 0]
        fields += [{"at": base + 40 + 4 * i, "u32": v} for i, v in enumerate(scalars)]
        mb.add_op(
            "moe_cpu",
            {
                "params": ["in buffer<u8>@ram_exp"] * nb + [f"in {mb_f}", f"in {mb_i}", f"in {mb_f}", f"out {mb_f}", "u64"],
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
                "reads": expert_bufs + ["mb.x", "mb.ids", "mb.w"],
                "writes": ["mb.y"],
                "op": "moe_cpu",
                "args": [{"buf": b} for b in expert_bufs] + [{"buf": "mb.x"}, {"buf": "mb.ids"}, {"buf": "mb.w"}, {"buf": "mb.y"}, {"watch_value": True}],
                "signal": {"buf": "mb.done", "mode": "store_release_u64", "value": 1},
            },
        )

    # ---- decode program --------------------------------------------------
    em.weight("ram.embed", "bf16", [vocab, dim], ["tok_embeddings.weight"], arena="ram_pool")
    em.call(
        "embed",
        "embed_wide",
        [buf("token_ids"), buf("position"), buf("ram.embed"), buf("streams"), {"constant": "DIM"}, u32(nres), {"var": "max_ctx"}, {"var": "seqs"}],
        update_on=["max_ctx", "seqs"],
    )

    def logits3(name: str, prefix: str) -> str:
        """[read | write | retention] logits of one wide-residual connection."""
        return em.weight(name, "bf16", [3 * nres], [f"{prefix}.reader.read_logit", f"{prefix}.writer.write_logit", f"{prefix}.writer.discount.retention_logit"])

    def read(label: str, logit: dict[str, Any], norm: str, dst: str) -> None:
        em.call(label, "wide_read", [buf("streams"), logit, buf(norm), buf(dst), {"constant": "DIM"}, u32(nres), f32(eps)])

    def write(label: str, conn: str, update: str, update2: str | None = None) -> None:
        em.call(
            label,
            "wide_write",
            [buf("streams"), buf(update), buf(update2 or update), buf(conn, 2 * nres), buf(conn, 4 * nres), {"constant": "DIM"}, u32(nres), f32(max_forget), u32(1 if update2 else 0)],
        )

    def gemm(label: str, x: dict[str, Any], w: str, out: str, n: int, k: int, f32_out: bool = False) -> None:
        em.call(label, "gemm_f32" if f32_out else "gemm", [x, buf(w), buf(out), {"var": "tokens"}, u32(n), u32(k)])

    for bi, blk in enumerate(blocks):
        tag = f"b{bi:02d}"
        pre = f"layers.{blk['mix']}"
        conn = logits3(f"w.{tag}.alog", f"{pre}.attention_connection")
        anorm = em.weight(f"w.{tag}.anorm", "bf16", [dim], [f"{pre}.attention_norm.weight"])
        read(f"{tag}.read_mix", buf(conn), anorm, "x_mix")

        moe_slot = None
        if blk["ffn"] == "moe":
            moe_slot = moe_blocks.index(blk)
            slog = em.weight(f"w.{tag}.slog", "bf16", [nres], [f"{pre}.shortcut_moe_reader.read_logit"])
            snorm = em.weight(f"w.{tag}.snorm", "bf16", [dim], [f"{pre}.shortcut_moe_pre_norm.weight"])
            read(f"{tag}.read_shortcut", buf(slog), snorm, "x_sc")
            gate = em.weight(f"w.{tag}.gate", "bf16", [n_exp, dim], [f"{pre}.gate.weight"])
            down = em.weight(f"w.{tag}.down", "bf16", [latent, dim], [f"{pre}.routed_expert_down_proj.weight"])
            rbias = em.weight(f"w.{tag}.rbias", "f32", [n_exp], [f"{pre}.router_biases"])
            gemm(f"{tag}.router", buf("x_sc"), gate, "router_logits", n_exp, dim, f32_out=True)
            gemm(f"{tag}.down_proj", buf("x_sc"), down, "moe_latent", latent, dim)
            em.call(
                f"{tag}.publish",
                "moe_publish",
                [buf("router_logits"), buf(rbias), buf("moe_latent"), buf("mb.x"), buf("mb.ids"), buf("mb.w"), buf("mb.done"), buf("mb.ready"), u32(moe_slot), u32(n_exp), u32(top_k), u32(latent), f32(routed_scale)],
                triggers_worker="moe_worker",
                bypass_signals=["mb.done"],
            )

        if blk["mixer"] == "gdp":
            gi = gdp_blocks.index(blk)
            a = f"{pre}.attention"
            wqkvg = em.weight(f"w.{tag}.qkvg", "bf16", [cdim + gate_dim, dim], [f"{a}.wq.weight", f"{a}.wk.weight", f"{a}.wv.weight", f"{a}.wo_gate.weight"])
            wdb = em.weight(f"w.{tag}.db", "bf16", [vh * (1 + nh), dim], [f"{a}.w_decay.weight", f"{a}.w_beta.weight"])
            wconv = em.weight(f"w.{tag}.conv", "bf16", [cdim, 4], [f"{a}.q_conv1d.weight", f"{a}.k_conv1d.weight", f"{a}.v_conv1d.weight"])
            wdecay = em.weight(f"w.{tag}.decay", "bf16", [2 * vh], [f"{a}.decay.A_log", f"{a}.decay.dt_bias"])
            wonorm = em.weight(f"w.{tag}.onorm", "bf16", [gate_dim], [f"{a}.o_norm.weight"])
            wo = em.weight(f"w.{tag}.wo", "bf16", [dim, gate_dim], [f"{a}.wo.weight"])
            gemm(f"{tag}.qkvg", buf("x_mix"), wqkvg, "gdp_qkvg", cdim + gate_dim, dim)
            gemm(f"{tag}.decay_beta", buf("x_mix"), wdb, "gdp_db", vh * (1 + nh), dim)
            em.call(f"{tag}.conv", "gdp_conv", [buf("gdp_qkvg"), buf("st.gdp_conv", gi * 3 * cdim * 2), buf(wconv), buf("gdp_conv"), u32(cdim)])
            em.call(
                f"{tag}.recur",
                "gdp_recur",
                [buf("gdp_conv"), buf("gdp_db"), buf(wdecay), buf(wdecay, 2 * vh), buf("st.gdp_h", gi * vh * vd * kd * 4), buf("gdp_qkvg", cdim * 2), buf(wonorm), buf("gdp_o"), u32(vh), u32(kd), u32(vd), u32(nh), f32(eps)],
            )
            gemm(f"{tag}.wo", buf("gdp_o"), wo, "mix_out", dim, gate_dim)
        else:
            di = dsa_blocks.index(blk)
            a = f"{pre}.attention"
            wqkv = em.fp8_weight(f"w.{tag}.qkv", [dsa_q + 2 * head_dim, dim], [f"{a}.wq", f"{a}.wk", f"{a}.wv"])
            wo = em.fp8_weight(f"w.{tag}.wo", [dim, dsa_q], [f"{a}.wo"])
            xin = quantise(f"{tag}.quant_in", "x_mix", "x_q", dim)
            gemm(f"{tag}.qkv", buf(xin), wqkv, "dsa_qkv", dsa_q + 2 * head_dim, dim)
            kv_off = di * max_context * head_dim * 2
            em.call(f"{tag}.kv_append", "dsa_append", [buf("dsa_qkv", dsa_q * 2), buf("st.dsa_k", kv_off), buf("st.dsa_v", kv_off), buf("position"), u32(head_dim), u32(max_context), u32(1 if fp8_kv else 0)])
            em.call(f"{tag}.attend", "dsa_attend", [buf("dsa_qkv"), buf("st.dsa_k", kv_off), buf("st.dsa_v", kv_off), buf("position"), buf("dsa_o"), u32(head_dim), u32(max_context)])
            oq = quantise(f"{tag}.quant_o", "dsa_o", "dsa_oq", dsa_q)
            gemm(f"{tag}.wo", buf(oq), wo, "mix_out", dim, dsa_q)
        write(f"{tag}.write_mix", conn, "mix_out")

        if blk["ffn"] == "none":
            continue
        fpre = f"layers.{blk['ffn_idx']}"
        fconn = logits3(f"w.{tag}.flog", f"{fpre}.ffn_connection")
        fnorm = em.weight(f"w.{tag}.fnorm", "bf16", [dim], [f"{fpre}.ffn_norm.weight"])
        read(f"{tag}.read_ffn", buf(fconn), fnorm, "x_ffn")
        if blk["ffn"] == "dense":
            w1 = em.fp8_weight(f"w.{tag}.w1", [dense_hidden, dim], [f"{fpre}.ffn.ffn.w1"])
            w2 = em.fp8_weight(f"w.{tag}.w2", [dim, dense_hidden], [f"{fpre}.ffn.ffn.w2"])
            xin = quantise(f"{tag}.ffn_quant_in", "x_ffn", "x_q", dim)
            gemm(f"{tag}.ffn_w1", buf(xin), w1, "ffn_h", dense_hidden, dim)
            hq = quantise(f"{tag}.ffn_act", "ffn_h", "ffn_hq", dense_hidden, act=True)
            gemm(f"{tag}.ffn_w2", buf(hq), w2, "ffn_out", dim, dense_hidden)
            write(f"{tag}.write_ffn", fconn, "ffn_out")
        else:
            w1 = em.fp8_weight(f"w.{tag}.sw1", [shared_hidden, dim], [f"{fpre}.shared_experts.w1"])
            w2 = em.fp8_weight(f"w.{tag}.sw2", [dim, shared_hidden], [f"{fpre}.shared_experts.w2"])
            rnorm = em.weight(f"w.{tag}.rnorm", "bf16", [latent], [f"{fpre}.routed_expert_norm.weight"])
            up = em.weight(f"w.{tag}.up", "bf16", [dim, latent], [f"{fpre}.routed_expert_up_proj.weight"])
            xin = quantise(f"{tag}.shared_quant_in", "x_ffn", "x_q", dim)
            gemm(f"{tag}.shared_w1", buf(xin), w1, "ffn_h", shared_hidden, dim)
            hq = quantise(f"{tag}.shared_act", "ffn_h", "ffn_hq", shared_hidden, act=True)
            gemm(f"{tag}.shared_w2", buf(hq), w2, "ffn_out", dim, shared_hidden)
            em.call(f"{tag}.wait_cpu", "moe_wait", [buf("mb.done")])
            em.call(f"{tag}.routed_norm", "rms_f32", [buf("mb.y"), buf(rnorm), buf("routed_n"), u32(latent), f32(eps)])
            gemm(f"{tag}.up_proj", buf("routed_n"), up, "routed_up", dim, latent)
            write(f"{tag}.write_ffn", fconn, "routed_up", "ffn_out")

    wread = em.weight("w.readout", "bf16", [nres], ["wide_residual_readout.read_logit"])
    wnorm = em.weight("w.norm", "bf16", [dim], ["norm.weight"])
    whead = em.weight("w.head", "bf16", [vocab, dim], ["output.weight"])
    read("readout", buf(wread), wnorm, "hidden")
    em.call("lm_head", "gemm_f32", [buf("hidden"), buf(whead), buf("logits"), {"var": "tokens"}, {"constant": "VOCAB"}, {"constant": "DIM"}])

    if em.derive_calls:
        mb.add_program("derive", {"derive": True, "calls": em.derive_calls})
    if gdp_blocks:
        mb.add_program(
            "init",
            {
                "init": True,
                "calls": [
                    {"label": "zero_conv", "op": "zero_bf16", "args": [buf("st.gdp_conv"), u32(len(gdp_blocks) * 3 * cdim // 2)]},
                    {"label": "zero_h", "op": "zero_f32", "args": [buf("st.gdp_h"), u32(len(gdp_blocks) * vh * vd * kd)]},
                ],
            },
        )
    decode: dict[str, Any] = {"step": {"max_seqs": 1, "tokens_per_seq": 1}, "graph": True, "calls": em.calls}
    if moe_blocks:
        decode["active_workers"] = ["moe_worker"]
    mb.add_program("decode", decode)
    # `kern-edge serve` only feeds prompts through a variable-length program. Until
    # there is a real multi-token prefill, expose the same single-token graph under
    # that role: with `tokens.max == 1` the server walks the prompt one token at a time.
    mb.add_program("prefill", {**decode, "step": {"max_seqs": 1, "tokens_per_seq": "var"}})
    doc = mb.build()
    # Workspaces that a profile's options leave unreferenced must not be declared.
    used = {a["buf"] for prog in doc["programs"].values() for c in prog["calls"] for a in c["args"] if "buf" in a}
    for worker in doc["workers"].values():
        used.update(worker["reads"] + worker["writes"] + [worker["watch"]["buf"], worker["signal"]["buf"]])
    for name in [n for n, b in doc["buffers"].items() if b["kind"] == "workspace" and n not in used]:
        del doc["buffers"][name]
    return doc
