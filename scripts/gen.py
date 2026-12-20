#!/usr/bin/env python3
"""Self-contained `edge-1` manifest and workload generator for kern-edge model packages.

Emits a valid `schema_version: "edge-1"` manifest into:
  `artifacts/manifests/<gpu_arch>-<cpu_isa>/<profile>.json`
and optionally:
  - generates strictly `10.0`-normalized, monotonically ordered `workloads/{serve,guard}.toml`
    (and `workloads/serve_spec.toml` when speculative decoding uses a dedicated workload) via
    `--write-workloads` (pure CPU, no GPU required),
  - writes/merges gitignored `kern-edge.toml` (`--write-config`, `--set-default`), and
  - validates the manifest via `kern-edge verify --json` (unless `--no-verify`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from nemo_manifest import build_manifest, read_headers  # noqa: E402
from _common import (  # noqa: E402
    ROOT,
    atomic_write_text,
    find_kern_edge_bin,
    load_toml,
    resolve_profile_config,
    resolve_targets,
    tomllib,
)


class ManifestBuilder:
    """Minimal self-contained builder for `schema_version: "edge-1"` manifests."""

    def __init__(self, model_name: str) -> None:
        self.doc: dict[str, Any] = {
            "schema_version": "edge-1",
            "model": model_name,
            "constants": {},
            "calib": {},
            "arenas": {},
            "vars": {},
            "states": {},
            "buffers": {},
            "modules": {},
            "ops": {},
            "workers": {},
            "programs": {},
        }

    def set_moe(self, num_experts_per_layer: int, top_k: int) -> None:
        self.doc["moe"] = {
            "num_experts_per_layer": num_experts_per_layer,
            "top_k": top_k,
        }

    def set_chat(
        self,
        tool_parser: str = "none",
        reasoning_parser: str = "none",
        *,
        tool_call_end_token: str | None = None,
        reasoning_open: str | None = None,
        reasoning_close: str | None = None,
        tool_open: str | None = None,
        tool_close: str | None = None,
        media_placeholder_token: str | None = None,
    ) -> None:
        chat: dict[str, Any] = {
            "tool_parser": tool_parser,
            "reasoning_parser": reasoning_parser,
        }
        optional_fields = {
            "tool_call_end_token": tool_call_end_token,
            "reasoning_open": reasoning_open,
            "reasoning_close": reasoning_close,
            "tool_open": tool_open,
            "tool_close": tool_close,
            "media_placeholder_token": media_placeholder_token,
        }
        for key, val in optional_fields.items():
            if val is not None:
                chat[key] = val
        self.doc["chat"] = chat

    def add_constant(self, name: str, value: int | float) -> None:
        self.doc["constants"][name] = value

    def add_calib(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["calib"][name] = spec

    def add_arena(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["arenas"][name] = spec

    def add_var(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["vars"][name] = spec

    def add_state(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["states"][name] = spec

    def add_buffer(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["buffers"][name] = spec

    def add_module(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["modules"][name] = spec

    def add_op(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["ops"][name] = spec

    def add_worker(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["workers"][name] = spec

    def add_program(self, name: str, spec: dict[str, Any]) -> None:
        self.doc["programs"][name] = spec

    def build(self) -> dict[str, Any]:
        return self.doc


# ---------------------------------------------------------------------------
# Deterministic `10.0`-normalized, monotonically ordered workload generation
# ---------------------------------------------------------------------------

_PHASE_SORT_ORDER = {"prefill": 0, "decode": 1, "spec_decode": 2}


def _fmt_ctx_tag(n: int) -> str:
    if n >= 1048576 and n % 1048576 == 0:
        return f"{n // 1048576}m"
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}k"
    return str(n)


def _merge_and_sort_scenarios(raw_scenarios: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate identical `(phase, rows, seqs, context)` scenarios and sort monotonically by `context * seqs`."""
    merged: dict[tuple[str, int, int, int], dict[str, Any]] = {}
    for sc in raw_scenarios:
        key = (str(sc["phase"]), int(sc["rows"]), int(sc["seqs"]), int(sc["context"]))
        if key in merged:
            merged[key]["weight"] = round(float(merged[key]["weight"]) + float(sc["weight"]), 6)
            if sc.get("synthetic_verify"):
                merged[key]["synthetic_verify"] = True
        else:
            merged[key] = dict(sc)

    ordered = sorted(
        merged.values(),
        key=lambda s: (
            int(s["context"]) * int(s["seqs"]),
            _PHASE_SORT_ORDER.get(str(s["phase"]), 9),
            int(s["seqs"]),
            int(s["context"]),
            int(s["rows"]),
        ),
    )

    # Guarantee unique scenario names after merging.
    used_names: set[str] = set()
    for sc in ordered:
        base_name = str(sc["name"])
        cand = base_name
        suffix = 2
        while cand in used_names:
            cand = f"{base_name}_{suffix}"
            suffix += 1
        sc["name"] = cand
        used_names.add(cand)
    return ordered


def build_serve_scenarios(
    *,
    serve_max_context: int,
    max_seqs: int = 1,
    spec_tokens: int = 0,
    kv_initial_tokens: int | None = None,
) -> list[dict[str, Any]]:
    """Build strictly `10.0`-normalized, monotonically ordered `serve.toml` scenarios.

    Structure (`1.0` = `10%` of the scale-invariant geometric-mean score):
      - Prefill (`2.5`): `1.5` cold multi-chunk (`rows = min(4096, C)`)
        + `1.0` deep cached-prefix tail prefill (`rows = min(4096, C)`, `context > rows`
        crossing `kv_initial_tokens`, aligned with `B = 2` total KV when `max_seqs >= 2`).
      - `BS = 1` everyday decode (`4.0`, or `5.5` when `max_seqs == 1`):
        mandatory raw `M = 1` `decode` floor (`1.0`) + everyday `decode`/`spec_decode`
        across short and medium anchors.
      - `BS = 1` long tail (`1.5`, or `2.0` when `max_seqs == 1`):
        long anchor (`1.0` / `1.5`) + `serve_max_context` ceiling strictly capped at `0.5` (`5%`).
      - `B > 1` concurrency (`2.0` when `max_seqs >= 2`, folded into `BS = 1` when `max_seqs == 1`):
        `1.0` `B = 2` + `1.0` `B = min(4, max_seqs)` (or `2.0` `B = 2` when `max_seqs == 2`).
    """
    c = max(256, int(serve_max_context))
    p = min(4096, c)
    b_max = max(1, int(max_seqs))
    b_hi = min(4, b_max)
    k_spec = max(0, int(spec_tokens))
    k_init = int(kv_initial_tokens) if (kv_initial_tokens is not None and int(kv_initial_tokens) > 0) else min(32768, c)

    use_spec = k_spec > 0
    primary_phase = "spec_decode" if use_spec else "decode"
    primary_rows = k_spec if use_spec else 1
    primary_prefix = "spec" if use_spec else "decode"

    def _primary_sc(name: str, ctx: int, weight: float, iters: int) -> dict[str, Any]:
        sc: dict[str, Any] = {
            "name": name,
            "phase": primary_phase,
            "rows": primary_rows,
            "seqs": 1,
            "context": ctx,
            "weight": weight,
            "warmup": 3,
            "iters": iters,
        }
        if use_spec:
            sc["synthetic_verify"] = True
        return sc

    # Anchor selection avoiding collision with `serve_max_context` ceiling `c` whenever `c > p`.
    ctx_short = p
    if c >= 65536:
        ctx_everyday = 32768
    elif c >= 32768:
        ctx_everyday = 16384
    elif c >= 16384:
        ctx_everyday = 8192
    else:
        ctx_everyday = p

    if c >= 262144:
        ctx_long = 131072
    elif c >= 131072:
        ctx_long = 65536
    else:
        ctx_long = ctx_everyday

    # Deep cached-prefix tail prefill crossing `k_init` (aligned with `B=2` total KV).
    if c > p:
        if c >= 65536:
            ctx_tail = min(c, max(65536, min(c, k_init * 2)))
            # Keep tail context aligned as an even multiple >= 2 * ctx_everyday when feasible.
            if ctx_tail < 2 * ctx_everyday <= c:
                ctx_tail = 2 * ctx_everyday
        else:
            ctx_tail = c
    else:
        ctx_tail = 0

    raw: list[dict[str, Any]] = []

    # 1. Prefill (2.5)
    if ctx_tail > p:
        raw.append(
            {
                "name": f"prefill_{_fmt_ctx_tag(p)}",
                "phase": "prefill",
                "rows": p,
                "seqs": 1,
                "context": p,
                "weight": 1.5,
                "warmup": 1,
                "iters": 2,
            }
        )
        raw.append(
            {
                "name": f"prefill_tail_{_fmt_ctx_tag(ctx_tail)}",
                "phase": "prefill",
                "rows": p,
                "seqs": 1,
                "context": ctx_tail,
                "weight": 1.0,
                "warmup": 1,
                "iters": 2,
            }
        )
    else:
        raw.append(
            {
                "name": f"prefill_{_fmt_ctx_tag(p)}",
                "phase": "prefill",
                "rows": p,
                "seqs": 1,
                "context": p,
                "weight": 2.5,
                "warmup": 1,
                "iters": 2,
            }
        )

    # 2. Everyday BS=1 + 3. Long BS=1 tail + 4. B>1 concurrency
    if b_max >= 2:
        # Everyday BS=1 (4.0): 1.0 mandatory raw M=1 floor + 1.0 short + 2.0 everyday
        raw.append(
            {
                "name": f"decode_b1_ctx{_fmt_ctx_tag(ctx_everyday)}",
                "phase": "decode",
                "rows": 1,
                "seqs": 1,
                "context": ctx_everyday,
                "weight": 1.0,
                "warmup": 3,
                "iters": 15,
            }
        )
        raw.append(_primary_sc(f"{primary_prefix}_ctx{_fmt_ctx_tag(ctx_short)}", ctx_short, 1.0, 15))
        raw.append(_primary_sc(f"{primary_prefix}_ctx{_fmt_ctx_tag(ctx_everyday)}", ctx_everyday, 2.0, 15))

        # Long BS=1 tail (1.5): 1.0 long anchor + 0.5 max_context ceiling
        if c > p:
            raw.append(_primary_sc(f"{primary_prefix}_ctx{_fmt_ctx_tag(ctx_long)}", ctx_long, 1.0, 15))
            raw.append(_primary_sc(f"{primary_prefix}_ctx{_fmt_ctx_tag(c)}", c, 0.5, 10))
        else:
            raw.append(_primary_sc(f"{primary_prefix}_ctx{_fmt_ctx_tag(c)}", c, 1.5, 10))

        # B>1 concurrency (2.0): align B=2 total KV with `ctx_tail` so surviving experts stay warm.
        ctx_b2 = max(256, min(c, (ctx_tail // 2) if ctx_tail > p else ctx_everyday))
        if b_hi == 2:
            raw.append(
                {
                    "name": f"decode_b2_ctx{_fmt_ctx_tag(ctx_b2)}",
                    "phase": "decode",
                    "rows": 1,
                    "seqs": 2,
                    "context": ctx_b2,
                    "weight": 2.0,
                    "warmup": 3,
                    "iters": 15,
                }
            )
        else:
            ctx_bhi = max(256, min(c, ctx_b2))
            raw.append(
                {
                    "name": f"decode_b2_ctx{_fmt_ctx_tag(ctx_b2)}",
                    "phase": "decode",
                    "rows": 1,
                    "seqs": 2,
                    "context": ctx_b2,
                    "weight": 1.0,
                    "warmup": 3,
                    "iters": 15,
                }
            )
            raw.append(
                {
                    "name": f"decode_b{b_hi}_ctx{_fmt_ctx_tag(ctx_bhi)}",
                    "phase": "decode",
                    "rows": 1,
                    "seqs": b_hi,
                    "context": ctx_bhi,
                    "weight": 1.0,
                    "warmup": 3,
                    "iters": 15,
                }
            )
    else:
        # max_seqs == 1 (100% BS=1; B>1 2.0 share folded into BS=1 everyday + long)
        raw.append(
            {
                "name": f"decode_b1_ctx{_fmt_ctx_tag(ctx_everyday)}",
                "phase": "decode",
                "rows": 1,
                "seqs": 1,
                "context": ctx_everyday,
                "weight": 1.0,
                "warmup": 3,
                "iters": 15,
            }
        )
        raw.append(_primary_sc(f"{primary_prefix}_ctx{_fmt_ctx_tag(ctx_short)}", ctx_short, 1.5, 15))
        raw.append(_primary_sc(f"{primary_prefix}_ctx{_fmt_ctx_tag(ctx_everyday)}", ctx_everyday, 3.0, 15))
        if c > p:
            raw.append(_primary_sc(f"{primary_prefix}_ctx{_fmt_ctx_tag(ctx_long)}", ctx_long, 1.5, 15))
            raw.append(_primary_sc(f"{primary_prefix}_ctx{_fmt_ctx_tag(c)}", c, 0.5, 10))
        else:
            raw.append(_primary_sc(f"{primary_prefix}_ctx{_fmt_ctx_tag(c)}", c, 2.0, 10))

    scenarios = _merge_and_sort_scenarios(raw)
    total_w = round(sum(float(s["weight"]) for s in scenarios), 6)
    assert abs(total_w - 10.0) < 1e-6, f"serve workload weight sum {total_w} != 10.0"
    return scenarios


def build_guard_scenarios(
    *,
    serve_max_context: int,
    max_tokens: int = 1024,
    max_seqs: int = 1,
    kv_initial_tokens: int | None = None,
    kv_page_tokens: int = 16,
) -> list[dict[str, Any]]:
    """Build strictly non-speculative, monotonically ordered `guard.toml` scenarios."""
    c = max(256, int(serve_max_context))
    p = min(4096, c)
    small = max(8, min(256, int(max_tokens), c))
    b_max = max(1, int(max_seqs))
    b_hi = min(4, b_max)
    k_init = int(kv_initial_tokens) if (kv_initial_tokens is not None and int(kv_initial_tokens) > 0) else min(32768, c)
    page = max(1, int(kv_page_tokens))

    raw: list[dict[str, Any]] = [
        {
            "name": f"guard_prefill_{small}",
            "phase": "prefill",
            "rows": small,
            "seqs": 1,
            "context": small,
            "weight": 1.0,
            "warmup": 1,
            "iters": 4,
        },
        {
            "name": "guard_decode_short",
            "phase": "decode",
            "rows": 1,
            "seqs": 1,
            "context": min(1024, c),
            "weight": 2.0,
            "warmup": 2,
            "iters": 10,
        },
    ]

    if p > small:
        raw.append(
            {
                "name": "guard_prefill_chunk",
                "phase": "prefill",
                "rows": p,
                "seqs": 1,
                "context": p,
                "weight": 1.0,
                "warmup": 1,
                "iters": 2,
            }
        )

    if b_max >= 2:
        # Orthogonal 100%-resident B>1 guard (`b_hi * ctx_b_guard <= k_init`).
        raw_ctx_b = min(4096, c, max(page, k_init // b_hi))
        ctx_b_guard = max(page, (raw_ctx_b // page) * page)
        raw.append(
            {
                "name": f"guard_decode_b{b_hi}_short",
                "phase": "decode",
                "rows": 1,
                "seqs": b_hi,
                "context": ctx_b_guard,
                "weight": 2.0,
                "warmup": 2,
                "iters": 10,
            }
        )

    long_ctx = min(131072, c)
    if long_ctx > min(1024, c):
        raw.append(
            {
                "name": f"guard_decode_ctx{_fmt_ctx_tag(long_ctx)}",
                "phase": "decode",
                "rows": 1,
                "seqs": 1,
                "context": long_ctx,
                "weight": 2.0,
                "warmup": 2,
                "iters": 10,
            }
        )
    if c > long_ctx:
        raw.append(
            {
                "name": "guard_decode_max_ctx",
                "phase": "decode",
                "rows": 1,
                "seqs": 1,
                "context": c,
                "weight": 2.0,
                "warmup": 2,
                "iters": 8,
            }
        )

    return _merge_and_sort_scenarios(raw)


def render_workload_toml(scenarios: list[dict[str, Any]], header_lines: list[str]) -> str:
    lines = list(header_lines)
    for sc in scenarios:
        lines.append("")
        lines.append("[[scenarios]]")
        lines.append(f'name = {json.dumps(str(sc["name"]))}')
        lines.append(f'phase = {json.dumps(str(sc["phase"]))}')
        lines.append(f'rows = {int(sc["rows"])}')
        lines.append(f'seqs = {int(sc["seqs"])}')
        lines.append(f'context = {int(sc["context"])}')
        lines.append(f'weight = {float(sc["weight"]):g}')
        lines.append(f'warmup = {int(sc["warmup"])}')
        lines.append(f'iters = {int(sc["iters"])}')
        if sc.get("synthetic_verify"):
            lines.append("synthetic_verify = true")
    rendered = "\n".join(lines) + "\n"
    tomllib.loads(rendered)
    return rendered


def generate_workloads_for_model(
    model_cfg: dict[str, Any],
    profile_name: str = "default",
) -> dict[str, str]:
    """Generate `serve.toml`, optional `serve_spec.toml`, and `guard.toml` texts from `model.toml`."""
    pcfg = resolve_profile_config(model_cfg, profile_name)
    serve_max_ctx = int(pcfg.get("serve_max_context", pcfg.get("max_context", 8192)))
    max_tokens = int(pcfg.get("max_tokens", 1024))
    max_seqs = int(pcfg.get("max_seqs", 1))
    kv_page_tokens = int(pcfg.get("kv_page_tokens", 16))
    kv_init_raw = pcfg.get("kv_initial_tokens")
    kv_initial_tokens = int(kv_init_raw) if isinstance(kv_init_raw, int) and kv_init_raw > 0 else None
    spec_tokens = int(pcfg.get("spec_tokens", 0))

    outputs: dict[str, str] = {}
    serve_rel = str(pcfg.get("workload", "workloads/serve.toml"))
    guard_rel = str(pcfg.get("guard", "workloads/guard.toml"))

    if serve_rel == guard_rel:
        serve_rel = "workloads/serve.toml"

    serve_scenarios = build_serve_scenarios(
        serve_max_context=serve_max_ctx,
        max_seqs=max_seqs,
        spec_tokens=spec_tokens if serve_rel != "workloads/serve.toml" or spec_tokens > 0 else 0,
        kv_initial_tokens=kv_initial_tokens,
    )
    serve_header = [
        "# Generated deterministically by `scripts/gen.py --write-workloads`.",
        f"# Profile: `{profile_name}` (`serve_max_context={serve_max_ctx}`, `max_seqs={max_seqs}`, `spec_tokens={spec_tokens}`).",
        "# Strictly 10.0-normalized weights (`80% BS=1 / 20% B>1` when `max_seqs >= 2`),",
        "# ordered by monotonically non-decreasing total KV (`context * seqs`) for stable elastic VMM benching.",
    ]
    outputs[serve_rel] = render_workload_toml(serve_scenarios, serve_header)

    # If the model defines a speculative profile pointing to a distinct workload (e.g. `workloads/serve_spec.toml`),
    # or if `serve_rel` is `serve_spec.toml` and we also want non-speculative `workloads/serve.toml`, emit both.
    if serve_rel != "workloads/serve.toml":
        non_spec = build_serve_scenarios(
            serve_max_context=serve_max_ctx,
            max_seqs=max_seqs,
            spec_tokens=0,
            kv_initial_tokens=kv_initial_tokens,
        )
        outputs["workloads/serve.toml"] = render_workload_toml(
            non_spec,
            [
                "# Generated deterministically by `scripts/gen.py --write-workloads`.",
                f"# Non-speculative primary serving workload (`serve_max_context={serve_max_ctx}`, `max_seqs={max_seqs}`).",
                "# Strictly 10.0-normalized weights, monotonically non-decreasing total KV (`context * seqs`).",
            ],
        )
    else:
        profiles = model_cfg.get("profiles", {})
        if isinstance(profiles, dict):
            for pname in sorted(profiles):
                other_cfg = resolve_profile_config(model_cfg, pname)
                other_spec = int(other_cfg.get("spec_tokens", 0))
                other_wl = str(other_cfg.get("workload", ""))
                if other_spec > 0 and other_wl and other_wl not in outputs and other_wl != guard_rel:
                    spec_sc = build_serve_scenarios(
                        serve_max_context=int(other_cfg.get("serve_max_context", serve_max_ctx)),
                        max_seqs=int(other_cfg.get("max_seqs", max_seqs)),
                        spec_tokens=other_spec,
                        kv_initial_tokens=kv_initial_tokens,
                    )
                    outputs[other_wl] = render_workload_toml(
                        spec_sc,
                        [
                            "# Generated deterministically by `scripts/gen.py --write-workloads`.",
                            f"# Speculative profile `{pname}` (`spec_tokens={other_spec}`, Mode A `--synthetic-verify` + raw M=1 floor).",
                            "# Strictly 10.0-normalized weights, monotonically non-decreasing total KV (`context * seqs`).",
                        ],
                    )

    guard_scenarios = build_guard_scenarios(
        serve_max_context=serve_max_ctx,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        kv_initial_tokens=kv_initial_tokens,
        kv_page_tokens=kv_page_tokens,
    )
    guard_header = [
        "# Generated deterministically by `scripts/gen.py --write-workloads`.",
        f"# Strictly non-speculative guard workload (`serve_max_context={serve_max_ctx}`, `max_seqs={max_seqs}`).",
        "# Ordered by monotonically non-decreasing total KV (`context * seqs`) for stable elastic VMM benching.",
    ]
    outputs[guard_rel] = render_workload_toml(guard_scenarios, guard_header)
    return outputs


def build_layer_calls(num_layers: int) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = [
        {
            "label": "embed",
            "op": "embed_step",
            "update_on": ["max_ctx", "seqs"],
            "args": [
                {"buf": "token_ids"},
                {"buf": "position"},
                {"buf": "expert_cap"},
                {"state": "expert_cache"},
                {"buf": "x_buf"},
                {"var": "tokens"},
                {"constant": "DIM"},
            ],
        }
    ]

    for layer in range(num_layers):
        prev_idx = len(calls) - 1
        pub_idx = len(calls)
        calls.append(
            {
                "label": f"l{layer}.publish",
                "op": "publish_layer",
                "lane": 0,
                "triggers_worker": "cpu_worker",
                "bypass_signals": ["mb.done"],
                "args": [
                    {"buf": "x_buf"},
                    {"buf": "gpu_out"},
                    {"buf": "mb.io_x"},
                    {"buf": "mb.done"},
                    {"buf": "mb.ready"},
                    {"u32": layer},
                    {"var": "tokens"},
                    {"constant": "DIM"},
                ],
            }
        )
        shared_idx = len(calls)
        calls.append(
            {
                "label": f"l{layer}.shared",
                "op": "shared_branch",
                "lane": 1,
                "after": [prev_idx],
                "args": [
                    {"buf": "x_buf"},
                    {"buf": "shared_out"},
                    {"u32": layer},
                    {"var": "tokens"},
                    {"constant": "DIM"},
                ],
            }
        )
        calls.append(
            {
                "label": f"l{layer}.wait_cpu",
                "op": "wait_cpu_done",
                "lane": 0,
                "after": [pub_idx],
                "args": [{"buf": "mb.done"}],
            }
        )
        calls.append(
            {
                "label": f"l{layer}.combine",
                "op": "combine_layer",
                "lane": 0,
                "after": [shared_idx],
                "args": [
                    {"buf": "gpu_out"},
                    {"buf": "mb.io_y"},
                    {"buf": "shared_out"},
                    {"buf": "x_buf"},
                    {"var": "tokens"},
                    {"constant": "DIM"},
                ],
            }
        )

    calls.append(
        {
            "label": "copy_out",
            "op": "copy_output",
            "lane": 0,
            "args": [
                {"buf": "x_buf"},
                {"buf": "out_logits"},
                {"var": "tokens"},
                {"constant": "DIM"},
            ],
        }
    )
    return calls


def validate_build_index(
    build_index: dict[str, Any],
    *,
    gpu_arch: str,
    cpu_isa: str,
    target_triple: str,
    profile_name: str,
    index_path: Path,
) -> None:
    """Fail closed if `build_index.json` `(gpu_arch, cpu_isa, target_triple[, profile])` mismatches."""
    idx_triple = str(build_index.get("target_triple", "")).strip()
    idx_arch = str(build_index.get("gpu_arch", "")).strip()
    idx_isa = str(build_index.get("cpu_isa", "")).strip()
    idx_prof = str(build_index.get("profile", "")).strip()

    mismatches: list[str] = []
    if idx_triple != target_triple:
        mismatches.append(f"target_triple={idx_triple!r} (expected {target_triple!r})")
    if idx_arch != gpu_arch:
        mismatches.append(f"gpu_arch={idx_arch!r} (expected {gpu_arch!r})")
    if idx_isa != cpu_isa:
        mismatches.append(f"cpu_isa={idx_isa!r} (expected {cpu_isa!r})")
    if idx_prof and idx_prof != profile_name:
        mismatches.append(f"profile={idx_prof!r} (expected {profile_name!r})")

    if mismatches:
        raise SystemExit(
            f"Build index `{index_path}` target mismatch: {', '.join(mismatches)}; "
            f"rebuild with `python3 scripts/build.py --arch {gpu_arch} --cpu-isa {cpu_isa}`."
        )


def generate_starter_manifest(
    model_cfg: dict[str, Any],
    profile_name: str,
    profile_cfg: dict[str, Any],
    build_index: dict[str, Any],
    num_layers_override: int | None,
) -> dict[str, Any]:
    mods = build_index.get("modules", {})
    for req in ("example_gpu", "example_cpu"):
        if req not in mods:
            raise SystemExit(
                f"Module `{req}` missing from build_index.json; run `python3 scripts/build.py` first."
            )

    model_name = str(model_cfg.get("model", {}).get("name", "example-model"))
    if num_layers_override is not None:
        if num_layers_override <= 0:
            raise SystemExit(f"`--num-layers` must be a positive integer, got {num_layers_override}.")
        num_layers = num_layers_override
    else:
        num_layers = int(profile_cfg.get("num_layers", 2))
        if num_layers <= 0:
            raise SystemExit(f"Profile `{profile_name}` has invalid num_layers={num_layers} (must be > 0).")
    dim = int(profile_cfg.get("dim", 1024))
    max_seqs = int(profile_cfg.get("max_seqs", 1))
    if max_seqs <= 0:
        raise SystemExit(f"Profile `{profile_name}` has invalid max_seqs={max_seqs} (must be > 0).")
    max_tokens = int(profile_cfg.get("max_tokens", 64))
    if max_tokens < max_seqs:
        raise SystemExit(
            f"Profile `{profile_name}` has max_tokens={max_tokens} < max_seqs={max_seqs}."
        )
    max_context = int(profile_cfg.get("serve_max_context", profile_cfg.get("max_context", 8192)))

    token_buckets = sorted({b for b in (1, 2, 4, 8, 16, 32, 64, max_tokens) if 1 <= b <= max_tokens})
    ctx_buckets = sorted({b for b in (1024, 2048, 4096, 8192, max_context) if 1 <= b <= max_context})

    mb = ManifestBuilder(f"{model_name}-{profile_name}")
    mb.set_moe(num_experts_per_layer=4, top_k=1)

    mb.add_constant("DIM", dim)
    mb.add_constant("NUM_LAYERS", num_layers)

    mb.add_calib(
        "FRAC_Q16",
        {
            "dtype": "u32",
            "default": 16384,
            "min": 0,
            "max": 65536,
            "role": "offload_frac_q16",
        },
    )
    mb.add_calib(
        "CPU_WORKERS",
        {
            "dtype": "u32",
            "default": 4,
            "min": 1,
            "max": 128,
            "role": "cpu_workers",
        },
    )

    mb.add_arena("vram", {"tier": "vram_static"})
    mb.add_arena("elastic", {"tier": "vram_vmm", "chunk_mib": 64, "min_mib": 64})
    mb.add_arena(
        "ram_pool",
        {
            "tier": "host_pinned",
            "numa": "gpu_local",
            "pin_strategy": "pin_after_fill",
            "respect_ram_budget": True,
        },
    )
    mb.add_arena("mailbox", {"tier": "host_mapped", "numa": "gpu_local", "coherent": True})

    mb.add_var(
        "tokens",
        {
            "max": max_tokens,
            "role": "total_tokens",
            "graph_mode": "bucket",
            "buckets": token_buckets,
        },
    )
    mb.add_var(
        "seqs",
        {
            "max": max_seqs,
            "role": "num_seqs",
            "graph_mode": "update_node",
        },
    )
    mb.add_var(
        "max_ctx",
        {
            "max": max_context,
            "role": "max_context",
            "graph_mode": "update_node",
            "buckets": ctx_buckets,
        },
    )

    mb.add_state(
        "expert_cache",
        {
            "arena": "elastic",
            "kind": "byte_pool",
            "min_bytes": 67108864,
            "max_bytes": 134217728,
            "shrink_tail_first": True,
        },
    )

    mb.add_buffer(
        "token_ids",
        {"arena": "vram", "dtype": "i64", "shape": ["tokens"], "kind": "input", "fill": "input_tokens"},
    )
    mb.add_buffer(
        "position",
        {"arena": "vram", "dtype": "i32", "shape": ["tokens"], "kind": "input", "fill": "position"},
    )
    mb.add_buffer(
        "expert_cap",
        {
            "arena": "vram",
            "dtype": "u64",
            "shape": [1],
            "kind": "input",
            "fill": "state_capacity",
            "domain": {"capacity_of": "expert_cache"},
        },
    )
    mb.add_buffer(
        "ram.weights",
        {
            "arena": "ram_pool",
            "dtype": "f32",
            "shape": ["NUM_LAYERS", "DIM"],
            "kind": "carry",
            "preserve_on_reset": True,
        },
    )
    mb.add_buffer("x_buf", {"arena": "vram", "dtype": "f32", "shape": ["tokens", "DIM"], "kind": "workspace"})
    mb.add_buffer("gpu_out", {"arena": "vram", "dtype": "f32", "shape": ["tokens", "DIM"], "kind": "workspace"})
    mb.add_buffer("shared_out", {"arena": "vram", "dtype": "f32", "shape": ["tokens", "DIM"], "kind": "workspace"})
    mb.add_buffer(
        "out_logits",
        {"arena": "vram", "dtype": "f32", "shape": ["tokens", "DIM"], "kind": "output", "fill": "logits"},
    )
    mb.add_buffer(
        "mb.ready",
        {
            "arena": "mailbox",
            "dtype": "u64",
            "shape": [1],
            "align": 64,
            "reset_before_exec": 0,
            "kind": "workspace",
        },
    )
    mb.add_buffer(
        "mb.done",
        {
            "arena": "mailbox",
            "dtype": "u64",
            "shape": [1],
            "align": 64,
            "reset_before_exec": 0,
            "kind": "workspace",
        },
    )
    mb.add_buffer(
        "mb.io_x",
        {"arena": "mailbox", "dtype": "f32", "shape": ["tokens", "DIM"], "align": 64, "kind": "workspace"},
    )
    mb.add_buffer(
        "mb.io_y",
        {"arena": "mailbox", "dtype": "f32", "shape": ["tokens", "DIM"], "align": 64, "kind": "workspace"},
    )

    gpu_mod = mods["example_gpu"]
    cpu_mod = mods["example_cpu"]
    mb.add_module(
        "example_gpu",
        {"target": "cubin", "source": gpu_mod["artifact_filename"], "sha256": gpu_mod["sha256"]},
    )
    mb.add_module(
        "example_cpu",
        {"target": "cpu_cabi", "source": cpu_mod["artifact_filename"], "sha256": cpu_mod["sha256"]},
    )

    total_grid = [{"ceil_div": [{"mul": ["tokens", "DIM"]}, 256]}, 1, 1]

    mb.add_op(
        "init_ram_weights",
        {
            "params": ["out buffer<f32>@ram_pool", "u32", "u32"],
            "impl": {
                "launches": [
                    {
                        "module": "example_gpu",
                        "entry": "init_ram_weights",
                        "grid": [{"ceil_div": [{"mul": ["NUM_LAYERS", "DIM"]}, 256]}, 1, 1],
                        "block": [256, 1, 1],
                    }
                ]
            },
        },
    )
    mb.add_op(
        "embed_step",
        {
            "params": [
                "in buffer<i64>@vram",
                "in buffer<i32>@vram",
                "in buffer<u64>@vram",
                "inout state@elastic",
                "out buffer<f32>@vram",
                "u32",
                "u32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "example_gpu",
                        "entry": "embed_step",
                        "params": ["bytes<56>"],
                        "grid": total_grid,
                        "block": [256, 1, 1],
                        "args": [
                            {
                                "pack": {
                                    "size": 56,
                                    "fields": [
                                        {"at": 0, "param": 0},
                                        {"at": 8, "param": 1},
                                        {"at": 16, "param": 2},
                                        {"at": 24, "param": 3},
                                        {"at": 32, "param": 4},
                                        {"at": 40, "param": 5},
                                        {"at": 44, "param": 6},
                                        {"at": 48, "var": "max_ctx"},
                                        {"at": 52, "var": "seqs"},
                                    ],
                                }
                            }
                        ],
                    }
                ]
            },
        },
    )
    mb.add_op(
        "publish_layer",
        {
            "params": [
                "in buffer<f32>@vram",
                "out buffer<f32>@vram",
                "out buffer<f32>@mailbox",
                "out buffer<u64>@mailbox",
                "out buffer<u64>@mailbox",
                "u32",
                "u32",
                "u32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "example_gpu",
                        "entry": "publish_layer",
                        "params": ["bytes<56>"],
                        "grid": [1, 1, 1],
                        "block": [256, 1, 1],
                        "args": [
                            {
                                "pack": {
                                    "size": 56,
                                    "fields": [
                                        {"at": 0, "param": 0},
                                        {"at": 8, "param": 1},
                                        {"at": 16, "param": 2},
                                        {"at": 24, "param": 3},
                                        {"at": 32, "param": 4},
                                        {"at": 40, "param": 5},
                                        {"at": 44, "param": 6},
                                        {"at": 48, "param": 7},
                                        {"at": 52, "calib": "FRAC_Q16"},
                                    ],
                                }
                            }
                        ],
                    }
                ]
            },
        },
    )
    mb.add_op(
        "shared_branch",
        {
            "params": ["in buffer<f32>@vram", "out buffer<f32>@vram", "u32", "u32", "u32"],
            "impl": {
                "launches": [
                    {
                        "module": "example_gpu",
                        "entry": "shared_branch",
                        "grid": total_grid,
                        "block": [256, 1, 1],
                    }
                ]
            },
        },
    )
    mb.add_op(
        "wait_cpu_done",
        {
            "params": ["in buffer<u64>@mailbox"],
            "impl": {"launches": [{"entry": "memop:wait_u64_ge", "args": [{"param": 0}, {"u64": 1}]}]},
        },
    )
    mb.add_op(
        "combine_layer",
        {
            "params": [
                "in buffer<f32>@vram",
                "in buffer<f32>@mailbox",
                "in buffer<f32>@vram",
                "out buffer<f32>@vram",
                "u32",
                "u32",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "example_gpu",
                        "entry": "combine_layer",
                        "grid": total_grid,
                        "block": [256, 1, 1],
                    }
                ]
            },
        },
    )
    mb.add_op(
        "copy_output",
        {
            "params": ["in buffer<f32>@vram", "out buffer<f32>@vram", "u32", "u32"],
            "impl": {
                "launches": [
                    {
                        "module": "example_gpu",
                        "entry": "copy_output",
                        "grid": total_grid,
                        "block": [256, 1, 1],
                    }
                ]
            },
        },
    )
    mb.add_op(
        "cpu_example_op",
        {
            "params": [
                "in buffer<f32>@ram_pool",
                "in buffer<f32>@mailbox",
                "out buffer<f32>@mailbox",
                "u64",
            ],
            "impl": {
                "launches": [
                    {
                        "module": "example_cpu",
                        "entry": "kern_cpu_example_op",
                        "params": ["bytes<40>"],
                        "args": [
                            {
                                "pack": {
                                    "size": 40,
                                    "fields": [
                                        {"at": 0, "param": 0},
                                        {"at": 8, "param": 1},
                                        {"at": 16, "param": 2},
                                        {"at": 24, "param": 3},
                                        {"at": 32, "calib": "FRAC_Q16"},
                                        {"at": 36, "u32": 0},
                                    ],
                                }
                            }
                        ],
                    }
                ]
            },
        },
    )

    mb.add_worker(
        "cpu_worker",
        {
            "device": "cpu",
            "numa": "gpu_local",
            "threads": {"calib": "CPU_WORKERS"},
            "spin_budget": 32768,
            "watch": {"buf": "mb.ready", "mode": "nonzero_u64", "clear_on_ack": True},
            "reads": ["ram.weights", "mb.io_x"],
            "writes": ["mb.io_y"],
            "op": "cpu_example_op",
            "args": [
                {"buf": "ram.weights"},
                {"buf": "mb.io_x"},
                {"buf": "mb.io_y"},
                {"watch_value": True},
            ],
            "signal": {"buf": "mb.done", "mode": "store_release_u64", "value": 1},
        },
    )

    mb.add_program(
        "init",
        {
            "init": True,
            "calls": [
                {
                    "label": "init_weights",
                    "op": "init_ram_weights",
                    "preserve_on_reset": True,
                    "args": [
                        {"buf": "ram.weights"},
                        {"constant": "NUM_LAYERS"},
                        {"constant": "DIM"},
                    ],
                }
            ],
        },
    )

    step_calls = build_layer_calls(num_layers)
    mb.add_program(
        "prefill",
        {
            "step": {"max_seqs": max_seqs, "tokens_per_seq": "var"},
            "graph": True,
            "active_workers": ["cpu_worker"],
            "calls": step_calls,
        },
    )
    mb.add_program(
        "decode",
        {
            "step": {"max_seqs": max_seqs, "tokens_per_seq": 1},
            "graph": True,
            "active_workers": ["cpu_worker"],
            "calls": step_calls,
        },
    )
    return mb.build()


def rel_or_abs(path: Path, base: Path = ROOT) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except ValueError:
        return str(path.resolve())


def _toml_key(key: str) -> str:
    if key and all(ch.isalnum() or ch in {"_", "-"} for ch in key):
        return key
    return json.dumps(key)


def _toml_scalar(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return repr(val)
    if isinstance(val, str):
        return json.dumps(val)
    raise TypeError(f"Unsupported TOML scalar value in kern-edge.toml: {val!r}")


def _render_kern_edge_toml(doc: dict[str, Any]) -> str:
    lines = ["# Auto-generated/merged by scripts/gen.py --write-config (gitignored)."]
    top_order = (
        "default_target",
        "gpu",
        "machine",
        "nvme_dir",
        "kew_cache_dir",
        "kew_cache",
        "weights_dir",
        "weights",
        "tokenizer_dir",
        "tokenizer",
        "kernels_dir",
        "kernels",
        "ram_budget",
        "preserve_expert_cache",
    )
    top_scalars = {k: v for k, v in doc.items() if k not in {"defaults", "targets"}}
    emitted: set[str] = set()
    for key in top_order:
        if key in top_scalars:
            lines.append(f"{_toml_key(key)} = {_toml_scalar(top_scalars[key])}")
            emitted.add(key)
    for key in sorted(top_scalars):
        if key not in emitted:
            lines.append(f"{_toml_key(key)} = {_toml_scalar(top_scalars[key])}")

    target_order = (
        "gpu",
        "manifest",
        "reference",
        "kernels",
        "kernels_dir",
        "weights",
        "weights_dir",
        "draft_weights",
        "tokenizer",
        "tokenizer_dir",
        "kew_cache",
        "kew_cache_dir",
        "machine",
        "workload",
        "nvme_dir",
        "ram_budget",
        "preserve_expert_cache",
    )

    def _emit_table(header: str, tbl: dict[str, Any]) -> None:
        lines.append("")
        lines.append(f"[{header}]")
        done: set[str] = set()
        for key in target_order:
            if key in tbl:
                lines.append(f"{_toml_key(key)} = {_toml_scalar(tbl[key])}")
                done.add(key)
        for key in sorted(tbl):
            if key not in done:
                lines.append(f"{_toml_key(key)} = {_toml_scalar(tbl[key])}")

    defaults = doc.get("defaults")
    if isinstance(defaults, dict) and defaults:
        _emit_table("defaults", defaults)

    targets = doc.get("targets", {})
    if isinstance(targets, dict):
        for tname in sorted(targets):
            tcfg = targets[tname]
            if isinstance(tcfg, dict):
                _emit_table(f"targets.{_toml_key(tname)}", tcfg)

    rendered = "\n".join(lines) + "\n"
    tomllib.loads(rendered)
    return rendered


def write_kern_edge_toml(
    manifest_out: Path,
    kernels_dir: Path,
    profile_name: str,
    profile_cfg: dict[str, Any],
    machine_path: Path | None,
    checkpoint: Path | None,
    draft_weights: Path | None = None,
    kew_cache: Path | None = None,
    nvme_dir: Path | None = None,
    cfg_path: Path | None = None,
    *,
    gpu: int | None = None,
    set_default: bool = False,
) -> Path:
    target_cfg_path = cfg_path if cfg_path is not None else (ROOT / "kern-edge.toml")
    base_dir = target_cfg_path.parent
    doc: dict[str, Any] = load_toml(target_cfg_path) if target_cfg_path.is_file() else {}

    if gpu is not None:
        doc["gpu"] = int(gpu)
    else:
        doc.setdefault("gpu", 0)

    existing_targets = doc.get("targets") if isinstance(doc.get("targets"), dict) else {}
    has_effective_default = bool(doc.get("default_target")) or ("default" in existing_targets)
    if set_default or not has_effective_default:
        doc["default_target"] = profile_name

    if machine_path is not None and machine_path.is_file():
        doc["machine"] = rel_or_abs(machine_path, base=base_dir)
    elif "machine" not in doc and (ROOT / "machine.toml").is_file():
        doc["machine"] = rel_or_abs(ROOT / "machine.toml", base=base_dir)

    if nvme_dir is not None:
        doc["nvme_dir"] = rel_or_abs(nvme_dir, base=base_dir)

    targets = doc.setdefault("targets", {})
    if not isinstance(targets, dict):
        targets = {}
        doc["targets"] = targets

    existing_target = targets.get(profile_name)
    tcfg: dict[str, Any] = dict(existing_target) if isinstance(existing_target, dict) else {}
    new_manifest_rel = rel_or_abs(manifest_out, base=base_dir)
    tcfg["manifest"] = new_manifest_rel

    # Refresh `reference` if unset or pointing to a different target triple / stale path.
    old_ref = tcfg.get("reference")
    keep_ref = False
    if isinstance(old_ref, str) and old_ref.strip():
        old_ref_path = Path(old_ref) if Path(old_ref).is_absolute() else (base_dir / old_ref)
        if old_ref_path.resolve().parent == manifest_out.resolve().parent and old_ref_path.is_file():
            keep_ref = True
    if not keep_ref:
        tcfg["reference"] = new_manifest_rel

    tcfg.pop("kernels_dir", None)
    tcfg["kernels"] = rel_or_abs(kernels_dir, base=base_dir)
    if gpu is not None:
        tcfg["gpu"] = int(gpu)
    if checkpoint is not None:
        tcfg.pop("weights_dir", None)
        tcfg.pop("tokenizer_dir", None)
        tcfg["weights"] = rel_or_abs(checkpoint, base=base_dir)
        # The checkpoint may ship a non-HF tokenizer; then use the converted one, if built.
        converted = ROOT / "artifacts" / "tokenizer"
        if (checkpoint / "tokenizer.json").is_file():
            tcfg["tokenizer"] = rel_or_abs(checkpoint, base=base_dir)
        elif (converted / "tokenizer.json").is_file():
            tcfg["tokenizer"] = rel_or_abs(converted, base=base_dir)
        else:
            tcfg.pop("tokenizer", None)
    if draft_weights is not None:
        tcfg["draft_weights"] = rel_or_abs(draft_weights, base=base_dir)
    if kew_cache is not None:
        tcfg.pop("kew_cache_dir", None)
        tcfg["kew_cache"] = rel_or_abs(kew_cache, base=base_dir)
    workload = str(profile_cfg.get("workload", "workloads/serve.toml"))
    if "workload" not in tcfg and (ROOT / workload).is_file():
        tcfg["workload"] = rel_or_abs(ROOT / workload, base=base_dir)

    targets[profile_name] = tcfg
    atomic_write_text(target_cfg_path, _render_kern_edge_toml(doc))
    return target_cfg_path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Generate and verify an edge-1 manifest (and workloads).")
    ap.add_argument("--profile", default="default", help="Profile name in model.toml (default: default)")
    ap.add_argument("--machine", type=Path, default=None, help="Optional machine.toml path")
    ap.add_argument("--gpu", type=int, default=None, help="CUDA device index (default: 0)")
    ap.add_argument("--arch", default="", help="Target CUDA SM architecture (e.g. sm_89, sm_121)")
    ap.add_argument("--cpu-isa", default="", help="Target host CPU ISA tier (e.g. avx512_vnni)")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Optional model checkpoint directory")
    ap.add_argument("--draft-weights", type=Path, default=None, help="Optional draft model weights directory")
    ap.add_argument("--kew-cache", type=Path, default=None, help="Optional local .kew cache directory")
    ap.add_argument("--nvme-dir", type=Path, default=None, help="Optional NVMe spill scratch directory")
    ap.add_argument("--num-layers", type=int, default=None, help="Override layer count from profile")
    ap.add_argument("--build-index", type=Path, default=None, help="Optional explicit build_index.json path")
    ap.add_argument(
        "--write-workloads",
        action="store_true",
        help="Deterministically generate 10.0-normalized monotonic workloads/{serve,guard}.toml from model.toml",
    )
    ap.add_argument("--write-config", action="store_true", help="Write/merge local gitignored kern-edge.toml")
    ap.add_argument(
        "--set-default",
        action="store_true",
        help="When combined with --write-config, update `default_target` in kern-edge.toml to --profile",
    )
    ap.add_argument("--out", type=Path, default=None, help="Output manifest JSON path")
    ap.add_argument("--no-verify", action="store_true", help="Skip running `kern-edge verify --json`")
    ap.add_argument("--kern-edge-bin", default="", help="Optional path to `kern-edge` binary")
    args = ap.parse_args(argv)

    if args.num_layers is not None and args.num_layers <= 0:
        raise SystemExit(f"`--num-layers` must be a positive integer, got {args.num_layers}.")

    model_cfg = load_toml(ROOT / "model.toml")
    profile_cfg = resolve_profile_config(model_cfg, args.profile)

    if args.write_workloads:
        wl_docs = generate_workloads_for_model(model_cfg, args.profile)
        for rel_path, content in sorted(wl_docs.items()):
            dest = ROOT / rel_path
            atomic_write_text(dest, content)
            print(f"Wrote workload: {rel_or_abs(dest)}")
        if args.out is None and not args.write_config and args.build_index is None:
            return

    gpu_index = 0 if args.gpu is None else int(args.gpu)
    gpu_arch, cpu_isa = resolve_targets(
        machine_path=args.machine,
        arch_arg=args.arch,
        cpu_isa_arg=args.cpu_isa,
        gpu_index=gpu_index,
        model_cfg=model_cfg,
    )
    target_triple = f"{gpu_arch}-{cpu_isa}"

    index_path = args.build_index or (ROOT / "build" / target_triple / "build_index.json")
    if not index_path.is_file():
        raise SystemExit(
            f"Missing build index `{index_path}`; run `python3 scripts/build.py --arch {gpu_arch} --cpu-isa {cpu_isa}` first."
        )
    try:
        build_index = json.loads(index_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON in build index `{index_path}`: {exc}") from exc

    validate_build_index(
        build_index,
        gpu_arch=gpu_arch,
        cpu_isa=cpu_isa,
        target_triple=target_triple,
        profile_name=args.profile,
        index_path=index_path,
    )
    kernels_dir = ROOT / build_index["artifacts_dir"]

    if str(model_cfg.get("model", {}).get("model_type", "")) == "nemochonk":
        checkpoint = args.checkpoint or (Path(os.environ["NEMO_CKPT"]) if os.environ.get("NEMO_CKPT") else None)
        if checkpoint is None or not checkpoint.is_dir():
            raise SystemExit("This model needs `--checkpoint <dir>` (or NEMO_CKPT): expert buffers follow the shard layout.")
        args.checkpoint = checkpoint
        params_path = checkpoint / "params.json"
        if not params_path.is_file():
            params_path = ROOT / "checkpoint-meta" / "params.json"
        num_blocks = args.num_layers if args.num_layers is not None else profile_cfg.get("num_blocks")
        dense_q8 = str(profile_cfg.get("dense_q8", "off"))
        manifest = build_manifest(
            # Full-depth profiles share one manifest model name, and with it one `.kew`
            # weight cache; reduced-depth bring-up profiles keep a suffix.
            # One-byte dense weights are other tensors: such profiles have a cache of their own.
            ManifestBuilder(model_cfg["model"]["name"] + (f"-{args.profile}" if num_blocks else "") + (f"-q8{dense_q8}" if dense_q8 != "off" and not num_blocks else "")),
            params=json.loads(params_path.read_text(encoding="utf-8")),
            tensors=read_headers(checkpoint),
            build_index=build_index,
            max_context=int(profile_cfg.get("serve_max_context", 2048)),
            num_blocks=int(num_blocks) if num_blocks else None,
            act_quant=bool(profile_cfg.get("act_quant", True)),
            fp8_kv=bool(profile_cfg.get("fp8_kv", True)),
            fp8_weights=bool(profile_cfg.get("fp8_weights", True)),
            pin_experts=str(profile_cfg.get("topology", "cpu_all")) == "uva",
            max_tokens=int(profile_cfg.get("max_tokens", 1)),
            dsa_topk=int(profile_cfg["dsa_topk"]) if "dsa_topk" in profile_cfg else None,
            cache_slots=int(profile_cfg.get("expert_cache_slots", 0)),
            dense_q8=dense_q8,
            fetch_ahead=bool(profile_cfg.get("fetch_ahead", False)),
            spec_tokens=int(profile_cfg.get("spec_tokens", 0)),
            expert_cols=bool(profile_cfg.get("expert_cols", False)),
        )
    else:
        manifest = generate_starter_manifest(
            model_cfg=model_cfg,
            profile_name=args.profile,
            profile_cfg=profile_cfg,
            build_index=build_index,
            num_layers_override=args.num_layers,
        )

    out_path = args.out or (ROOT / "artifacts" / "manifests" / target_triple / f"{args.profile}.json")
    atomic_write_text(out_path, json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote manifest: {rel_or_abs(out_path)}")

    if args.write_config:
        cfg_path = write_kern_edge_toml(
            manifest_out=out_path,
            kernels_dir=kernels_dir,
            profile_name=args.profile,
            profile_cfg=profile_cfg,
            machine_path=args.machine,
            checkpoint=args.checkpoint,
            draft_weights=args.draft_weights,
            kew_cache=args.kew_cache,
            nvme_dir=args.nvme_dir,
            gpu=args.gpu,
            set_default=args.set_default,
        )
        print(f"Wrote config:   {rel_or_abs(cfg_path)}")

    if not args.no_verify:
        kern_edge = find_kern_edge_bin(args.kern_edge_bin)
        if kern_edge is None:
            raise SystemExit(
                "Could not locate `kern-edge` binary to verify manifest "
                "(pass `--kern-edge-bin`, set `KERN_EDGE_BIN`, add to `PATH`, or pass `--no-verify`)."
            )
        eff_machine = (
            args.machine.resolve()
            if (args.machine is not None and args.machine.is_file())
            else ((ROOT / "machine.toml").resolve() if (ROOT / "machine.toml").is_file() else None)
        )
        cmd = [
            str(kern_edge),
            "verify",
            str(out_path.resolve()),
            "--kernels",
            str(kernels_dir.resolve()),
            "--json",
        ]
        if eff_machine is not None:
            cmd.extend(["--machine", str(eff_machine)])
        if args.checkpoint is not None:
            cmd.extend(["--weights", str(args.checkpoint.resolve())])
        if args.draft_weights is not None:
            cmd.extend(["--draft-weights", str(args.draft_weights.resolve())])
        if args.kew_cache is not None:
            cmd.extend(["--kew-cache", str(args.kew_cache.resolve())])
        with tempfile.TemporaryDirectory(prefix="kern-edge-verify-") as tmpdir:
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=tmpdir,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=120.0,
                )
            except subprocess.TimeoutExpired as exc:
                raise SystemExit("`kern-edge verify` timed out after 120s") from exc
        if proc.returncode != 0:
            raise SystemExit(f"`kern-edge verify` failed:\n{proc.stdout}\n{proc.stderr}")
        print(f"Verified:       {proc.stdout.strip()}")


if __name__ == "__main__":
    main()
