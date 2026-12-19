#!/usr/bin/env python3
"""Emit 4-engine analytical `op_specs.json` (schema v1) for `system-roofline`.

Covers GPU VRAM, PCIe DMA/mailbox, CPU DRAM/compute, and NVMe I/O for every starter
operator in `scripts/gen.py` so roofline triage reports `0 NEEDS-SPEC`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _common import ROOT, atomic_write_text, load_toml, resolve_profile_config  # noqa: E402


def build_base_ops(dim: int, num_layers: int) -> dict[str, dict[str, Any]]:
    """Analytical per-call 4-engine resource formulas for starter ops."""
    elem_b = 4  # f32 starter buffers
    return {
        "init_ram_weights": {
            "engine": "gpu",
            "op_class": "elementwise_write",
            "dtype": "fp32",
            "is_fusable_glue": False,
            "l2_resident": False,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": num_layers * dim * 4,
            "pcie_bytes": num_layers * dim * elem_b,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "embed_step": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "is_fusable_glue": True,
            "l2_resident": False,
            "vram_bytes_read": "tokens * 12 + 8",
            "vram_bytes_write": f"tokens * {dim} * {elem_b} + 8",
            "flops": f"tokens * {dim} * 6",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "publish_layer": {
            "engine": "gpu",
            "op_class": "doorbell_publish",
            "dtype": "fp32",
            "is_fusable_glue": False,
            "l2_resident": False,
            "vram_bytes_read": f"tokens * {dim} * {elem_b}",
            "vram_bytes_write": f"tokens * {dim} * {elem_b}",
            "flops": f"tokens * {dim}",
            "pcie_bytes": f"tokens * {dim} * {elem_b} + 16",
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "shared_branch": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "is_fusable_glue": False,
            "l2_resident": False,
            "vram_bytes_read": f"tokens * {dim} * {elem_b}",
            "vram_bytes_write": f"tokens * {dim} * {elem_b}",
            "flops": f"tokens * {dim} * 2",
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "wait_cpu_done": {
            "engine": "gpu",
            "op_class": "memop_wait",
            "dtype": "fp32",
            "launch_only": True,
            "launches_per_call": 0,
            "is_fusable_glue": False,
            "l2_resident": False,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": 8,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "combine_layer": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "is_fusable_glue": True,
            "l2_resident": False,
            "vram_bytes_read": f"2 * tokens * {dim} * {elem_b}",
            "vram_bytes_write": f"tokens * {dim} * {elem_b}",
            "flops": f"tokens * {dim} * 2",
            "pcie_bytes": f"tokens * {dim} * {elem_b}",
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "copy_output": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "is_fusable_glue": True,
            "l2_resident": False,
            "vram_bytes_read": f"tokens * {dim} * {elem_b}",
            "vram_bytes_write": f"tokens * {dim} * {elem_b}",
            "flops": 0,
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "cpu_example_op": {
            "engine": "cpu",
            "op_class": "cpu_vector_op",
            "dtype": "fp32",
            "is_fusable_glue": False,
            "l2_resident": False,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": 0,
            "cpu_dram_bytes": f"(2 * tokens * {dim} + {dim}) * {elem_b}",
            "cpu_flops": f"tokens * {dim} * 2",
            "nvme_bytes": 0,
        },
    }


def eval_scenario_totals(
    dim: int,
    num_layers: int,
    rows: int,
    seqs: int,
    chunks: int = 1,
) -> dict[str, dict[str, Any]]:
    """Exact per-scenario integer totals across all layers and chunks for one step.

    When adapting to a real model, scale per-sequence states (recurrent/SSM state, KV reads)
    by `seqs` (`sum_context = context * seqs`) for `B > 1` scenarios, and price offloaded
    weight/KV traffic using live per-scenario `vmm_expert_mib` / `vmm_kv_mib` / `offload_frac_q16`.
    """
    eff_chunks = max(1, int(chunks))
    tokens = rows * seqs
    elem_b = 4
    vec_b = tokens * dim * elem_b
    w_row_b = dim * elem_b
    layer_calls = num_layers * eff_chunks

    return {
        "embed_step": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "is_fusable_glue": True,
            "per_scenario": True,
            "calls": eff_chunks,
            "launches_per_call": eff_chunks,
            "vram_bytes_read": tokens * 12 + eff_chunks * 8,
            "vram_bytes_write": vec_b + eff_chunks * 8,
            "flops": tokens * dim * 6,
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "publish_layer": {
            "engine": "gpu",
            "op_class": "doorbell_publish",
            "dtype": "fp32",
            "is_fusable_glue": False,
            "per_scenario": True,
            "calls": layer_calls,
            "launches_per_call": layer_calls,
            "vram_bytes_read": num_layers * vec_b,
            "vram_bytes_write": num_layers * vec_b,
            "flops": num_layers * tokens * dim,
            "pcie_bytes": num_layers * vec_b + layer_calls * 16,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "shared_branch": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "is_fusable_glue": False,
            "per_scenario": True,
            "calls": layer_calls,
            "launches_per_call": layer_calls,
            "vram_bytes_read": num_layers * vec_b,
            "vram_bytes_write": num_layers * vec_b,
            "flops": num_layers * tokens * dim * 2,
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "wait_cpu_done": {
            "engine": "gpu",
            "op_class": "memop_wait",
            "dtype": "fp32",
            "launch_only": True,
            "is_fusable_glue": False,
            "per_scenario": True,
            "calls": layer_calls,
            "launches_per_call": 0,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": layer_calls * 8,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "combine_layer": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "is_fusable_glue": True,
            "per_scenario": True,
            "calls": layer_calls,
            "launches_per_call": layer_calls,
            "vram_bytes_read": num_layers * 2 * vec_b,
            "vram_bytes_write": num_layers * vec_b,
            "flops": num_layers * tokens * dim * 2,
            "pcie_bytes": num_layers * vec_b,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "copy_output": {
            "engine": "gpu",
            "op_class": "elementwise_rw",
            "dtype": "fp32",
            "is_fusable_glue": True,
            "per_scenario": True,
            "calls": eff_chunks,
            "launches_per_call": eff_chunks,
            "vram_bytes_read": vec_b,
            "vram_bytes_write": vec_b,
            "flops": 0,
            "pcie_bytes": 0,
            "cpu_dram_bytes": 0,
            "cpu_flops": 0,
            "nvme_bytes": 0,
        },
        "cpu_example_op": {
            "engine": "cpu",
            "op_class": "cpu_vector_op",
            "dtype": "fp32",
            "is_fusable_glue": False,
            "per_scenario": True,
            "calls": layer_calls,
            "launches_per_call": 0,
            "vram_bytes_read": 0,
            "vram_bytes_write": 0,
            "flops": 0,
            "pcie_bytes": 0,
            "cpu_dram_bytes": num_layers * 2 * vec_b + layer_calls * w_row_b,
            "cpu_flops": num_layers * tokens * dim * 2,
            "nvme_bytes": 0,
        },
    }


def _coerce_context_int(val: Any, default: int = 1) -> int:
    if isinstance(val, list):
        nums = [int(x) for x in val if isinstance(x, (int, float)) and not isinstance(x, bool)]
        return max(1, max(nums)) if nums else default
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return max(1, int(val))
    return default


def _coerce_rows_int(sc: dict[str, Any], default_spec_rows: int = 1) -> int:
    raw_rows = sc.get("rows")
    if isinstance(raw_rows, int) and not isinstance(raw_rows, bool) and raw_rows >= 1:
        return raw_rows
    raw_toks = sc.get("tokens")
    if isinstance(raw_toks, int) and not isinstance(raw_toks, bool) and raw_toks >= 1:
        return raw_toks
    phase = str(sc.get("phase", "decode"))
    if isinstance(raw_toks, list):
        if phase == "spec_decode":
            return max(1, default_spec_rows)
        if phase == "prefill":
            return max(1, len(raw_toks))
        return 1
    return max(1, default_spec_rows) if phase == "spec_decode" else 1


def _load_workload_dims(
    workload_path: Path | None,
    *,
    default_spec_rows: int = 1,
    max_tokens: int = 4096,
) -> dict[str, tuple[int, int, int, int]]:
    if workload_path is None or not workload_path.is_file():
        return {}
    wcfg = load_toml(workload_path)
    dims: dict[str, tuple[int, int, int, int]] = {}
    for sc in wcfg.get("scenarios", []):
        name = str(sc["name"])
        phase = str(sc.get("phase", "decode"))
        rows = _coerce_rows_int(sc, default_spec_rows=default_spec_rows)
        seqs = max(1, int(sc.get("seqs", 1)))
        context = _coerce_context_int(sc.get("context", rows if phase == "prefill" else 1), default=1)
        if phase == "prefill":
            per_seq_chunk = max(1, max_tokens // seqs)
            chunks = max(1, math.ceil(rows / per_seq_chunk))
        else:
            chunks = 1
        dims[name] = (rows, seqs, context, chunks)
    return dims


def _extract_vmm_meta(sc: dict[str, Any], *, is_abba: bool) -> dict[str, Any]:
    """Read `0abe519` per-scenario elastic VMM & offload policy fields when present."""
    meta: dict[str, Any] = {}
    if is_abba:
        for base_key in ("vmm_kv_mib", "vmm_expert_mib", "offload_frac_q16"):
            cand_key = f"cand_{base_key}"
            ref_key = f"ref_{base_key}"
            if cand_key in sc:
                meta[base_key] = sc[cand_key]
                meta[cand_key] = sc[cand_key]
            if ref_key in sc:
                meta[ref_key] = sc[ref_key]
                if base_key not in meta:
                    meta[base_key] = sc[ref_key]
    else:
        for base_key in ("vmm_kv_mib", "vmm_expert_mib", "offload_frac_q16"):
            if base_key in sc:
                meta[base_key] = sc[base_key]
    return meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Emit 4-engine op_specs.json (schema v1) for system-roofline.")
    ap.add_argument("--profile", default="default", help="Profile in model.toml (default: default)")
    ap.add_argument("--manifest", type=Path, default=None, help="Optional edge-1 manifest to cross-check op coverage")
    ap.add_argument(
        "--workload",
        type=Path,
        default=None,
        help="Workload TOML with [[scenarios]] (default: profile workload or workloads/serve.toml)",
    )
    ap.add_argument("--bench", type=Path, default=None, help="Optional kern-edge bench JSON output (single or ABBA compare)")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / ".kern-edge" / "optimize" / "op_specs.json",
        help="Output op_specs.json path",
    )
    args = ap.parse_args(argv)

    model_cfg = load_toml(ROOT / "model.toml")
    profile_cfg = resolve_profile_config(model_cfg, args.profile)
    model_name = str(model_cfg.get("model", {}).get("name", "example-model"))
    dim = int(profile_cfg.get("dim", 1024))
    num_layers = int(profile_cfg.get("num_layers", 2))
    max_tokens = max(1, int(profile_cfg.get("max_tokens", 64)))
    spec_rows = max(1, int(profile_cfg.get("spec_tokens", 0) or 1))

    if args.manifest is not None:
        if not args.manifest.is_file():
            raise SystemExit(f"Manifest not found: {args.manifest}")
        try:
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid JSON in manifest `{args.manifest}`: {exc}") from exc
        consts = manifest.get("constants", {})
        dim = int(consts.get("DIM", dim))
        num_layers = int(consts.get("NUM_LAYERS", num_layers))
    else:
        manifest = None

    if args.bench is not None and not args.bench.is_file():
        raise SystemExit(f"Bench JSON not found: {args.bench}")
    if args.workload is not None and not args.workload.is_file():
        raise SystemExit(f"Workload TOML not found: {args.workload}")

    profile_workload = ROOT / str(profile_cfg.get("workload", "workloads/serve.toml"))
    default_workload = profile_workload if profile_workload.is_file() else (ROOT / "workloads" / "serve.toml")
    eff_workload = (
        args.workload
        if args.workload is not None
        else (default_workload if default_workload.is_file() else None)
    )
    if args.bench is None and eff_workload is None:
        raise SystemExit(
            f"Default workload not found: {default_workload} (pass `--workload <path>` or `--bench <path>`)."
        )

    ops = build_base_ops(dim=dim, num_layers=num_layers)
    by_scenario: dict[str, dict[str, Any]] = {}
    scenario_dims: dict[str, tuple[int, int, int, int]] = {}
    scenario_vmm: dict[str, dict[str, Any]] = {}

    if args.bench is not None:
        try:
            bench = json.loads(args.bench.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid JSON in bench output `{args.bench}`: {exc}") from exc
        workload_dims = _load_workload_dims(
            eff_workload, default_spec_rows=spec_rows, max_tokens=max_tokens
        )
        is_abba = bench.get("mode") == "abba_compare"
        for sc in bench.get("scenarios", []):
            name = str(sc["name"])
            if "rows" in sc and "seqs" in sc:
                rows = max(1, int(sc["rows"]))
                seqs = max(1, int(sc["seqs"]))
                fallback = workload_dims.get(name, (rows, seqs, 1, 1))
                context = _coerce_context_int(sc.get("context", fallback[2]), default=fallback[2])
                chunks = max(1, int(sc.get("chunks", fallback[3])))
            elif name in workload_dims:
                rows, seqs, context, chunks = workload_dims[name]
                if "chunks" in sc:
                    chunks = max(1, int(sc["chunks"]))
            else:
                raise SystemExit(
                    f"Scenario `{name}` in `{args.bench}` lacks `rows`/`seqs` and was not found in workload "
                    f"`{eff_workload}`."
                )
            by_scenario[name] = eval_scenario_totals(dim, num_layers, rows, seqs, chunks=chunks)
            scenario_dims[name] = (rows, seqs, context, chunks)
            vmm_meta = _extract_vmm_meta(sc, is_abba=is_abba)
            if vmm_meta:
                scenario_vmm[name] = vmm_meta
    elif eff_workload is not None:
        for name, (rows, seqs, context, chunks) in _load_workload_dims(
            eff_workload, default_spec_rows=spec_rows, max_tokens=max_tokens
        ).items():
            by_scenario[name] = eval_scenario_totals(dim, num_layers, rows, seqs, chunks=chunks)
            scenario_dims[name] = (rows, seqs, context, chunks)

    if not by_scenario:
        raise SystemExit("No scenarios found in `--bench` JSON or `--workload` TOML.")

    if manifest is not None:
        manifest_ops = set(manifest.get("ops", {}).keys())
        missing = sorted(manifest_ops - set(ops.keys()))
        if missing:
            raise SystemExit(f"NEEDS-SPEC: manifest op(s) missing from op_specs.json: {', '.join(missing)}")

    scenarios_summary: dict[str, dict[str, Any]] = {}
    for sc_name, sc_ops in by_scenario.items():
        gpu_launches = sum(
            int(v.get("launches_per_call", v["calls"]))
            for v in sc_ops.values()
            if v.get("engine") in ("gpu", "pcie", "dma")
        )
        rows, seqs, context, chunks = scenario_dims[sc_name]
        entry: dict[str, Any] = {
            "dtype": "fp32",
            "op_class": "elementwise_rw",
            "launches": gpu_launches,
            "chunks": chunks,
            "vars": {
                "rows": rows,
                "seqs": seqs,
                "tokens": rows * seqs,
                "context": context,
            },
            "ops": [{"op": op_name, "calls": int(op_val["calls"])} for op_name, op_val in sc_ops.items()],
        }
        if sc_name in scenario_vmm:
            entry.update(scenario_vmm[sc_name])
        scenarios_summary[sc_name] = entry

    doc = {
        "schema_version": 1,
        "model": model_name,
        "profile": args.profile,
        "engines": ["gpu", "pcie", "cpu", "nvme"],
        "constants": {
            "DIM": dim,
            "NUM_LAYERS": num_layers,
        },
        "scenarios": scenarios_summary,
        "ops": ops,
        "patterns": {},
        "by_scenario": by_scenario,
    }
    atomic_write_text(args.out, json.dumps(doc, indent=2) + "\n")
    print(f"Wrote {args.out} ({len(ops)} ops, {len(by_scenario)} scenarios, 0 NEEDS-SPEC)")


if __name__ == "__main__":
    main()
