#!/usr/bin/env python3
"""Pure-CPU static integrity and lint gate for kern-edge model packages.

Checks:
  1. Valid TOML syntax and schema in model.toml, precision.toml,
     kernels.toml, and kern-edge.toml.example.
  2. Workload TOML schema (`[[scenarios]]` matching `kern-edge bench`), unique names,
     closed key set, strict monotonic non-decreasing `context * seqs`, `decode` per-seq
     `rows == 1`, dual-mode `spec_decode` validation, and starter-shape drift detection.
  3. `clang-format --dry-run --Werror` on `kernels/cpu/` and `kernels/cuda/`.
  4. `clang-tidy` (C11/C++17) on `kernels/cpu/` against `kern_edge_cpu_abi.h`.
  5. Read-only Python syntax check (`ast.parse`, zero `__pycache__`) across `scripts/` and `tests/`.
  6. Compiled artifact SHA-256 verification against non-empty `kernels.toml` pins
     (default enabled; bypass during active kernel iteration via `--skip-artifact-pins`).
  7. `kern-edge verify --json` on any generated manifests under `artifacts/manifests/`.
"""

from __future__ import annotations

import argparse
import ast
import math
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

sys.dont_write_bytecode = True
_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _common import (  # noqa: E402
    ROOT,
    SUPPORTED_CPU_ISAS,
    find_include_dir,
    find_kern_edge_bin,
    is_host_compatible_isa,
    resolve_profile_config,
    resolve_targets,
    sha256_file,
    tomllib,
)

ALLOWED_CONFIG_TOP_KEYS = {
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
    "defaults",
    "targets",
}

ALLOWED_TARGET_KEYS = {
    "gpu",
    "manifest",
    "reference",
    "kernels",
    "kernels_dir",
    "weights",
    "weights_dir",
    "draft_weights",
    "kew_cache",
    "kew_cache_dir",
    "tokenizer",
    "tokenizer_dir",
    "machine",
    "workload",
    "nvme_dir",
    "ram_budget",
    "preserve_expert_cache",
}

VALID_PHASES = frozenset({"prefill", "decode", "spec_decode"})

ALLOWED_SCENARIO_KEYS = frozenset(
    {
        "name",
        "phase",
        "rows",
        "tokens",
        "seqs",
        "context",
        "weight",
        "warmup",
        "iters",
        "prompt",
        "synthetic_verify",
    }
)

# Exact 15 `edge-1` `DType` spellings (`kern-edge-manifest/src/types.rs`).
EDGE1_DTYPES = frozenset(
    {
        "bf16",
        "f16",
        "f32",
        "fp8e4m3",
        "fp8e5m2",
        "fp8e8m0",
        "fp4e2m1",
        "i4",
        "u4",
        "i8",
        "u8",
        "i32",
        "u32",
        "i64",
        "u64",
    }
)

# Documented composite storage / quantization schemes accepted in `precision.toml`.
VALID_QUANT_SCHEMES = frozenset(
    {
        "none",
        "q8_0",
        "q8_0_b128",
        "q4_0",
        "q4_k",
        "k8v4",
        "nvfp4",
        "nvfp4_block16",
        "mxfp4",
        "int4_group",
        "int8_group",
        "fp8_blockwise",
        "fp8_per_tensor",
        "fp8_per_channel",
        "int8_per_channel",
        "int8_per_tensor",
    }
)

VALID_STORAGE_TOKENS = EDGE1_DTYPES | VALID_QUANT_SCHEMES
VALID_LAYOUTS = frozenset({"row_major", "column_major", "gpu_native_single_copy"})

FORBIDDEN_DTYPE_TYPOS = frozenset({"fp8_e4m3", "fp8_e5m2", "fp8_e8m0", "fp4_e2m1"})
SM_ARCH_RE = re.compile(r"^sm_\d+a?$")


def _is_pos_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 1


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _effective_serve_max_context(model_cfg: dict[str, Any] | None) -> int:
    if not isinstance(model_cfg, dict):
        return 0
    best = 0
    geom = model_cfg.get("geometry")
    if isinstance(geom, dict):
        for key in ("serve_max_context", "max_context"):
            val = geom.get(key)
            if _is_pos_int(val):
                best = max(best, int(val))
    profiles = model_cfg.get("profiles")
    if isinstance(profiles, dict):
        for pname in profiles:
            if pname == "block0":
                continue
            try:
                pcfg = resolve_profile_config(model_cfg, pname)
            except SystemExit:
                continue
            val = pcfg.get("serve_max_context", pcfg.get("max_context"))
            if _is_pos_int(val):
                best = max(best, int(val))
    return best


def validate_model_config(mcfg: dict[str, Any], errors: list[str]) -> None:
    if not isinstance(mcfg, dict):
        errors.append("model.toml must parse to a table")
        return

    targets = mcfg.get("targets")
    if isinstance(targets, dict):
        def_gpu = str(targets.get("default_gpu_arch", "")).strip()
        if def_gpu and not SM_ARCH_RE.match(def_gpu):
            errors.append(f"model.toml [targets].default_gpu_arch `{def_gpu}` must match `sm_<digits>[a]`")
        def_cpu = str(targets.get("default_cpu_isa", "")).strip()
        if def_cpu and def_cpu not in SUPPORTED_CPU_ISAS:
            errors.append(
                f"model.toml [targets].default_cpu_isa `{def_cpu}` unsupported "
                f"(expected one of {sorted(SUPPORTED_CPU_ISAS)})"
            )
        arches = targets.get("supported_gpu_arches", [])
        if not isinstance(arches, list) or not arches:
            errors.append("model.toml [targets].supported_gpu_arches must be a non-empty list")
        else:
            for a in arches:
                if not isinstance(a, str) or not SM_ARCH_RE.match(a):
                    errors.append(f"model.toml [targets].supported_gpu_arches has invalid SM arch `{a}`")
        isas = targets.get("supported_cpu_isas", [])
        if not isinstance(isas, list) or not isas:
            errors.append("model.toml [targets].supported_cpu_isas must be a non-empty list")
        else:
            for isa in isas:
                if not isinstance(isa, str) or isa not in SUPPORTED_CPU_ISAS:
                    errors.append(f"model.toml [targets].supported_cpu_isas has invalid CPU ISA `{isa}`")
    else:
        errors.append("model.toml missing `[targets]` table")

    geom = mcfg.get("geometry")
    if geom is not None:
        if not isinstance(geom, dict):
            errors.append("model.toml `[geometry]` must be a table")
        else:
            for req_int in ("num_layers", "dim", "max_tokens", "max_seqs"):
                if req_int in geom and not _is_pos_int(geom[req_int]):
                    errors.append(f"model.toml [geometry].{req_int} must be a positive integer")
            if "spec_tokens" in geom and not _is_nonneg_int(geom["spec_tokens"]):
                errors.append("model.toml [geometry].spec_tokens must be a non-negative integer")
            native_ctx = geom.get("native_max_context")
            serve_ctx = geom.get("serve_max_context")
            if native_ctx is not None and not _is_pos_int(native_ctx):
                errors.append("model.toml [geometry].native_max_context must be a positive integer")
            if serve_ctx is not None and not _is_pos_int(serve_ctx):
                errors.append("model.toml [geometry].serve_max_context must be a positive integer")
            if _is_pos_int(native_ctx) and _is_pos_int(serve_ctx) and int(serve_ctx) > int(native_ctx):
                errors.append(
                    f"model.toml [geometry].serve_max_context ({serve_ctx}) > native_max_context ({native_ctx})"
                )

    profiles = mcfg.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        errors.append("model.toml missing non-empty `[profiles]` table")
        return

    for pname in sorted(profiles):
        try:
            pcfg = resolve_profile_config(mcfg, pname)
        except SystemExit as exc:
            errors.append(str(exc))
            continue
        for k in ("num_layers", "dim", "max_tokens", "max_seqs", "serve_max_context", "native_max_context"):
            if not _is_pos_int(pcfg.get(k)):
                errors.append(f"model.toml [profiles.{pname}]: `{k}` must resolve to a positive integer")
        if _is_pos_int(pcfg.get("max_tokens")) and _is_pos_int(pcfg.get("max_seqs")):
            if int(pcfg["max_tokens"]) < int(pcfg["max_seqs"]):
                errors.append(
                    f"model.toml [profiles.{pname}]: max_tokens ({pcfg['max_tokens']}) < max_seqs ({pcfg['max_seqs']})"
                )
        if _is_pos_int(pcfg.get("serve_max_context")) and _is_pos_int(pcfg.get("native_max_context")):
            if int(pcfg["serve_max_context"]) > int(pcfg["native_max_context"]):
                errors.append(
                    f"model.toml [profiles.{pname}]: serve_max_context ({pcfg['serve_max_context']}) "
                    f"> native_max_context ({pcfg['native_max_context']})"
                )
        if "spec_tokens" in pcfg and not _is_nonneg_int(pcfg["spec_tokens"]):
            errors.append(f"model.toml [profiles.{pname}]: `spec_tokens` must be a non-negative integer")


def validate_precision(pcfg: dict[str, Any], errors: list[str]) -> None:
    if not isinstance(pcfg, dict):
        errors.append("precision.toml must parse to a table")
        return

    # 1. Globally reject legacy underscore `edge-1` dtype typos everywhere in precision.toml.
    def _scan_typos(obj: Any, path: str) -> None:
        if isinstance(obj, str):
            low = obj.strip().lower()
            if low in FORBIDDEN_DTYPE_TYPOS:
                fixed = low.replace("_", "")
                errors.append(
                    f"precision.toml `{path}` uses non-edge-1 dtype spelling `{obj}` (use `{fixed}`)"
                )
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                _scan_typos(item, f"{path}[{i}]")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _scan_typos(v, f"{path}.{k}" if path else str(k))

    _scan_typos(pcfg, "")

    for req_sec in ("weights", "quantization", "activations", "kv_cache", "compute"):
        if not isinstance(pcfg.get(req_sec), dict):
            errors.append(f"precision.toml missing required `[{req_sec}]` table")

    weights = pcfg.get("weights")
    if isinstance(weights, dict):
        for key, val in weights.items():
            if key == "exclude_prefixes":
                if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                    errors.append("precision.toml [weights].exclude_prefixes must be a list of strings")
            elif isinstance(val, str):
                if val.strip() not in VALID_STORAGE_TOKENS:
                    errors.append(
                        f"precision.toml [weights].{key} has invalid dtype/scheme `{val}` "
                        f"(expected edge-1 DType or validated storage scheme)"
                    )
            else:
                errors.append(f"precision.toml [weights].{key} must be a string")

    derived = pcfg.get("derived_weights")
    if derived is not None:
        if not isinstance(derived, dict):
            errors.append("precision.toml `[derived_weights]` must be a table")
        else:
            for key in ("target_dense", "draft"):
                if key in derived:
                    v = derived[key]
                    if not isinstance(v, str) or v.strip() not in VALID_STORAGE_TOKENS:
                        errors.append(f"precision.toml [derived_weights].{key} has invalid dtype/scheme `{v}`")
            for key in ("target_dense_scale_dtype", "draft_scale_dtype"):
                if key in derived:
                    v = derived[key]
                    if not isinstance(v, str) or v.strip() not in (EDGE1_DTYPES | {"none"}):
                        errors.append(f"precision.toml [derived_weights].{key} has invalid edge-1 DType `{v}`")
            if "target_dense_block_size" in derived and not _is_pos_int(derived["target_dense_block_size"]):
                errors.append("precision.toml [derived_weights].target_dense_block_size must be a positive integer")
            for list_key in ("target_dense_groups", "override_flags"):
                if list_key in derived:
                    lv = derived[list_key]
                    if not isinstance(lv, list) or not all(isinstance(x, str) for x in lv):
                        errors.append(f"precision.toml [derived_weights].{list_key} must be a list of strings")

    quant = pcfg.get("quantization")
    if isinstance(quant, dict):
        scheme = quant.get("scheme")
        if not isinstance(scheme, str) or scheme.strip() not in VALID_QUANT_SCHEMES:
            errors.append(f"precision.toml [quantization].scheme has invalid value `{scheme}`")
        for key in ("weight_dtype", "scale_dtype", "global_scale_dtype"):
            if key in quant:
                v = quant[key]
                if not isinstance(v, str) or v.strip() not in (EDGE1_DTYPES | {"none"}):
                    errors.append(f"precision.toml [quantization].{key} has invalid edge-1 DType `{v}`")
        if "layout" in quant:
            lay = quant["layout"]
            if not isinstance(lay, str) or lay.strip() not in VALID_LAYOUTS:
                errors.append(
                    f"precision.toml [quantization].layout `{lay}` must be one of {sorted(VALID_LAYOUTS)}"
                )
        if "block_size" in quant:
            bs = quant["block_size"]
            valid_bs = _is_pos_int(bs) or (
                isinstance(bs, list) and 1 <= len(bs) <= 2 and all(_is_pos_int(x) for x in bs)
            )
            if not valid_bs:
                errors.append("precision.toml [quantization].block_size must be a positive int or [r, c] int pair")

    activations = pcfg.get("activations")
    if isinstance(activations, dict):
        for key, val in activations.items():
            if not isinstance(val, str) or val.strip() not in EDGE1_DTYPES:
                errors.append(f"precision.toml [activations].{key} has invalid edge-1 DType `{val}`")

    kv = pcfg.get("kv_cache")
    if isinstance(kv, dict):
        storage = kv.get("storage")
        if not isinstance(storage, str) or storage.strip() not in VALID_STORAGE_TOKENS:
            errors.append(f"precision.toml [kv_cache].storage has invalid dtype/scheme `{storage}`")
        for key in ("k_dtype", "v_dtype", "scale_dtype"):
            if key in kv:
                v = kv[key]
                if not isinstance(v, str) or v.strip() not in (EDGE1_DTYPES | {"none"}):
                    errors.append(f"precision.toml [kv_cache].{key} has invalid edge-1 DType `{v}`")
        for key in ("block_size", "page_tokens"):
            if key in kv and not _is_pos_int(kv[key]):
                errors.append(f"precision.toml [kv_cache].{key} must be a positive integer")
        if "opt_in_storage" in kv:
            opt = kv["opt_in_storage"]
            if not isinstance(opt, list) or not all(
                isinstance(x, str) and x.strip() in VALID_STORAGE_TOKENS for x in opt
            ):
                errors.append("precision.toml [kv_cache].opt_in_storage must list valid edge-1 dtypes/schemes")

    for aux_sec in ("aux_cache", "indexer_cache"):
        aux = pcfg.get(aux_sec)
        if aux is not None:
            if not isinstance(aux, dict):
                errors.append(f"precision.toml `[{aux_sec}]` must be a table")
            else:
                if "storage" in aux:
                    st = aux["storage"]
                    if not isinstance(st, str) or st.strip() not in VALID_STORAGE_TOKENS:
                        errors.append(f"precision.toml [{aux_sec}].storage has invalid dtype/scheme `{st}`")
                if "scale_dtype" in aux:
                    sd = aux["scale_dtype"]
                    if not isinstance(sd, str) or sd.strip() not in (EDGE1_DTYPES | {"none"}):
                        errors.append(f"precision.toml [{aux_sec}].scale_dtype has invalid edge-1 DType `{sd}`")
                for key in ("block_size", "page_tokens"):
                    if key in aux and not _is_pos_int(aux[key]):
                        errors.append(f"precision.toml [{aux_sec}].{key} must be a positive integer")
                if "opt_in_storage" in aux:
                    opt = aux["opt_in_storage"]
                    if not isinstance(opt, list) or not all(
                        isinstance(x, str) and x.strip() in VALID_STORAGE_TOKENS for x in opt
                    ):
                        errors.append(
                            f"precision.toml [{aux_sec}].opt_in_storage must list valid edge-1 dtypes/schemes"
                        )

    rec_state = pcfg.get("recurrent_state")
    if rec_state is not None:
        if not isinstance(rec_state, dict):
            errors.append("precision.toml `[recurrent_state]` must be a table")
        else:
            for key, val in rec_state.items():
                if not isinstance(val, str) or val.strip() not in (EDGE1_DTYPES | {"none"}):
                    errors.append(f"precision.toml [recurrent_state].{key} has invalid edge-1 DType `{val}`")

    compute = pcfg.get("compute")
    if isinstance(compute, dict):
        for key, val in compute.items():
            if not isinstance(val, str) or val.strip() not in EDGE1_DTYPES:
                errors.append(f"precision.toml [compute].{key} has invalid edge-1 DType `{val}`")


def validate_workload_doc(
    doc: dict[str, Any],
    rel: str | Path,
    errors: list[str],
    *,
    serve_max_context: int = 0,
    allow_synthetic_spec: bool = False,
) -> None:
    scenarios = doc.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        errors.append(f"{rel}: missing non-empty `[[scenarios]]` array")
        return

    seen_names: set[str] = set()
    prev_total_kv = -1
    prev_name = ""
    max_sc_ctx = 0

    for idx, sc in enumerate(scenarios):
        if not isinstance(sc, dict):
            errors.append(f"{rel}: scenario #{idx} must be a table")
            continue

        unknown_keys = sorted(set(sc.keys()) - ALLOWED_SCENARIO_KEYS)
        if unknown_keys:
            errors.append(f"{rel}: scenario #{idx} has unknown key(s): {unknown_keys}")

        name = sc.get("name")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"{rel}: scenario #{idx} missing non-empty `name`")
            name_label = f"#{idx}"
        else:
            name_label = name.strip()
            if name_label in seen_names:
                errors.append(f"{rel}: duplicate scenario name `{name_label}`")
            seen_names.add(name_label)

        phase = sc.get("phase")
        if phase not in VALID_PHASES:
            errors.append(
                f"{rel}: scenario #{idx} (`{name_label}`) has invalid phase `{phase}` "
                f"(expected one of {sorted(VALID_PHASES)})"
            )

        has_rows = "rows" in sc
        has_tokens = "tokens" in sc
        raw_rows = sc.get("rows")
        raw_tokens = sc.get("tokens")
        raw_prompt = sc.get("prompt")
        raw_synth = sc.get("synthetic_verify")

        if has_rows and not _is_pos_int(raw_rows):
            errors.append(f"{rel}: scenario #{idx} (`{name_label}`) `rows` must be a positive integer")

        tokens_is_int = _is_pos_int(raw_tokens)
        tokens_is_list = (
            isinstance(raw_tokens, list)
            and len(raw_tokens) > 0
            and all(isinstance(t, int) and not isinstance(t, bool) for t in raw_tokens)
        )
        if has_tokens and not (tokens_is_int or tokens_is_list):
            errors.append(
                f"{rel}: scenario #{idx} (`{name_label}`) `tokens` must be a positive integer "
                "or a non-empty list of integer token IDs"
            )

        has_valid_prompt = isinstance(raw_prompt, str) and bool(raw_prompt.strip())
        if "prompt" in sc and not has_valid_prompt:
            errors.append(f"{rel}: scenario #{idx} (`{name_label}`) `prompt` must be a non-empty string")

        if "synthetic_verify" in sc and not isinstance(raw_synth, bool):
            errors.append(f"{rel}: scenario #{idx} (`{name_label}`) `synthetic_verify` must be a boolean")

        eff_rows = raw_rows if _is_pos_int(raw_rows) else (raw_tokens if tokens_is_int else None)

        if phase in {"prefill", "decode"}:
            if eff_rows is None:
                errors.append(
                    f"{rel}: scenario #{idx} (`{name_label}`) must define positive integer `rows` or integer `tokens`"
                )
            elif phase == "decode" and int(eff_rows) > 1:
                errors.append(
                    f"{rel}: scenario #{idx} (`{name_label}`) has `phase = \"decode\"` with `rows = {eff_rows} > 1` "
                    "(`rows` is per-sequence; use `rows = 1, seqs = B` for batched decode)"
                )
        elif phase == "spec_decode":
            if eff_rows is None and not (tokens_is_list or has_valid_prompt):
                errors.append(
                    f"{rel}: scenario #{idx} (`{name_label}`) `spec_decode` must define `rows`, `prompt`, or `tokens = [...]`"
                )
            has_real_input = has_valid_prompt or tokens_is_list
            if not has_real_input and raw_synth is not True and not allow_synthetic_spec:
                errors.append(
                    f"{rel}: scenario #{idx} (`{name_label}`) has `phase = \"spec_decode\"` without `prompt`/`tokens = [...]` "
                    "or `synthetic_verify = true` (`kern-edge bench` fails closed without real prompt inputs or `--synthetic-verify`)"
                )

        seqs = sc.get("seqs")
        context = sc.get("context")
        for field in ("seqs", "context"):
            val = sc.get(field)
            if not _is_pos_int(val):
                errors.append(f"{rel}: scenario #{idx} (`{name_label}`) must define positive integer `{field}`")

        if _is_pos_int(seqs) and _is_pos_int(context):
            total_kv = int(context) * int(seqs)
            max_sc_ctx = max(max_sc_ctx, int(context))
            if total_kv < prev_total_kv:
                errors.append(
                    f"{rel}: non-monotonic total KV (`context * seqs`) at scenario `{name_label}` "
                    f"({context} * {seqs} = {total_kv} < previous `{prev_name}` = {prev_total_kv}); "
                    "order scenarios by monotonically non-decreasing `context * seqs` for stable elastic VMM benching"
                )
            prev_total_kv = total_kv
            prev_name = name_label

        weight = sc.get("weight")
        if (
            not isinstance(weight, (int, float))
            or isinstance(weight, bool)
            or not math.isfinite(weight)
            or weight <= 0
        ):
            errors.append(f"{rel}: scenario #{idx} (`{name_label}`) must define positive finite numeric `weight`")

        for opt_field, min_val in (("warmup", 0), ("iters", 1)):
            if opt_field in sc and (
                not isinstance(sc[opt_field], int)
                or isinstance(sc[opt_field], bool)
                or sc[opt_field] < min_val
            ):
                errors.append(
                    f"{rel}: scenario #{idx} (`{name_label}`) `{opt_field}` must be integer >= {min_val}"
                )

    rel_name = Path(rel).name
    if serve_max_context >= 16384 and rel_name in {"serve.toml", "serve_spec.toml", "guard.toml"}:
        if max_sc_ctx > 0 and max_sc_ctx <= 8192:
            errors.append(
                f"{rel}: starter-shape drift detected (max scenario context={max_sc_ctx} while "
                f"model.toml serve_max_context={serve_max_context}); regenerate with `python3 scripts/gen.py --write-workloads`"
            )


def validate_workloads(
    errors: list[str],
    model_cfg: dict[str, Any] | None = None,
    *,
    allow_synthetic_spec: bool = False,
    root: Path | None = None,
) -> None:
    base = root if root is not None else ROOT
    wdir = base / "workloads"
    if not wdir.is_dir():
        errors.append("missing workloads/ directory")
        return
    toml_files = sorted(wdir.glob("*.toml"))
    if not toml_files:
        errors.append("no workload *.toml files found under workloads/")
        return

    serve_max_ctx = _effective_serve_max_context(model_cfg)
    for wf in toml_files:
        rel = wf.relative_to(base)
        try:
            doc = tomllib.loads(wf.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"invalid TOML in {rel}: {exc}")
            continue
        validate_workload_doc(
            doc,
            rel,
            errors,
            serve_max_context=serve_max_ctx,
            allow_synthetic_spec=allow_synthetic_spec,
        )


def validate_example_config(errors: list[str], *, root: Path | None = None) -> None:
    base = root if root is not None else ROOT
    p = base / "kern-edge.toml.example"
    if not p.is_file():
        errors.append("missing kern-edge.toml.example")
        return
    try:
        doc = tomllib.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"invalid TOML in kern-edge.toml.example: {exc}")
        return
    unknown_top = set(doc.keys()) - ALLOWED_CONFIG_TOP_KEYS
    if unknown_top:
        errors.append(f"kern-edge.toml.example has unknown top-level key(s): {sorted(unknown_top)}")
    if "preserve_expert_cache" in doc and not isinstance(doc["preserve_expert_cache"], bool):
        errors.append("kern-edge.toml.example `preserve_expert_cache` must be a boolean")
    defaults = doc.get("defaults")
    if isinstance(defaults, dict):
        unknown_def = set(defaults.keys()) - ALLOWED_TARGET_KEYS
        if unknown_def:
            errors.append(f"kern-edge.toml.example [defaults] has unknown key(s): {sorted(unknown_def)}")
        if "preserve_expert_cache" in defaults and not isinstance(defaults["preserve_expert_cache"], bool):
            errors.append("kern-edge.toml.example [defaults].preserve_expert_cache must be a boolean")
    targets = doc.get("targets", {})
    if isinstance(targets, dict):
        for tname, tcfg in targets.items():
            if not isinstance(tcfg, dict):
                errors.append(f"kern-edge.toml.example [targets.{tname}] must be a table")
                continue
            unknown_t = set(tcfg.keys()) - ALLOWED_TARGET_KEYS
            if unknown_t:
                errors.append(f"kern-edge.toml.example [targets.{tname}] has unknown key(s): {sorted(unknown_t)}")
            if "preserve_expert_cache" in tcfg and not isinstance(tcfg["preserve_expert_cache"], bool):
                errors.append(f"kern-edge.toml.example [targets.{tname}].preserve_expert_cache must be a boolean")


def _expected_pin(spec: dict[str, Any], key: str) -> str:
    raw = spec.get("sha256")
    if isinstance(raw, dict):
        return str(raw.get(key, "")).strip()
    return str(raw or "").strip()


def validate_compiled_artifact_pins(
    kcfg: dict[str, Any],
    errors: list[str],
    *,
    root: Path | None = None,
) -> None:
    base = root if root is not None else ROOT
    kroot = base / "artifacts" / "kernels"
    if not kroot.is_dir():
        return
    for triple_dir in sorted(p for p in kroot.iterdir() if p.is_dir() and "-" in p.name):
        gpu_arch, cpu_isa = triple_dir.name.split("-", 1)
        for mod_name, spec in kcfg.get("cuda_kernels", {}).items():
            want = _expected_pin(spec, gpu_arch)
            art = triple_dir / f"{mod_name}.cubin"
            if want and art.is_file():
                actual = sha256_file(art)
                if actual != want:
                    errors.append(
                        f"compiled CUDA artifact {art.relative_to(base)} SHA-256 mismatch: "
                        f"expected {want}, got {actual}"
                    )
        for mod_name, spec in kcfg.get("cpu_kernels", {}).items():
            want = _expected_pin(spec, cpu_isa)
            art = triple_dir / f"{mod_name}.so"
            if want and art.is_file():
                actual = sha256_file(art)
                if actual != want:
                    errors.append(
                        f"compiled CPU artifact {art.relative_to(base)} SHA-256 mismatch: "
                        f"expected {want}, got {actual}"
                    )


def _filter_clang_tidy_flags(extra_flags: list[Any]) -> list[str]:
    out: list[str] = []
    tokens = [str(fl) for fl in extra_flags]
    i = 0
    while i < len(tokens):
        fl = tokens[i]
        if fl in ("-L", "-l", "-Xlinker"):
            i += 2
            continue
        if fl == "-shared" or fl.startswith(("-Wl,", "-l", "-L", "-Xlinker=")):
            i += 1
            continue
        out.append(fl)
        i += 1
    return out


def run_clang_checks(
    errors: list[str],
    strict_lint: bool,
    include_dir: Path | None,
    kcfg: dict[str, Any],
    cpu_isa: str,
    *,
    root: Path | None = None,
) -> None:
    base = root if root is not None else ROOT
    cpu_dir = base / "kernels" / "cpu"
    cpu_sources = (
        sorted(
            {
                p
                for pat in ("*.c", "*.cc", "*.cpp", "*.cxx", "*.h", "*.hpp", "*.hh", "*.hxx")
                for p in cpu_dir.rglob(pat)
                if p.is_file()
            }
        )
        if cpu_dir.is_dir()
        else []
    )
    cuda_dir = base / "kernels" / "cuda"
    cuda_sources = (
        sorted(
            {
                p
                for pat in ("*.cu", "*.cuh")
                for p in cuda_dir.rglob(pat)
                if p.is_file()
            }
        )
        if cuda_dir.is_dir()
        else []
    )

    fmt_targets = cpu_sources + cuda_sources
    clang_format = shutil.which("clang-format")
    if fmt_targets:
        if clang_format:
            try:
                proc = subprocess.run(
                    [clang_format, "--dry-run", "--Werror", *[str(p) for p in fmt_targets]],
                    cwd=base,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=120.0,
                )
            except subprocess.TimeoutExpired:
                errors.append("clang-format timed out after 120s")
            else:
                if proc.returncode != 0:
                    errors.append(f"clang-format failed:\n{proc.stderr.strip()}")
        elif strict_lint:
            errors.append("`clang-format` not found on PATH (--strict-lint)")

    raw_isa_flags = [str(f) for f in kcfg.get("cpu_flags", {}).get("isa", {}).get(cpu_isa, [])]
    if raw_isa_flags and not is_host_compatible_isa(cpu_isa):
        print(
            f"WARNING: skipping cross-arch ISA flags for `{cpu_isa}` on host `{platform.machine()}` during clang-tidy",
            file=sys.stderr,
        )
        isa_flags: list[str] = []
    else:
        isa_flags = raw_isa_flags

    # Build per-spec tidy tasks so multiple [cpu_kernels.*] sharing one source with
    # different defines/flags are all checked, plus any undeclared CPU translation units.
    tidy_tasks: list[tuple[str, Path, dict[str, Any]]] = []
    declared_resolved: set[Path] = set()
    for mod_name, spec in kcfg.get("cpu_kernels", {}).items():
        rel_src = spec.get("source")
        if not rel_src:
            continue
        src = base / str(rel_src)
        if src.is_file() and src.suffix.lower() in {".c", ".cc", ".cpp", ".cxx"}:
            declared_resolved.add(src.resolve())
            tidy_tasks.append((mod_name, src, spec))

    for src in cpu_sources:
        if src.suffix.lower() in {".c", ".cc", ".cpp", ".cxx"} and src.resolve() not in declared_resolved:
            tidy_tasks.append((str(src.relative_to(base)), src, {}))

    clang_tidy = shutil.which("clang-tidy")
    if tidy_tasks:
        if clang_tidy and include_dir is not None:
            for label, src, spec in tidy_tasks:
                is_cpp = src.suffix.lower() in {".cpp", ".cc", ".cxx"}
                std_flag = "-std=c++17" if is_cpp else "-std=c11"
                compile_flags: list[str] = [std_flag, *isa_flags]
                compile_flags.extend(_filter_clang_tidy_flags(spec.get("extra_flags", [])))
                for define in spec.get("defines", []):
                    compile_flags.append(f"-D{define}")
                compile_flags.append(f"-I{include_dir}")
                for inc in spec.get("includes", []):
                    compile_flags.append(f"-I{inc}")
                try:
                    proc = subprocess.run(
                        [clang_tidy, str(src), "--", *compile_flags],
                        cwd=base,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=180.0,
                    )
                except subprocess.TimeoutExpired:
                    errors.append(f"clang-tidy timed out on `{label}` ({src.relative_to(base)})")
                    continue
                if proc.returncode != 0:
                    errors.append(
                        f"clang-tidy failed on `{label}` ({src.relative_to(base)}):\n"
                        f"{proc.stdout.strip()}\n{proc.stderr.strip()}"
                    )
        elif strict_lint:
            if not clang_tidy:
                errors.append("`clang-tidy` not found on PATH (--strict-lint)")
            if include_dir is None:
                errors.append("`kern_edge_cpu_abi.h` not found for clang-tidy (--strict-lint)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Pure-CPU static checks for kern-edge model repo.")
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Target model repository root to validate (defaults to this script's repository root)",
    )
    ap.add_argument("--strict-lint", action="store_true", help="Fail if clang-format/clang-tidy tools are missing")
    ap.add_argument(
        "--skip-artifact-pins",
        action="store_true",
        help="Skip comparing staged binaries in artifacts/kernels/ against kernels.toml SHA-256 pins",
    )
    ap.add_argument(
        "--allow-synthetic-spec",
        action="store_true",
        help="Allow `spec_decode` workload scenarios without `prompt`/`tokens` or `synthetic_verify = true`",
    )
    ap.add_argument("--include-dir", default="", help="Directory containing kern_edge_cpu_abi.h")
    ap.add_argument("--kern-edge-bin", default="", help="Optional path to `kern-edge` binary")
    ap.add_argument("--machine", type=Path, default=None, help="Optional machine.toml passed to kern-edge verify")
    ap.add_argument("--cpu-isa", default="", help="Optional host CPU ISA tier for clang-tidy flags")
    args = ap.parse_args(argv)

    root = args.repo_root.resolve() if args.repo_root is not None else ROOT
    if not root.is_dir():
        raise SystemExit(f"`--repo-root` directory not found: {args.repo_root}")

    errors: list[str] = []

    parsed_toml: dict[str, dict[str, Any]] = {}
    for rel in ("model.toml", "precision.toml", "kernels.toml"):
        p = root / rel
        if not p.is_file():
            errors.append(f"missing required config: {rel}")
            continue
        try:
            parsed_toml[rel] = tomllib.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"invalid TOML in {rel}: {exc}")

    if "model.toml" in parsed_toml:
        validate_model_config(parsed_toml["model.toml"], errors)
    if "precision.toml" in parsed_toml:
        validate_precision(parsed_toml["precision.toml"], errors)

    # Validate kernel source files declared in kernels.toml
    kcfg = parsed_toml.get("kernels.toml", {})
    for section in ("cuda_kernels", "cpu_kernels"):
        for mod_name, spec in kcfg.get(section, {}).items():
            src = spec.get("source")
            if not src or not (root / src).is_file():
                errors.append(f"kernels.toml [{section}.{mod_name}]: missing source file `{src}`")

    if not args.skip_artifact_pins:
        validate_compiled_artifact_pins(kcfg, errors, root=root)
    validate_workloads(
        errors,
        model_cfg=parsed_toml.get("model.toml"),
        allow_synthetic_spec=args.allow_synthetic_spec,
        root=root,
    )
    validate_example_config(errors, root=root)

    try:
        _, cpu_isa = resolve_targets(
            machine_path=args.machine,
            cpu_isa_arg=args.cpu_isa,
            model_cfg=parsed_toml.get("model.toml", {}),
            need_gpu=False,
            root=root,
        )
    except SystemExit as exc:
        errors.append(str(exc))
        cpu_isa = "scalar"

    try:
        include_dir = find_include_dir(args.include_dir, root=root)
    except SystemExit as exc:
        errors.append(str(exc))
        include_dir = None
    if args.include_dir and include_dir is None:
        errors.append(f"explicit `--include-dir` does not contain `kern_edge_cpu_abi.h`: {args.include_dir}")
    run_clang_checks(errors, args.strict_lint, include_dir, kcfg, cpu_isa, root=root)

    # Read-only Python syntax check across scripts/ and tests/ (creates zero __pycache__)
    for sub in ("scripts", "tests"):
        target_dir = root / sub
        if target_dir.is_dir():
            for py_file in sorted(target_dir.rglob("*.py")):
                if "__pycache__" in py_file.parts:
                    continue
                try:
                    ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                except SyntaxError as exc:
                    errors.append(f"python syntax error in {py_file.relative_to(root)}: {exc}")

    # Verify any generated manifests under artifacts/manifests/ (isolated from CWD kern-edge.toml)
    manifests_dir = root / "artifacts" / "manifests"
    if manifests_dir.is_dir():
        manifests = sorted(manifests_dir.rglob("*.json"))
        if manifests:
            try:
                kern_edge = find_kern_edge_bin(args.kern_edge_bin, root=root)
            except SystemExit as exc:
                errors.append(str(exc))
                kern_edge = None
            if kern_edge is None:
                if not args.kern_edge_bin:
                    errors.append(
                        "generated manifests exist under artifacts/manifests/ but `kern-edge` binary was not found"
                    )
            else:
                eff_machine: Path | None = None
                if args.machine is not None:
                    if args.machine.is_file():
                        eff_machine = args.machine.resolve()
                elif (root / "machine.toml").is_file():
                    eff_machine = (root / "machine.toml").resolve()

                with tempfile.TemporaryDirectory(prefix="kern-edge-verify-") as tmpdir:
                    for mf in manifests:
                        triple_dir = mf.parent.name
                        kdir = root / "artifacts" / "kernels" / triple_dir
                        cmd = [str(kern_edge), "verify", str(mf.resolve()), "--json"]
                        if kdir.is_dir():
                            cmd.extend(["--kernels", str(kdir.resolve())])
                        if eff_machine is not None:
                            cmd.extend(["--machine", str(eff_machine)])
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
                        except subprocess.TimeoutExpired:
                            errors.append(f"kern-edge verify timed out on {mf.relative_to(root)}")
                            continue
                        if proc.returncode != 0:
                            errors.append(
                                f"kern-edge verify failed on {mf.relative_to(root)}:\n"
                                f"{proc.stdout.strip()}\n{proc.stderr.strip()}"
                            )

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        raise SystemExit(1)

    print("check.py: OK")


if __name__ == "__main__":
    main()
