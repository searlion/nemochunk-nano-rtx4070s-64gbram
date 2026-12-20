#!/usr/bin/env python3
"""Incremental, reproducible dual-target AOT builder for kern-edge model packages.

Reads `kernels.toml` and builds:
  - CUDA `.cu` modules -> reproducible `.cubin` via two-stage PTX `.file`-prefix stripping,
    `cuobjdump -res-usage`, entry verification, and per-arch forbidden-SASS checks.
  - Host C/C++ `cpu_cabi` modules -> reproducible `.so` linked against `<kern_edge_cpu_abi.h>`,
    with `-ffile-prefix-map` / `-fdebug-prefix-map`, mandatory `nm -D` symbol checks
    (`kern_edge_cpu_abi_version` + declared entries), and per-ISA `objdump -d`
    instruction-column forbidden-ISA checks.

Outputs:
  - `build/<gpu_arch>-<cpu_isa>/build_index.json`
  - `artifacts/kernels/<gpu_arch>-<cpu_isa>/<module>.{cubin,so}`
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _common import (  # noqa: E402
    ROOT,
    atomic_copy_file,
    atomic_write_text,
    find_include_dir,
    is_host_compatible_isa,
    load_toml,
    resolve_targets,
    sha256_file,
    tomllib,
)

_OBJDUMP_INST_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\s+(?:(?:[0-9a-fA-F]{2}\s+)+|[0-9a-fA-F]{8}\s+)\s*(.+?)\s*$"
)
_ARCH_ACCEL_RE = re.compile(r"^(sm_\d+)a$")

_STAGE2_SINGLE_FLAGS = frozenset(
    {
        "-lineinfo",
        "-G",
        "--use_fast_math",
        "-use_fast_math",
        "--extra-device-vectorization",
        "-extra-device-vectorization",
    }
)
_STAGE2_PREFIX_FLAGS = (
    "-O",
    "-maxrregcount=",
    "--maxrregcount=",
    "-Xptxas=",
    "--ptxas-options=",
    "--fmad=",
    "-fmad=",
    "--ftz=",
    "-ftz=",
    "--prec-div=",
    "-prec-div=",
    "--prec-sqrt=",
    "-prec-sqrt=",
    "--dlcm=",
    "-dlcm=",
    "--dscm=",
    "-dscm=",
)
_STAGE2_PAIR_FLAGS = frozenset(
    {
        "-maxrregcount",
        "--maxrregcount",
        "-Xptxas",
        "--ptxas-options",
        "--fmad",
        "-fmad",
        "--ftz",
        "-ftz",
        "--prec-div",
        "-prec-div",
        "--prec-sqrt",
        "-prec-sqrt",
        "--dlcm",
        "-dlcm",
        "--dscm",
        "-dscm",
    }
)


def base_sm_arch(arch: str) -> str:
    """Map accelerated `*a` SM arch (e.g. `sm_90a`, `sm_121a`) to its base arch (`sm_90`, `sm_121`)."""
    m = _ARCH_ACCEL_RE.match(arch.strip())
    return m.group(1) if m else arch.strip()


def resolve_arch_overrides(arch_overrides: dict[str, Any], arch: str) -> list[str]:
    """Merge base SM arch overrides with exact `*a` arch overrides without duplicates."""
    base = base_sm_arch(arch)
    merged: list[str] = []
    if base != arch:
        merged.extend(str(f) for f in arch_overrides.get(base, []))
    for fl in arch_overrides.get(arch, []):
        s = str(fl)
        if s not in merged:
            merged.append(s)
    return merged


def resolve_forbidden_sass(forbidden_cfg: dict[str, Any], arch: str) -> list[str]:
    """Resolve forbidden SASS regexes for `arch`, falling back to base SM arch for `*a` targets."""
    if arch in forbidden_cfg:
        return [str(p) for p in forbidden_cfg[arch]]
    base = base_sm_arch(arch)
    if base != arch and base in forbidden_cfg:
        return [str(p) for p in forbidden_cfg[base]]
    return []


_PTX_FILE_RE = re.compile(r'^([ \t]*\.file[ \t]+\d+[ \t]+")([^"]*)(")', re.MULTILINE)


def virtualize_ptx_files(ptx_text: str, root_prefix: str) -> str:
    """Rewrite PTX `.file` paths to names that exist nowhere, so the `.cubin` is the same in every clone.

    `ptxas` writes each named file's path, modification time and size into the
    `-lineinfo` line table. A source in the repository becomes `<repo>/<relpath>`
    and a toolkit header `<cuda>/<path from targets/ or include/>`: the paths
    stay readable, and with nothing to stat the time and size fields are zero.
    """

    def fix(m: re.Match[str]) -> str:
        path = m.group(2)
        if path.startswith("<"):
            return m.group(0)
        if path.startswith(root_prefix):
            path = "<repo>/" + path[len(root_prefix) :]
        elif not path.startswith("/"):
            path = "<repo>/" + path
        else:
            for marker in ("/targets/", "/include/"):
                at = path.rfind(marker)
                if at >= 0:
                    path = "<cuda>" + path[at:]
                    break
            else:
                path = "<abs>/" + path.rsplit("/", 1)[-1]
        return m.group(1) + path + m.group(3)

    return _PTX_FILE_RE.sub(fix, ptx_text)


def extract_stage2_asm_flags(flags: list[str]) -> list[str]:
    """Propagate optimization, register, ptxas, math, and cache flags to stage-2 `nvcc -cubin`."""
    asm_flags: list[str] = []
    i = 0
    while i < len(flags):
        fl = str(flags[i])
        if fl in _STAGE2_SINGLE_FLAGS or fl.startswith(_STAGE2_PREFIX_FLAGS):
            asm_flags.append(fl)
        elif fl in _STAGE2_PAIR_FLAGS and i + 1 < len(flags):
            asm_flags.extend([fl, str(flags[i + 1])])
            i += 1
        i += 1
    return asm_flags


def _looks_like_cross_compiler(compiler: str) -> bool:
    name = Path(compiler).name.lower()
    return any(tok in name for tok in ("aarch64-", "arm64-", "x86_64-", "amd64-", "-linux-gnu-"))


def verify_abi_header(include_dir: Path, expected_abi: int) -> None:
    hdr = include_dir / "kern_edge_cpu_abi.h"
    text = hdr.read_text(encoding="utf-8")
    m = re.search(r"#define\s+KERN_EDGE_CPU_ABI_VERSION\s+(\d+)u?", text)
    if not m:
        raise SystemExit(f"Could not parse KERN_EDGE_CPU_ABI_VERSION in {hdr}")
    found = int(m.group(1))
    if found != expected_abi:
        raise SystemExit(
            f"CPU ABI version mismatch: kernels.toml expects {expected_abi}, "
            f"but {hdr} defines {found}."
        )


def find_tool(name: str, env_var: str = "", cuda_tool: bool = False) -> str:
    if env_var:
        override = os.environ.get(env_var, "").strip()
        if override:
            return override
    if cuda_tool:
        cuda_home = os.environ.get("CUDA_HOME", "").strip()
        if cuda_home:
            cand = Path(cuda_home) / "bin" / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    found = shutil.which(name)
    if found:
        return found
    if cuda_tool:
        fallback = Path("/usr/local/cuda/bin") / name
        if fallback.is_file() and os.access(fallback, os.X_OK):
            return str(fallback)
    raise SystemExit(f"Required tool `{name}` not found on PATH.")


def input_fingerprint(
    target_tag: str,
    source_path: Path,
    cmd: list[str],
    extra_files: list[Path],
    extra_meta: list[str] | None = None,
    include_dirs: list[Path] | None = None,
) -> str:
    h = hashlib.sha256()
    h.update(target_tag.encode("utf-8"))
    h.update(b"\0")
    h.update("\0".join(cmd).encode("utf-8"))
    h.update(b"\0")
    if extra_meta:
        h.update("\0".join(extra_meta).encode("utf-8"))
        h.update(b"\0")
    h.update(source_path.read_bytes())

    seen_files: set[Path] = set()
    for p in sorted(set(extra_files)):
        if p.is_file():
            rp = p.resolve()
            if rp not in seen_files:
                seen_files.add(rp)
                h.update(str(rp).encode("utf-8"))
                h.update(b"\0")
                h.update(rp.read_bytes())

    scan_dirs: list[Path] = []
    kernels_dir = ROOT / "kernels"
    if kernels_dir.is_dir():
        scan_dirs.append(kernels_dir)
    for inc_dir in include_dirs or []:
        if inc_dir.is_dir():
            scan_dirs.append(inc_dir)

    header_files: list[Path] = []
    for base in scan_dirs:
        for pat in ("*.h", "*.hpp", "*.hh", "*.hxx", "*.cuh"):
            header_files.extend(p for p in base.rglob(pat) if p.is_file())

    for hdr in sorted({p.resolve() for p in header_files}):
        if hdr in seen_files:
            continue
        seen_files.add(hdr)
        try:
            label = str(hdr.relative_to(ROOT.resolve()))
        except ValueError:
            label = str(hdr)
        h.update(label.encode("utf-8"))
        h.update(b"\0")
        h.update(hdr.read_bytes())
    return h.hexdigest()


def inspect_cubin(cubin_path: Path, cuobjdump: str, timeout: float = 60.0) -> dict[str, dict[str, int]]:
    proc = subprocess.run(
        [cuobjdump, "-res-usage", str(cubin_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"`{cuobjdump} -res-usage {cubin_path}` failed:\n{proc.stderr}")
    entries: dict[str, dict[str, int]] = {}
    cur: str | None = None
    for line in proc.stdout.splitlines():
        m = re.match(r"\s*Function\s+([^\s:]+)\s*:", line)
        if m:
            cur = m.group(1)
            entries[cur] = {}
            continue
        if cur is not None:
            for key, pat in (
                ("registers", r"REG:(\d+)"),
                ("stack_bytes", r"STACK:(\d+)"),
                ("shared_bytes", r"SHARED:(\d+)"),
                ("local_bytes", r"LOCAL:(\d+)"),
            ):
                rm = re.search(pat, line)
                if rm:
                    entries[cur][key] = int(rm.group(1))
    return entries


def check_forbidden_sass(
    cubin_path: Path,
    cuobjdump: str,
    patterns: list[str],
    mod_name: str,
    arch: str,
    timeout: float = 60.0,
) -> None:
    if not patterns:
        return
    proc = subprocess.run(
        [cuobjdump, "-sass", str(cubin_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"`{cuobjdump} -sass {cubin_path}` failed:\n{proc.stderr}")
    for pat in patterns:
        m = re.search(pat, proc.stdout)
        if m:
            raise RuntimeError(
                f"Forbidden SASS instruction matching `{pat}` (`{m.group(0)}`) "
                f"found in CUDA module `{mod_name}` for {arch}."
            )


def check_cpu_symbols(
    so_path: Path,
    nm: str,
    required_entries: list[str],
    mod_name: str,
    timeout: float = 60.0,
) -> list[str]:
    proc = subprocess.run(
        [nm, "-D", "--defined-only", str(so_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"`{nm} -D --defined-only {so_path}` failed:\n{proc.stderr}")

    exported: set[str] = set()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] in {"T", "W"}:
            exported.add(parts[2].split("@", 1)[0])

    mandatory = ["kern_edge_cpu_abi_version", *required_entries]
    missing = [sym for sym in mandatory if sym not in exported]
    if missing:
        raise RuntimeError(
            f"CPU module `{mod_name}` ({so_path.name}) is missing required exported symbol(s): "
            f"{', '.join(missing)}"
        )
    return sorted(exported)


def extract_objdump_instructions(disasm_text: str) -> list[str]:
    """Extract only decoded instruction mnemonics/operands from `objdump -d`, ignoring symbol labels."""
    insts: list[str] = []
    for line in disasm_text.splitlines():
        m = _OBJDUMP_INST_RE.match(line)
        if not m:
            continue
        inst = m.group(1)
        # Strip trailing `# <comment>` or `<symbol_name>` branch annotations to prevent false positives.
        inst = inst.split("#", 1)[0]
        inst = re.sub(r"<[^>]+>", "", inst).strip()
        if inst:
            insts.append(inst)
    return insts


def check_forbidden_cpu_isa(
    so_path: Path,
    objdump: str,
    patterns: list[str],
    mod_name: str,
    cpu_isa: str,
    timeout: float = 60.0,
) -> None:
    if not patterns:
        return
    proc = subprocess.run(
        [objdump, "-d", str(so_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"`{objdump} -d {so_path}` failed:\n{proc.stderr}")
    instructions = "\n".join(extract_objdump_instructions(proc.stdout))
    for pat in patterns:
        m = re.search(pat, instructions)
        if m:
            raise RuntimeError(
                f"Forbidden CPU instruction matching `{pat}` (`{m.group(0)}`) "
                f"found in CPU module `{mod_name}` for ISA `{cpu_isa}`."
            )


def stage_binary(src: Path, dst: Path, digest: str) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_file() or sha256_file(dst) != digest:
        atomic_copy_file(src, dst)
    return dst


def load_build_index(index_path: Path) -> dict[str, Any]:
    """Load previous `build_index.json` modules map, recovering cleanly on corruption."""
    if not index_path.is_file():
        return {}
    try:
        raw = json.loads(index_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("modules"), dict):
            raise ValueError("missing `modules` object")
        return dict(raw["modules"])
    except (json.JSONDecodeError, OSError, ValueError, TypeError) as exc:
        print(
            f"WARNING: ignoring corrupt build index `{index_path}` ({exc}); rebuilding from scratch.",
            file=sys.stderr,
        )
        return {}


def build_cuda_module(
    name: str,
    spec: dict[str, Any],
    cfg: dict[str, Any],
    arch: str,
    nvcc: str,
    cuobjdump: str,
    build_dir: Path,
    artifacts_dir: Path,
    prev_index: dict[str, Any],
    force: bool,
) -> tuple[str, dict[str, Any]]:
    rel_src = str(spec["source"])
    src_path = ROOT / rel_src
    if not src_path.is_file():
        raise FileNotFoundError(f"Missing CUDA kernel source: {rel_src}")

    cuda_flags_cfg = cfg.get("cuda_flags", {})
    flags = [str(f) for f in cuda_flags_cfg.get("common", ["-std=c++17", "-O3", "-lineinfo"])]
    flags.extend(resolve_arch_overrides(cuda_flags_cfg.get("arch_overrides", {}), arch))
    flags.extend(str(f) for f in spec.get("extra_flags", []))
    for define in spec.get("defines", []):
        flags.append(f"-D{define}")

    inc_flags: list[str] = []
    spec_inc_dirs: list[Path] = []
    for inc in spec.get("includes", []):
        inc_s = str(inc)
        inc_flags.append(f"-I{inc_s}")
        inc_p = Path(inc_s)
        spec_inc_dirs.append(inc_p if inc_p.is_absolute() else (ROOT / inc_p))

    out_ptx = build_dir / f"{name}.ptx"
    out_cubin = build_dir / f"{name}.cubin"
    ptxas_log = build_dir / f"{name}.ptxas.log"
    staged_path = artifacts_dir / f"{name}.cubin"

    ptx_cmd = [
        nvcc,
        *flags,
        f"-arch={arch}",
        "-ptx",
        "-Xcicc",
        f"--orig_src_path_name,{rel_src}",
        *inc_flags,
        "-o",
        str(out_ptx.relative_to(ROOT)),
        rel_src,
    ]
    asm_flags = extract_stage2_asm_flags(flags)

    cubin_cmd = [
        nvcc,
        *asm_flags,
        f"-arch={arch}",
        "-cubin",
        "-Xptxas=-v",
        "-o",
        str(out_cubin.relative_to(ROOT)),
        str(out_ptx.relative_to(ROOT)),
    ]

    declared_entries = [str(e) for e in spec.get("entries", [])]
    forbidden_sass = resolve_forbidden_sass(cuda_flags_cfg.get("forbidden_sass", {}), arch)
    forbidden_sass.extend(str(p) for p in spec.get("forbidden_sass", []))

    fp = input_fingerprint(
        f"cuda:{arch}",
        src_path,
        ptx_cmd + cubin_cmd,
        [],
        extra_meta=["entries:", *declared_entries, "forbidden_sass:", *forbidden_sass],
        include_dirs=spec_inc_dirs,
    )
    prev = prev_index.get(name)
    if (
        not force
        and prev
        and prev.get("fingerprint") == fp
        and out_cubin.is_file()
        and sha256_file(out_cubin) == prev.get("sha256")
    ):
        stage_binary(out_cubin, staged_path, prev["sha256"])
        rec = dict(prev)
        rec["artifact"] = str(staged_path.relative_to(ROOT))
        return name, rec

    proc1 = subprocess.run(
        ptx_cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600.0,
    )
    if proc1.returncode != 0:
        ptxas_log.write_text(proc1.stderr, encoding="utf-8")
        raise RuntimeError(f"nvcc -ptx failed for `{name}`:\n{proc1.stdout}\n{proc1.stderr}")

    ptx_text = out_ptx.read_text(encoding="utf-8", errors="surrogateescape")
    ptx_clean = virtualize_ptx_files(ptx_text, str(ROOT.resolve()) + "/")
    if ptx_clean != ptx_text:
        out_ptx.write_text(ptx_clean, encoding="utf-8", errors="surrogateescape")

    proc2 = subprocess.run(
        cubin_cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600.0,
    )
    ptxas_log.write_text(proc1.stderr + proc2.stderr, encoding="utf-8")
    if proc2.returncode != 0:
        raise RuntimeError(f"nvcc -cubin failed for `{name}`:\n{proc2.stdout}\n{proc2.stderr}")

    resources = inspect_cubin(out_cubin, cuobjdump)
    missing_entries = [e for e in declared_entries if e not in resources]
    if missing_entries:
        raise RuntimeError(
            f"CUDA module `{name}` ({arch}) missing declared kernel entry symbol(s): "
            f"{', '.join(missing_entries)} (found: {', '.join(sorted(resources))})"
        )

    check_forbidden_sass(out_cubin, cuobjdump, forbidden_sass, name, arch)

    digest = sha256_file(out_cubin)
    stage_binary(out_cubin, staged_path, digest)
    record = {
        "target": "cubin",
        "arch": arch,
        "source": rel_src,
        "artifact_filename": staged_path.name,
        "artifact": str(staged_path.relative_to(ROOT)),
        "build_output": str(out_cubin.relative_to(ROOT)),
        "ptxas_log": str(ptxas_log.relative_to(ROOT)),
        "sha256": digest,
        "fingerprint": fp,
        "entries": declared_entries or sorted(resources.keys()),
        "resources": resources,
    }
    return name, record


def build_cpu_module(
    name: str,
    spec: dict[str, Any],
    cfg: dict[str, Any],
    cpu_isa: str,
    include_dir: Path,
    cc: str,
    cxx: str,
    nm: str,
    objdump: str,
    build_dir: Path,
    artifacts_dir: Path,
    prev_index: dict[str, Any],
    force: bool,
) -> tuple[str, dict[str, Any]]:
    rel_src = str(spec["source"])
    src_path = ROOT / rel_src
    if not src_path.is_file():
        raise FileNotFoundError(f"Missing CPU kernel source: {rel_src}")

    abi = str(spec.get("abi", "cpu_cabi"))
    if abi != "cpu_cabi":
        raise RuntimeError(f"Unsupported CPU module ABI `{abi}` on `{name}` (expected `cpu_cabi`).")

    is_cpp = src_path.suffix.lower() in {".cpp", ".cc", ".cxx"}
    compiler = cxx if is_cpp else cc
    std_flag = "-std=c++17" if is_cpp else "-std=c11"

    if not is_host_compatible_isa(cpu_isa) and not _looks_like_cross_compiler(compiler):
        raise RuntimeError(
            f"Target CPU ISA `{cpu_isa}` is incompatible with host `{platform.machine()}` "
            f"using native compiler `{compiler}` (pass a cross-compiler via `--cc`/`--cxx` or use a host-compatible `--cpu-isa`)."
        )

    cpu_flags_cfg = cfg.get("cpu_flags", {})
    flags = [str(f) for f in cpu_flags_cfg.get("common", ["-O3", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror"])]
    isa_flags = [str(f) for f in cpu_flags_cfg.get("isa", {}).get(cpu_isa, [])]
    flags.extend(isa_flags)
    flags.extend(str(f) for f in spec.get("extra_flags", []))
    for define in spec.get("defines", []):
        flags.append(f"-D{define}")

    # Remap clone/include absolute paths so `.so` SHA-256 is reproducible across directories.
    root_resolved = ROOT.resolve()
    inc_resolved = include_dir.resolve()
    repro_flags = [
        f"-ffile-prefix-map={root_resolved}=.",
        f"-fdebug-prefix-map={root_resolved}=.",
        f"-ffile-prefix-map={inc_resolved}=include",
        f"-fdebug-prefix-map={inc_resolved}=include",
    ]

    inc_flags = [f"-I{include_dir}"]
    spec_inc_dirs: list[Path] = []
    for inc in spec.get("includes", []):
        inc_s = str(inc)
        inc_flags.append(f"-I{inc_s}")
        inc_p = Path(inc_s)
        spec_inc_dirs.append(inc_p if inc_p.is_absolute() else (ROOT / inc_p))

    out_so = build_dir / f"{name}.so"
    staged_path = artifacts_dir / f"{name}.so"
    cmd = [
        compiler,
        std_flag,
        *flags,
        *repro_flags,
        *inc_flags,
        rel_src,
        "-o",
        str(out_so.relative_to(ROOT)),
    ]

    declared_entries = [str(e) for e in spec.get("entries", [])]
    forbidden_isa = [str(p) for p in cpu_flags_cfg.get("forbidden_isa", {}).get(cpu_isa, [])]
    forbidden_isa.extend(str(p) for p in spec.get("forbidden_isa", []))

    abi_header = include_dir / "kern_edge_cpu_abi.h"
    fp = input_fingerprint(
        f"cpu:{cpu_isa}",
        src_path,
        cmd,
        [abi_header],
        extra_meta=["entries:", *declared_entries, "forbidden_isa:", *forbidden_isa],
        include_dirs=spec_inc_dirs,
    )
    prev = prev_index.get(name)
    if (
        not force
        and prev
        and prev.get("fingerprint") == fp
        and out_so.is_file()
        and sha256_file(out_so) == prev.get("sha256")
    ):
        stage_binary(out_so, staged_path, prev["sha256"])
        rec = dict(prev)
        rec["artifact"] = str(staged_path.relative_to(ROOT))
        return name, rec

    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300.0,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{compiler} failed for `{name}`:\n{proc.stdout}\n{proc.stderr}")

    exported = check_cpu_symbols(out_so, nm, declared_entries, name)

    check_forbidden_cpu_isa(out_so, objdump, forbidden_isa, name, cpu_isa)

    digest = sha256_file(out_so)
    stage_binary(out_so, staged_path, digest)
    record = {
        "target": "cpu_cabi",
        "cpu_isa": cpu_isa,
        "abi": abi,
        "abi_version": int(cfg.get("toolchain", {}).get("abi_version", 1)),
        "source": rel_src,
        "artifact_filename": staged_path.name,
        "artifact": str(staged_path.relative_to(ROOT)),
        "build_output": str(out_so.relative_to(ROOT)),
        "sha256": digest,
        "fingerprint": fp,
        "entries": declared_entries,
        "exported_symbols": exported,
    }
    return name, record


def expected_sha(spec: dict[str, Any], key: str) -> str:
    raw = spec.get("sha256")
    if isinstance(raw, dict):
        return str(raw.get(key, ""))
    return str(raw or "")


def pin_hashes(
    modules: dict[str, dict[str, Any]],
    gpu_arch: str,
    cpu_isa: str,
    kernels_toml_path: Path | None = None,
) -> None:
    path = kernels_toml_path if kernels_toml_path is not None else (ROOT / "kernels.toml")
    text = path.read_text(encoding="utf-8")
    expected_updates: list[tuple[str, str, str, str]] = []

    for name, rec in modules.items():
        if rec.get("target") == "cubin":
            section = "cuda_kernels"
            key = gpu_arch
        elif rec.get("target") == "cpu_cabi":
            section = "cpu_kernels"
            key = cpu_isa
        else:
            continue
        digest = rec["sha256"]
        name_pat = rf'(?:{re.escape(name)}|"{re.escape(name)}"|\'{re.escape(name)}\')'
        key_pat = rf'(?:"{re.escape(key)}"|\'{re.escape(key)}\'|\b{re.escape(key)}\b)'

        # 1. Handle explicit `[section.<name>.sha256]` subtable if present.
        sub_pat = re.compile(
            rf'(^[ \t]*\[{section}\.{name_pat}\.sha256\][^\n]*\n)(.*?)(?=^[ \t]*\[|\Z)',
            re.MULTILINE | re.DOTALL,
        )
        sub_m = sub_pat.search(text)
        if sub_m:
            header, body = sub_m.group(1), sub_m.group(2)
            pat_sub_key = re.compile(
                rf'^([ \t]*{key_pat}[ \t]*=[ \t]*)(?:"[^"]*"|\'[^\']*\')',
                re.MULTILINE,
            )
            new_body, count = pat_sub_key.subn(rf'\g<1>"{digest}"', body, count=1)
            if not count:
                prefix = body if (not body or body.endswith("\n")) else body + "\n"
                new_body = f'{prefix}{key} = "{digest}"\n'
            text = text[: sub_m.start()] + header + new_body + text[sub_m.end() :]
            expected_updates.append((section, name, key, digest))
            continue

        # 2. Otherwise update inline table, scalar, or append inside `[section.<name>]`.
        sec_pat = re.compile(
            rf'(^[ \t]*\[{section}\.{name_pat}\][^\n]*\n)(.*?)(?=^[ \t]*\[|\Z)',
            re.MULTILINE | re.DOTALL,
        )
        sec_m = sec_pat.search(text)
        if not sec_m:
            raise RuntimeError(
                f"Cannot pin SHA-256 for [{section}.{name}] in {path}: "
                "expected an explicit `[section.name]` table header (inline table syntax is not supported for `--pin`)."
            )
        header, body = sec_m.group(1), sec_m.group(2)

        pat_table = re.compile(
            r"(^[ \t]*sha256[ \t]*=[ \t]*\{)([^}]*?)(\})",
            re.MULTILINE | re.DOTALL,
        )
        tm = pat_table.search(body)
        if tm:
            inner = tm.group(2)
            pat_inline_key = re.compile(
                rf'(^|[\s,])({key_pat}[ \t]*=[ \t]*)(?:"[^"]*"|\'[^\']*\')',
            )
            new_inner, count = pat_inline_key.subn(rf'\g<1>\g<2>"{digest}"', inner, count=1)
            if count:
                repl = f"{tm.group(1)}{new_inner}{tm.group(3)}"
            else:
                inner_s = inner.strip().rstrip(",")
                sep = ", " if inner_s else ""
                repl = f'{tm.group(1)} {inner_s}{sep}{key} = "{digest}" }}'
            new_body = body[: tm.start()] + repl + body[tm.end() :]
        else:
            pat_scalar = re.compile(
                r'^([ \t]*sha256[ \t]*=[ \t]*)(?:"[^"]*"|\'[^\']*\')',
                re.MULTILINE,
            )
            new_body, count = pat_scalar.subn(rf'\g<1>"{digest}"', body, count=1)
            if not count:
                prefix = body if (not body or body.endswith("\n")) else body + "\n"
                new_body = f'{prefix}sha256 = {{ {key} = "{digest}" }}\n'

        text = text[: sec_m.start()] + header + new_body + text[sec_m.end() :]
        expected_updates.append((section, name, key, digest))

    try:
        parsed = tomllib.loads(text)
    except Exception as exc:
        raise RuntimeError(f"pin_hashes produced invalid TOML for {path}: {exc}") from exc

    for section, name, key, digest in expected_updates:
        got_spec = parsed.get(section, {}).get(name, {})
        got_sha = expected_sha(got_spec, key)
        if got_sha != digest:
            raise RuntimeError(
                f"pin_hashes round-trip mismatch for [{section}.{name}] ({key}): "
                f"expected {digest}, got {got_sha!r}"
            )

    atomic_write_text(path, text)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build CUDA (.cubin) and CPU (cpu_cabi .so) kernels.")
    ap.add_argument("--machine", type=Path, default=None, help="Optional machine.toml path")
    ap.add_argument("--arch", default="", help="Target CUDA SM architecture (e.g. sm_89, sm_120, sm_121)")
    ap.add_argument("--cpu-isa", default="", help="Target host CPU ISA tier (e.g. avx512_vnni, avx2, neon)")
    ap.add_argument("--include-dir", default="", help="Directory containing kern_edge_cpu_abi.h")
    ap.add_argument("--gpu", type=int, default=0, help="GPU index used when probing nvidia-smi or machine.toml [[gpus]]")
    ap.add_argument("--nvcc", default="", help="Optional nvcc binary path")
    ap.add_argument("--cuobjdump", default="", help="Optional cuobjdump binary path")
    ap.add_argument("--cc", default="", help="Optional host C compiler path")
    ap.add_argument("--cxx", default="", help="Optional host C++ compiler path")
    ap.add_argument("--nm", default="", help="Optional nm binary path")
    ap.add_argument("--objdump", default="", help="Optional objdump binary path")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4), help="Parallel build jobs")
    ap.add_argument("--force", action="store_true", help="Rebuild all modules ignoring fingerprint cache")
    ap.add_argument("--pin", action="store_true", help="Write built SHA-256 hashes into kernels.toml")
    ap.add_argument("--verify-sha", action="store_true", help="Fail if built SHA-256 != kernels.toml pin")
    ap.add_argument("--only", nargs="*", help="Build only named kernel modules")
    args = ap.parse_args(argv)

    cfg = load_toml(ROOT / "kernels.toml")
    toolchain = cfg.get("toolchain", {})

    cuda_specs: dict[str, Any] = dict(cfg.get("cuda_kernels", {}))
    cpu_specs: dict[str, Any] = dict(cfg.get("cpu_kernels", {}))
    name_overlap = sorted(set(cuda_specs) & set(cpu_specs))
    if name_overlap:
        raise SystemExit(
            f"Module name(s) declared in both [cuda_kernels] and [cpu_kernels]: {', '.join(name_overlap)}"
        )

    if args.only:
        known = set(cuda_specs) | set(cpu_specs)
        missing = [k for k in args.only if k not in known]
        if missing:
            raise SystemExit(f"Unknown kernel module(s) in --only: {', '.join(missing)}")
        only_set = set(args.only)
        cuda_specs = {k: v for k, v in cuda_specs.items() if k in only_set}
        cpu_specs = {k: v for k, v in cpu_specs.items() if k in only_set}

    need_gpu = bool(cuda_specs)
    gpu_arch, cpu_isa = resolve_targets(
        args.machine,
        args.arch,
        args.cpu_isa,
        args.gpu,
        need_gpu=need_gpu,
        probe_gpu=need_gpu,
    )
    eff_gpu_tag = gpu_arch or "cpu"
    target_triple = f"{eff_gpu_tag}-{cpu_isa}"

    nvcc = args.nvcc or find_tool("nvcc", "NVCC", cuda_tool=True) if cuda_specs else ""
    cuobjdump = args.cuobjdump or find_tool("cuobjdump", "CUOBJDUMP", cuda_tool=True) if cuda_specs else ""
    if cuda_specs and toolchain.get("nvcc"):
        ver_proc = subprocess.run(
            [nvcc, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30.0,
            check=False,
        )
        if ver_proc.returncode != 0:
            raise SystemExit(f"`{nvcc} --version` failed:\n{ver_proc.stderr}")
        nvcc_ver = ver_proc.stdout
        if toolchain["nvcc"] not in nvcc_ver:
            raise SystemExit(f"nvcc version `{toolchain['nvcc']}` not found in:\n{nvcc_ver}")

    include_dir: Path | None = None
    cc = cxx = nm = objdump = ""
    if cpu_specs:
        include_dir = find_include_dir(args.include_dir, required=True)
        assert include_dir is not None
        verify_abi_header(include_dir, int(toolchain.get("abi_version", 1)))
        cc = args.cc or str(toolchain.get("cc") or "") or find_tool("gcc", "CC")
        cxx = args.cxx or str(toolchain.get("cxx") or "") or find_tool("g++", "CXX")
        nm = args.nm or find_tool("nm", "NM")
        objdump = args.objdump or find_tool("objdump", "OBJDUMP")

    build_dir = ROOT / "build" / target_triple
    artifacts_dir = ROOT / "artifacts" / "kernels" / target_triple
    build_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    index_path = build_dir / "build_index.json"
    prev_index = load_build_index(index_path)

    modules: dict[str, dict[str, Any]] = dict(prev_index) if args.only else {}
    built_modules: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = []
        for name, spec in cuda_specs.items():
            futs.append(
                pool.submit(
                    build_cuda_module,
                    name,
                    spec,
                    cfg,
                    gpu_arch,
                    nvcc,
                    cuobjdump,
                    build_dir,
                    artifacts_dir,
                    prev_index,
                    args.force,
                )
            )
        for name, spec in cpu_specs.items():
            assert include_dir is not None
            futs.append(
                pool.submit(
                    build_cpu_module,
                    name,
                    spec,
                    cfg,
                    cpu_isa,
                    include_dir,
                    cc,
                    cxx,
                    nm,
                    objdump,
                    build_dir,
                    artifacts_dir,
                    prev_index,
                    args.force,
                )
            )
        for fut in futs:
            mod_name, rec = fut.result()
            modules[mod_name] = rec
            built_modules[mod_name] = rec

    if not args.only:
        active = {rec["artifact_filename"] for rec in modules.values() if "artifact_filename" in rec}
        for stale in list(artifacts_dir.glob("*.cubin")) + list(artifacts_dir.glob("*.so")):
            if stale.name not in active:
                stale.unlink(missing_ok=True)

    if args.verify_sha:
        for name, spec in cuda_specs.items():
            if name not in modules:
                continue
            want = expected_sha(spec, gpu_arch)
            if not want:
                raise SystemExit(
                    f"Missing SHA-256 pin for CUDA module `{name}` ({gpu_arch}) in kernels.toml "
                    "(run `scripts/build.py --pin` to record pins)."
                )
            if modules[name]["sha256"] != want:
                raise SystemExit(
                    f"SHA-256 mismatch for CUDA module `{name}` ({gpu_arch}): "
                    f"expected {want}, got {modules[name]['sha256']}"
                )
        for name, spec in cpu_specs.items():
            if name not in modules:
                continue
            want = expected_sha(spec, cpu_isa)
            if not want:
                raise SystemExit(
                    f"Missing SHA-256 pin for CPU module `{name}` ({cpu_isa}) in kernels.toml "
                    "(run `scripts/build.py --pin` to record pins)."
                )
            if modules[name]["sha256"] != want:
                raise SystemExit(
                    f"SHA-256 mismatch for CPU module `{name}` ({cpu_isa}): "
                    f"expected {want}, got {modules[name]['sha256']}"
                )

    if args.pin:
        pin_hashes(built_modules, gpu_arch, cpu_isa)

    index_doc = {
        "schema_version": 1,
        "gpu_arch": eff_gpu_tag,
        "cpu_isa": cpu_isa,
        "target_triple": target_triple,
        "artifacts_dir": str(artifacts_dir.relative_to(ROOT)),
        "modules": dict(sorted(modules.items())),
    }
    atomic_write_text(index_path, json.dumps(index_doc, indent=2) + "\n")
    print(
        f"Built {len(modules)} module(s) for {target_triple} -> "
        f"{artifacts_dir.relative_to(ROOT)} (index: {index_path.relative_to(ROOT)})"
    )


if __name__ == "__main__":
    main()
