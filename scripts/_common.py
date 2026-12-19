"""Shared stdlib-only helpers for kern-edge model repository scripts and tests.

Requires Python >= 3.11 (stdlib `tomllib`). Provides TOML loading, atomic file writes,
SHA-256 hashing, `[geometry]` profile inheritance, CUDA/CPU target detection and
precedence resolution (`CLI > env > machine.toml > model.toml > probe`) with multi-GPU
`[[gpus]]` support, and fail-closed `kern-edge` binary / `kern_edge_cpu_abi.h` discovery.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import tomllib
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

X86_CPU_ISAS = frozenset(
    {
        "avx2",
        "avx_vnni",
        "avx512",
        "avx512_vnni",
        "avx512_bf16",
        "amx",
    }
)

ARM_CPU_ISAS = frozenset(
    {
        "neon",
        "bf16",
        "i8mm",
        "sve",
        "sve2",
    }
)

SUPPORTED_CPU_ISAS = frozenset({"scalar"}) | X86_CPU_ISAS | ARM_CPU_ISAS


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    """Atomically write `text` to `path` via same-dir tempfile -> fsync -> os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as fout:
            fout.write(text)
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_copy_file(src: Path, dst: Path) -> None:
    """Atomically copy `src` to `dst` via same-dir tempfile -> fsync -> os.replace."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=f".{dst.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with src.open("rb") as fin, os.fdopen(fd, "wb") as fout:
            shutil.copyfileobj(fin, fout)
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(tmp_path, dst)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def resolve_profile_config(model_cfg: dict[str, Any], profile_name: str) -> dict[str, Any]:
    """Merge shared `[geometry]` with `[profiles.<profile_name>]` deltas.

    Preserves full backward compatibility with derived repos that declare geometry keys
    directly inside `[profiles.<profile_name>]` (with or without a `[geometry]` table).
    """
    profiles = model_cfg.get("profiles", {})
    if not isinstance(profiles, dict) or profile_name not in profiles:
        avail = ", ".join(sorted(profiles)) if isinstance(profiles, dict) else "<none>"
        raise SystemExit(f"Unknown profile `{profile_name}` in model.toml (available: {avail}).")
    raw_prof = profiles[profile_name]
    if not isinstance(raw_prof, dict):
        raise SystemExit(f"Profile `{profile_name}` in model.toml must be a table.")

    raw_geom = model_cfg.get("geometry", {})
    merged: dict[str, Any] = dict(raw_geom) if isinstance(raw_geom, dict) else {}
    merged.update(raw_prof)

    # Normalize context keys across `[geometry]` (`serve_max_context`/`native_max_context`)
    # and legacy per-profile `max_context`.
    if "max_context" in raw_prof and "serve_max_context" not in raw_prof:
        serve_ctx = raw_prof["max_context"]
    else:
        serve_ctx = merged.get("serve_max_context", merged.get("max_context", merged.get("native_max_context", 8192)))
    native_ctx = merged.get("native_max_context", serve_ctx)

    merged["serve_max_context"] = serve_ctx
    merged["native_max_context"] = native_ctx
    merged["max_context"] = serve_ctx
    return merged


def resolve_machine_gpu(machine_cfg: dict[str, Any], gpu_index: int = 0) -> dict[str, Any]:
    """Select GPU entry for `gpu_index` from `machine.toml` (`[[gpus]]` first, then `[gpu]`)."""
    gpus = machine_cfg.get("gpus")
    if isinstance(gpus, list) and gpus:
        for idx, entry in enumerate(gpus):
            if not isinstance(entry, dict):
                continue
            entry_idx = entry.get("index", idx)
            if isinstance(entry_idx, int) and not isinstance(entry_idx, bool) and entry_idx == gpu_index:
                return entry
    gpu = machine_cfg.get("gpu")
    if isinstance(gpu, dict):
        entry_idx = gpu.get("index", 0)
        if gpu_index == 0 or (isinstance(entry_idx, int) and not isinstance(entry_idx, bool) and entry_idx == gpu_index):
            return gpu
    return {}


def detect_cuda_arch(gpu_index: int = 0, *, check_env: bool = True, timeout: float = 30.0) -> str:
    if check_env:
        env_arch = os.environ.get("KERN_EDGE_CUDA_ARCH", "").strip()
        if env_arch:
            return env_arch
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=compute_cap",
                "--format=csv,noheader",
                "-i",
                str(gpu_index),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(
            f"Failed to auto-detect CUDA compute capability for GPU {gpu_index} via `nvidia-smi` ({exc}); "
            "pass `--arch sm_XX`, `--machine machine.toml`, or set `KERN_EDGE_CUDA_ARCH=sm_XX`."
        ) from exc

    if proc.returncode != 0:
        raise SystemExit(
            f"Failed to auto-detect CUDA compute capability for GPU {gpu_index} via `nvidia-smi` "
            f"(rc={proc.returncode}: {proc.stderr.strip()}); "
            "pass `--arch sm_XX`, `--machine machine.toml`, or set `KERN_EDGE_CUDA_ARCH=sm_XX`."
        )

    out = proc.stdout.strip()
    first = out.splitlines()[0].strip() if out else ""
    if (
        not first
        or first.upper() in {"[N/A]", "N/A", "[NOT SUPPORTED]", "NOT SUPPORTED"}
        or "." not in first
    ):
        raise SystemExit(
            f"`nvidia-smi` returned unsupported compute capability `{first or '<empty>'}` for GPU {gpu_index} "
            "(common on integrated/UMA hosts); pass `--arch sm_XX`, `--machine machine.toml`, "
            "or set `KERN_EDGE_CUDA_ARCH=sm_XX`."
        )
    major, minor = first.split(".", 1)
    if not (major.isdigit() and minor.isdigit()):
        raise SystemExit(
            f"Could not parse compute capability `{first}` from `nvidia-smi` for GPU {gpu_index}; "
            "pass `--arch sm_XX` or set `KERN_EDGE_CUDA_ARCH=sm_XX`."
        )
    return f"sm_{major}{minor}"


def detect_cpu_isa(*, check_env: bool = True) -> str:
    if check_env:
        env_isa = os.environ.get("KERN_EDGE_CPU_ISA", "").strip()
        if env_isa:
            return env_isa

    arch = platform.machine().lower()
    cpuinfo_path = Path("/proc/cpuinfo")
    if not cpuinfo_path.is_file():
        return "scalar"
    text = cpuinfo_path.read_text(encoding="utf-8", errors="replace")

    if arch in {"x86_64", "amd64"}:
        flags: set[str] = set()
        for line in text.splitlines():
            if line.startswith("flags") and ":" in line:
                flags = set(line.split(":", 1)[1].split())
                break
        if "amx_tile" in flags and "amx_bf16" in flags:
            return "amx"
        for tok, isa in (
            ("avx512_bf16", "avx512_bf16"),
            ("avx512_vnni", "avx512_vnni"),
            ("avx512f", "avx512"),
            ("avx_vnni", "avx_vnni"),
            ("avx2", "avx2"),
        ):
            if tok in flags:
                return isa
        return "scalar"

    if arch in {"aarch64", "arm64"}:
        features: set[str] = set()
        for line in text.splitlines():
            if line.startswith("Features") and ":" in line:
                features = set(line.split(":", 1)[1].split())
                break
        for tok, isa in (
            ("sve2", "sve2"),
            ("sve", "sve"),
            ("i8mm", "i8mm"),
            ("bf16", "bf16"),
            ("asimd", "neon"),
            ("neon", "neon"),
        ):
            if tok in features:
                return isa
        return "scalar"

    return "scalar"


def is_host_compatible_isa(cpu_isa: str) -> bool:
    if cpu_isa == "scalar":
        return True
    arch = platform.machine().lower()
    if arch in {"x86_64", "amd64"}:
        return cpu_isa in X86_CPU_ISAS
    if arch in {"aarch64", "arm64"}:
        return cpu_isa in ARM_CPU_ISAS
    return False


def resolve_targets(
    machine_path: Path | None = None,
    arch_arg: str = "",
    cpu_isa_arg: str = "",
    gpu_index: int = 0,
    model_cfg: dict[str, Any] | None = None,
    *,
    need_gpu: bool = True,
    probe_gpu: bool = True,
    root: Path | None = None,
) -> tuple[str, str]:
    """Resolve `(gpu_arch, cpu_isa)` using precedence: CLI > env > machine.toml > model.toml > probe."""
    base = root if root is not None else ROOT
    machine_cfg: dict[str, Any] = {}
    if machine_path is not None:
        if not machine_path.is_file():
            raise SystemExit(f"Machine config not found: {machine_path}")
        try:
            machine_cfg = load_toml(machine_path)
        except Exception as exc:
            raise SystemExit(f"Invalid TOML in machine config `{machine_path}`: {exc}") from exc
    elif (base / "machine.toml").is_file():
        try:
            machine_cfg = load_toml(base / "machine.toml")
        except Exception as exc:
            raise SystemExit(f"Invalid TOML in `{base / 'machine.toml'}`: {exc}") from exc

    if model_cfg is None:
        model_toml = base / "model.toml"
        model_cfg = load_toml(model_toml) if model_toml.is_file() else {}
    model_targets = model_cfg.get("targets", {})

    env_arch = os.environ.get("KERN_EDGE_CUDA_ARCH", "").strip()
    env_isa = os.environ.get("KERN_EDGE_CPU_ISA", "").strip()

    cpu_isa = (
        cpu_isa_arg.strip()
        or env_isa
        or str(machine_cfg.get("host", {}).get("isa", "")).strip()
        or str(model_targets.get("default_cpu_isa", "")).strip()
        or detect_cpu_isa(check_env=False)
    )
    if cpu_isa not in SUPPORTED_CPU_ISAS:
        raise SystemExit(
            f"Unsupported CPU ISA `{cpu_isa}` (expected one of: {', '.join(sorted(SUPPORTED_CPU_ISAS))})."
        )

    gpu_entry = resolve_machine_gpu(machine_cfg, gpu_index=gpu_index)
    non_probe_arch = (
        arch_arg.strip()
        or env_arch
        or str(gpu_entry.get("sm", "")).strip()
        or str(model_targets.get("default_gpu_arch", "")).strip()
    )

    gpu_arch = ""
    if need_gpu:
        gpu_arch = non_probe_arch or (detect_cuda_arch(gpu_index, check_env=False) if probe_gpu else "")
    elif non_probe_arch:
        gpu_arch = non_probe_arch

    return gpu_arch, cpu_isa


def find_include_dir(explicit: str = "", *, required: bool = False, root: Path | None = None) -> Path | None:
    if explicit:
        cand = Path(explicit)
        if (cand / "kern_edge_cpu_abi.h").is_file():
            return cand.resolve()
        if required:
            raise SystemExit(
                f"Explicit `--include-dir` does not contain `kern_edge_cpu_abi.h`: {explicit}"
            )
        return None

    env_inc = os.environ.get("KERN_EDGE_INCLUDE", "").strip()
    if env_inc:
        cand = Path(env_inc)
        if (cand / "kern_edge_cpu_abi.h").is_file():
            return cand.resolve()
        raise SystemExit(
            f"`KERN_EDGE_INCLUDE` does not contain `kern_edge_cpu_abi.h`: {env_inc}"
        )

    base = root if root is not None else ROOT
    candidates = [
        base / "include",
        base.parent / "kern-edge" / "include",
    ]
    if base.resolve() != ROOT.resolve():
        candidates.extend([ROOT / "include", ROOT.parent / "kern-edge" / "include"])
    for cand in candidates:
        if (cand / "kern_edge_cpu_abi.h").is_file():
            return cand.resolve()

    if required:
        searched = ", ".join(str(c) for c in candidates)
        raise SystemExit(
            f"Could not locate `kern_edge_cpu_abi.h` (searched: {searched}). "
            "Pass `--include-dir <path>` or set `KERN_EDGE_INCLUDE`."
        )
    return None


def find_kern_edge_bin(explicit: str = "", *, required: bool = False, root: Path | None = None) -> Path | None:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise SystemExit(f"`--kern-edge-bin` not found: {explicit}")
        return p.resolve()

    env_bin = os.environ.get("KERN_EDGE_BIN", "").strip()
    if env_bin:
        p = Path(env_bin)
        if not p.is_file():
            raise SystemExit(f"`KERN_EDGE_BIN` points to nonexistent file: {env_bin}")
        return p.resolve()

    found = shutil.which("kern-edge")
    if found:
        return Path(found).resolve()

    base = root if root is not None else ROOT
    siblings = [base.parent / "kern-edge" / "target" / "release" / "kern-edge"]
    if base.resolve() != ROOT.resolve():
        siblings.append(ROOT.parent / "kern-edge" / "target" / "release" / "kern-edge")
    for sibling in siblings:
        if sibling.is_file():
            return sibling.resolve()

    if required:
        raise SystemExit(
            "Could not locate `kern-edge` binary "
            "(set `KERN_EDGE_BIN`, pass `--kern-edge-bin`, or add to PATH)."
        )
    return None
