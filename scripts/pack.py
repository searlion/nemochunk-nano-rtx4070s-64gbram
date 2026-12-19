#!/usr/bin/env python3
"""Wrap `kern-edge pack` and `kern-edge verify --kew-cache` for 4096B-aligned `.kew` caches.

Supports selective tier packing (`--only-tier nvme_direct`), full packing (`--all`),
and post-`derive` layout caching (`--run-derive` with `--ram-budget` enforcement).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _common import ROOT, find_kern_edge_bin, load_toml  # noqa: E402


def _slugify(raw: str, fallback: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", raw.strip()).strip(".-_")
    return slug or fallback


def default_nvme_dir() -> Path:
    env_dir = os.environ.get("KERN_EDGE_SPILL_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path(tempfile.gettempdir()) / "kern-edge-spill"


def resolve_config_nvme_dir(config_path: Path | None, target_name: str | None) -> Path | None:
    cfg_file = config_path if config_path is not None else (ROOT / "kern-edge.toml")
    if config_path is not None and not cfg_file.is_file():
        raise SystemExit(f"Config file not found: {config_path}")
    if not cfg_file.is_file():
        return None
    try:
        doc = load_toml(cfg_file)
    except Exception as exc:
        raise SystemExit(f"Invalid TOML in `{cfg_file}`: {exc}") from exc

    eff_target = target_name or str(doc.get("default_target") or "default")
    targets = doc.get("targets", {})
    tcfg = targets.get(eff_target, {}) if isinstance(targets, dict) else {}
    defaults = doc.get("defaults", {}) if isinstance(doc.get("defaults"), dict) else {}

    raw_nvme = (
        (tcfg.get("nvme_dir") if isinstance(tcfg, dict) else None)
        or defaults.get("nvme_dir")
        or doc.get("nvme_dir")
    )
    if not raw_nvme:
        return None
    p = Path(str(raw_nvme))
    return p if p.is_absolute() else (cfg_file.resolve().parent / p)


def default_kew_out_dir(
    base_nvme: Path,
    *,
    config_path: Path | None = None,
    target_name: str | None = None,
    model_toml_path: Path | None = None,
) -> Path:
    """Compute collision-free default `.kew` output directory `<nvme>/<model>-<target>.kew`."""
    mpath = model_toml_path if model_toml_path is not None else (ROOT / "model.toml")
    model_name = "model"
    if mpath.is_file():
        try:
            mcfg = load_toml(mpath)
            raw_name = str(mcfg.get("model", {}).get("name", "")).strip()
            if raw_name:
                model_name = raw_name
        except Exception:
            pass

    eff_target = target_name or ""
    if not eff_target:
        cfg_file = config_path if config_path is not None else (ROOT / "kern-edge.toml")
        if cfg_file.is_file():
            try:
                doc = load_toml(cfg_file)
                eff_target = str(doc.get("default_target") or "").strip()
            except Exception:
                pass
    eff_target = eff_target or "default"

    return base_nvme / f"{_slugify(model_name, 'model')}-{_slugify(eff_target, 'default')}.kew"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Materialize and verify a local 4096B-aligned .kew cache.")
    ap.add_argument("--config", type=Path, default=None, help="Optional explicit kern-edge.toml path")
    ap.add_argument("--target", default=None, help="Optional target profile name in kern-edge.toml")
    ap.add_argument("--manifest", type=Path, default=None, help="Manifest JSON path (optional if set in kern-edge.toml)")
    ap.add_argument("--weights", type=Path, default=None, help="HF .safetensors directory")
    ap.add_argument("--draft-weights", type=Path, default=None, help="Optional draft model weights directory")
    ap.add_argument("--kernels", type=Path, default=None, help="Compiled kernels directory (required for --run-derive)")
    ap.add_argument("--machine", type=Path, default=None, help="Optional machine.toml path")
    mode_group = ap.add_mutually_exclusive_group()
    mode_group.add_argument("--only-tier", default=None, help="Pack only buffers targeting this arena tier (e.g. nvme_direct)")
    mode_group.add_argument("--all", action="store_true", help="Pack all bound weight/source buffers")
    ap.add_argument("--run-derive", action="store_true", help="Execute derive:true programs on GPU and persist post-derive weights")
    ap.add_argument("--ram-budget", default=None, help="Host RAM budget enforced during --run-derive (e.g. 48G)")
    ap.add_argument("--nvme-dir", type=Path, default=None, help="NVMe spill scratch directory")
    ap.add_argument("--gpu", type=int, default=None, help="Optional CUDA device index override when --run-derive is set")
    ap.add_argument("--out", type=Path, default=None, help="Output directory for .kew shards and index.json")
    ap.add_argument("--skip-verify", action="store_true", help="Skip post-pack `kern-edge verify --kew-cache --json`")
    ap.add_argument("--timeout", type=float, default=None, help="Optional subprocess timeout in seconds")
    ap.add_argument("--kern-edge-bin", default="", help="Optional path to `kern-edge` binary")
    args = ap.parse_args(argv)

    kern_edge = find_kern_edge_bin(args.kern_edge_bin, required=True)
    assert kern_edge is not None

    def _abs_opt(p: Path | None) -> Path | None:
        return p.resolve() if p is not None else None

    cfg_path = _abs_opt(args.config)
    manifest_path = _abs_opt(args.manifest)
    weights_path = _abs_opt(args.weights)
    draft_weights_path = _abs_opt(args.draft_weights)
    kernels_path = _abs_opt(args.kernels)
    machine_path = _abs_opt(args.machine)
    nvme_path = _abs_opt(args.nvme_dir)

    if args.out is not None:
        out_dir = args.out.resolve()
    else:
        base_nvme = nvme_path or resolve_config_nvme_dir(cfg_path, args.target) or default_nvme_dir()
        out_dir = default_kew_out_dir(base_nvme, config_path=cfg_path, target_name=args.target)

    global_opts: list[str] = []
    if cfg_path is not None:
        global_opts.extend(["--config", str(cfg_path)])
    if args.target is not None:
        global_opts.extend(["--target", args.target])

    pack_cmd = [str(kern_edge), *global_opts, "pack", "--out", str(out_dir)]
    if manifest_path is not None:
        pack_cmd.extend(["--manifest", str(manifest_path)])
    if weights_path is not None:
        pack_cmd.extend(["--weights", str(weights_path)])
    if draft_weights_path is not None:
        pack_cmd.extend(["--draft-weights", str(draft_weights_path)])
    if machine_path is not None:
        pack_cmd.extend(["--machine", str(machine_path)])
    if args.only_tier is not None:
        pack_cmd.extend(["--only-tier", args.only_tier])
    elif args.all:
        pack_cmd.append("--all")
    if args.run_derive:
        pack_cmd.append("--run-derive")
        if kernels_path is not None:
            pack_cmd.extend(["--kernels", str(kernels_path)])
    if args.gpu is not None:
        pack_cmd.extend(["--gpu", str(args.gpu)])
    if args.ram_budget is not None:
        pack_cmd.extend(["--ram-budget", args.ram_budget])
    if nvme_path is not None:
        pack_cmd.extend(["--nvme-dir", str(nvme_path)])

    print("Running:", " ".join(pack_cmd))
    try:
        pack_proc = subprocess.run(pack_cmd, cwd=ROOT, timeout=args.timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise SystemExit(f"`kern-edge pack` timed out after {args.timeout}s") from exc
    if pack_proc.returncode != 0:
        raise SystemExit(f"`kern-edge pack` failed with exit code {pack_proc.returncode}.")

    if not args.skip_verify:
        verify_cmd = [str(kern_edge), *global_opts, "verify", "--kew-cache", str(out_dir), "--json"]
        if manifest_path is not None:
            verify_cmd.insert(len(global_opts) + 2, str(manifest_path))
        if weights_path is not None:
            verify_cmd.extend(["--weights", str(weights_path)])
        if draft_weights_path is not None:
            verify_cmd.extend(["--draft-weights", str(draft_weights_path)])
        if kernels_path is not None:
            verify_cmd.extend(["--kernels", str(kernels_path)])
        if machine_path is not None:
            verify_cmd.extend(["--machine", str(machine_path)])
        print("Verifying:", " ".join(verify_cmd))
        verify_timeout = args.timeout if args.timeout is not None else 300.0
        try:
            proc = subprocess.run(
                verify_cmd,
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=verify_timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise SystemExit(f"`kern-edge verify --kew-cache` timed out after {verify_timeout}s") from exc
        if proc.returncode != 0:
            raise SystemExit(f"`kern-edge verify --kew-cache` failed:\n{proc.stdout}\n{proc.stderr}")
        print(proc.stdout.strip())


if __name__ == "__main__":
    main()
