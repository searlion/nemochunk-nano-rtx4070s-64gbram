#!/usr/bin/env python3
"""L1 reference-free runtime invariants wrapper calling `kern-edge test invariants --json`.

Enforces exit code 0 with non-empty results, `pass == true`, `passed > 0`, and 0 failed/skipped
invariants (`status in {"pass", "not_applicable"}`, supporting dense models without `BytePool`):
  - Eager == CUDA Graph replay invariance
  - Single-chunk == multi-chunk prefill invariance
  - Forced LRU cache eviction invariance
  - Elastic VMM shrink/regrow invariance (`not_applicable` on dense models unless forced)
  - Optional `--check-ram-budget-overflow` NVMe weight overflow invariance
  - Optional `--check-spill-odirect` zero-double-buffer O_DIRECT spill cost check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = str(ROOT / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _common import find_kern_edge_bin  # noqa: E402

ALLOWED_INVARIANT_STATUSES = frozenset({"pass", "not_applicable"})


def _resolve_opt(path: Path | None) -> Path | None:
    return path.resolve() if path is not None else None


def validate_invariants_report(report: Any, returncode: int, stderr: str = "") -> dict[str, Any]:
    """Validate `kern-edge test invariants --json` payload (fail-closed on any fail/skip/empty)."""
    if not isinstance(report, dict):
        raise AssertionError(f"L1 invariants gate failed: non-object JSON report (rc={returncode}):\n{stderr}")

    results = report.get("results", report.get("invariants"))
    if not isinstance(results, list) or not results:
        raise AssertionError(
            f"L1 invariants gate failed: empty or missing results (rc={returncode}):\n"
            f"{json.dumps(report, indent=2)}\n{stderr}"
        )

    passed = 0
    not_applicable = 0
    failed = 0
    skipped = 0
    invalid: list[Any] = []
    for item in results:
        if not isinstance(item, dict):
            invalid.append(item)
            continue
        status = str(item.get("status", "")).strip().lower()
        if status == "pass":
            passed += 1
        elif status == "not_applicable":
            not_applicable += 1
        elif status == "fail":
            failed += 1
        elif status == "skipped":
            skipped += 1
        else:
            invalid.append(item)

    reported_failed = report.get("failed")
    reported_skipped = report.get("skipped")
    reported_passed = report.get("passed")
    summary_mismatch = (
        (isinstance(reported_failed, int) and reported_failed != 0)
        or (isinstance(reported_skipped, int) and reported_skipped != 0)
        or (isinstance(reported_passed, int) and reported_passed <= 0)
    )

    if (
        returncode != 0
        or report.get("pass") is not True
        or failed != 0
        or skipped != 0
        or invalid
        or passed <= 0
        or summary_mismatch
    ):
        raise AssertionError(
            f"L1 invariants gate failed (rc={returncode}, pass={report.get('pass')!r}, "
            f"passed={passed}, not_applicable={not_applicable}, failed={failed}, skipped={skipped}, "
            f"invalid={len(invalid)}/{len(results)}):\n"
            f"{json.dumps(report, indent=2)}\n{stderr}"
        )
    return report


def build_invariants_cmd(args: argparse.Namespace, kern_edge: Path) -> list[str]:
    cmd: list[str] = [str(kern_edge)]
    config_path = _resolve_opt(args.config)
    if config_path is not None:
        cmd.extend(["--config", str(config_path)])
    if args.target is not None:
        cmd.extend(["--target", args.target])
    cmd.extend(["test", "invariants", "--json"])

    opt_pairs = [
        ("--manifest", _resolve_opt(args.manifest)),
        ("--kernels", _resolve_opt(args.kernels)),
        ("--weights", _resolve_opt(args.weights)),
        ("--draft-weights", _resolve_opt(args.draft_weights)),
        ("--kew-cache", _resolve_opt(args.kew_cache)),
        ("--machine", _resolve_opt(args.machine)),
        ("--gpu", args.gpu),
        ("--ram-budget", args.ram_budget),
        ("--nvme-dir", _resolve_opt(args.nvme_dir)),
        ("--tokens", args.tokens),
        ("--cos-tol", args.cos_tol),
        ("--kl-tol", args.kl_tol),
        ("--check-chunk-prefill", args.check_chunk_prefill),
        ("--check-lru-eviction", args.check_lru_eviction),
        ("--spill-mib", args.spill_mib),
    ]
    for flag, val in opt_pairs:
        if val is not None:
            cmd.extend([flag, str(val)])
    if args.check_vmm_resize is not None:
        cmd.append(f"--check-vmm-resize={args.check_vmm_resize}")
    if args.check_ram_budget_overflow:
        cmd.append("--check-ram-budget-overflow")
    if args.check_spill_odirect:
        cmd.append("--check-spill-odirect")
    return cmd


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run `kern-edge test invariants --json` and enforce 0 fail / 0 skip.")
    ap.add_argument("--config", type=Path, default=None, help="Optional explicit kern-edge.toml path")
    ap.add_argument("--target", default=None, help="Optional target name in kern-edge.toml")
    ap.add_argument("--manifest", type=Path, default=None, help="Manifest JSON path")
    ap.add_argument("--kernels", type=Path, default=None, help="Compiled kernels directory")
    ap.add_argument("--weights", type=Path, default=None, help="Optional weights directory")
    ap.add_argument("--draft-weights", type=Path, default=None, help="Optional draft weights directory")
    ap.add_argument("--kew-cache", type=Path, default=None, help="Optional .kew cache directory")
    ap.add_argument("--machine", type=Path, default=None, help="Optional machine.toml path")
    ap.add_argument("--gpu", type=int, default=None, help="CUDA device index")
    ap.add_argument("--ram-budget", default=None, help="Optional host RAM budget (e.g. 48G)")
    ap.add_argument("--nvme-dir", type=Path, default=None, help="Optional NVMe spill directory")
    ap.add_argument("--tokens", default=None, help="Comma-separated prompt token IDs")
    ap.add_argument("--cos-tol", type=float, default=None, help="Minimum cosine similarity threshold")
    ap.add_argument("--kl-tol", type=float, default=None, help="Maximum symmetric KL divergence threshold")
    ap.add_argument(
        "--check-chunk-prefill",
        choices=("true", "false"),
        default=None,
        help="Enable or disable single-chunk vs multi-chunk prefill invariance",
    )
    ap.add_argument(
        "--check-lru-eviction",
        choices=("true", "false"),
        default=None,
        help="Enable or disable forced LRU cache eviction invariance",
    )
    ap.add_argument(
        "--check-vmm-resize",
        nargs="?",
        const="true",
        choices=("true", "false"),
        default=None,
        help="Tri-state VMM shrink/regrow check (omit for auto; true to require; false to disable)",
    )
    ap.add_argument(
        "--check-ram-budget-overflow",
        action="store_true",
        help="Verify logits invariance across --ram-budget NVMe weight overflow",
    )
    ap.add_argument(
        "--check-spill-odirect",
        action="store_true",
        help="Measure O_DIRECT SpillCost admissibility",
    )
    ap.add_argument(
        "--spill-mib",
        type=int,
        default=None,
        help="Spill size in MiB for `--check-spill-odirect`",
    )
    ap.add_argument("--timeout", type=float, default=600.0, help="Subprocess timeout in seconds")
    ap.add_argument("--kern-edge-bin", default="", help="Optional path to `kern-edge` binary")
    return ap.parse_args(argv)


def run_invariants(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    kern_edge = find_kern_edge_bin(args.kern_edge_bin, required=True)
    assert kern_edge is not None
    cmd = build_invariants_cmd(args, kern_edge)

    try:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=args.timeout if args.timeout > 0 else None,
        )
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(
            f"`kern-edge test invariants --json` timed out after {args.timeout:.1f}s"
        ) from exc

    raw = proc.stdout.strip()
    try:
        report = json.loads(raw) if raw else {}
    except json.JSONDecodeError as exc:
        raise AssertionError(
            f"`kern-edge test invariants --json` emitted non-JSON output (rc={proc.returncode}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        ) from exc

    return validate_invariants_report(report, proc.returncode, proc.stderr)


def test_runtime_invariants() -> None:
    """Pytest entry point running L1 invariants via workspace `kern-edge.toml`."""
    run_invariants([])


def main() -> None:
    report = run_invariants(sys.argv[1:])
    print(json.dumps(report, indent=2))
    print("L1 invariants: PASS (0 failed, 0 skipped)")


if __name__ == "__main__":
    main()
