"""Pure-CPU unit tests for tests/invariants/test_invariants.py and tests/unit/harness.py."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "tests" / "invariants", REPO_ROOT / "tests" / "unit"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import harness  # noqa: E402
import test_invariants as inv_mod  # noqa: E402


class TestInvariantsAndHarness(unittest.TestCase):
    def test_invariants_accepts_dense_not_applicable_and_rejects_failures(self) -> None:
        dense_ok = {
            "pass": True,
            "passed": 3,
            "failed": 0,
            "skipped": 0,
            "not_applicable": 1,
            "results": [
                {"name": "eager_vs_graph", "status": "pass"},
                {"name": "chunk_prefill", "status": "pass"},
                {"name": "lru_eviction", "status": "pass"},
                {"name": "vmm_resize_invariance", "status": "not_applicable"},
            ],
        }
        res = inv_mod.validate_invariants_report(dense_ok, returncode=0)
        self.assertTrue(res["pass"])

        # Any fail must raise AssertionError.
        with self.assertRaises(AssertionError):
            inv_mod.validate_invariants_report(
                {
                    "pass": False,
                    "results": [
                        {"name": "eager_vs_graph", "status": "pass"},
                        {"name": "chunk_prefill", "status": "fail"},
                    ],
                },
                returncode=1,
            )

        # Any skipped must raise AssertionError even if rc == 0.
        with self.assertRaises(AssertionError):
            inv_mod.validate_invariants_report(
                {
                    "pass": True,
                    "results": [
                        {"name": "eager_vs_graph", "status": "pass"},
                        {"name": "lru_eviction", "status": "skipped"},
                    ],
                },
                returncode=0,
            )

        # passed == 0 (all not_applicable) must raise AssertionError.
        with self.assertRaises(AssertionError):
            inv_mod.validate_invariants_report(
                {
                    "pass": True,
                    "results": [{"name": "vmm_resize_invariance", "status": "not_applicable"}],
                },
                returncode=0,
            )

        # Non-zero returncode must raise AssertionError even if JSON claims pass.
        with self.assertRaises(AssertionError):
            inv_mod.validate_invariants_report(dense_ok, returncode=2)

    def test_invariants_forwards_new_cli_flags(self) -> None:
        args = inv_mod.parse_args(
            [
                "--check-vmm-resize",
                "false",
                "--check-chunk-prefill",
                "true",
                "--check-lru-eviction",
                "false",
                "--check-spill-odirect",
                "--spill-mib",
                "128",
            ]
        )
        cmd = inv_mod.build_invariants_cmd(args, Path("/usr/bin/kern-edge"))
        self.assertIn("--check-vmm-resize=false", cmd)
        self.assertIn("--check-chunk-prefill", cmd)
        self.assertIn("--check-lru-eviction", cmd)
        self.assertIn("--check-spill-odirect", cmd)
        self.assertIn("--spill-mib", cmd)
        self.assertIn("128", cmd)

        # Bare `--check-vmm-resize` maps to `=true`.
        args2 = inv_mod.parse_args(["--check-vmm-resize"])
        cmd2 = inv_mod.build_invariants_cmd(args2, Path("/usr/bin/kern-edge"))
        self.assertIn("--check-vmm-resize=true", cmd2)

    def test_kern_cpu_ctx_112b_layout_and_aligned_args_pack(self) -> None:
        self.assertEqual(ctypes.sizeof(harness.KernCpuCtx), 112)
        self.assertEqual(harness.KernCpuCtx.worker_numa_node.offset, 96)
        self.assertEqual(harness.KernCpuCtx.parallel_for_numa.offset, 104)

        for n in (0, 1, 3, 7, 13, 40, 65):
            payload = bytes(range(n))
            buf, addr = harness.pack_aligned_args(payload)
            self.assertEqual(addr % 8, 0)
            self.assertEqual(ctypes.string_at(addr, n), payload)
            del buf

    def test_compute_sanitizer_timeout_kills_process_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            pid_file = tdir / "grandchild.pid"
            # Fake sanitizer wrapper spawning a grandchild that sleeps 60s.
            fake_san = tdir / "fake-sanitizer"
            fake_san.write_text(
                "#!/bin/sh\n"
                f"sleep 60 &\n"
                f"echo $! > {pid_file}\n"
                "wait\n",
                encoding="utf-8",
            )
            fake_san.chmod(0o755)
            with self.assertRaises(RuntimeError) as ctx:
                harness.run_compute_sanitizer(
                    ["true"],
                    tool="memcheck",
                    cwd=tdir,
                    timeout=0.5,
                    sanitizer_bin=str(fake_san),
                )
            self.assertIn("timed out", str(ctx.exception))
            if pid_file.is_file():
                gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
                # Give kernel a brief moment to reap the killed process group.
                deadline = time.monotonic() + 2.0
                alive = True
                while time.monotonic() < deadline:
                    try:
                        os.kill(gc_pid, 0)
                    except ProcessLookupError:
                        alive = False
                        break
                    time.sleep(0.05)
                self.assertFalse(alive, msg=f"grandchild PID {gc_pid} survived sanitizer PGID teardown")


if __name__ == "__main__":
    unittest.main()
