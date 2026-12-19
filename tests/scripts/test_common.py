"""Pure-CPU unit tests for scripts/_common.py."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import _common  # noqa: E402


class TestCommon(unittest.TestCase):
    def test_tomllib_stdlib_only(self) -> None:
        self.assertEqual(_common.tomllib.__name__, "tomllib")

    def test_resolve_profile_config_inherits_geometry_and_legacy_compat(self) -> None:
        modern_cfg = {
            "geometry": {
                "num_layers": 16,
                "dim": 2048,
                "max_tokens": 1024,
                "native_max_context": 262144,
                "serve_max_context": 131072,
                "max_seqs": 4,
                "spec_tokens": 0,
            },
            "profiles": {
                "block0": {"num_layers": 4, "workload": "workloads/guard.toml"},
                "spec_decode": {"spec_tokens": 8, "workload": "workloads/serve_spec.toml"},
            },
        }
        b0 = _common.resolve_profile_config(modern_cfg, "block0")
        self.assertEqual(b0["num_layers"], 4)
        self.assertEqual(b0["dim"], 2048)
        self.assertEqual(b0["serve_max_context"], 131072)
        self.assertEqual(b0["native_max_context"], 262144)
        self.assertEqual(b0["max_context"], 131072)
        self.assertEqual(b0["max_seqs"], 4)

        sp = _common.resolve_profile_config(modern_cfg, "spec_decode")
        self.assertEqual(sp["num_layers"], 16)
        self.assertEqual(sp["spec_tokens"], 8)

        # Legacy derived repo without `[geometry]`: per-profile `max_context` still works.
        legacy_cfg = {
            "profiles": {
                "default": {
                    "num_layers": 8,
                    "dim": 512,
                    "max_tokens": 256,
                    "max_seqs": 2,
                    "max_context": 32768,
                }
            }
        }
        leg = _common.resolve_profile_config(legacy_cfg, "default")
        self.assertEqual(leg["max_context"], 32768)
        self.assertEqual(leg["serve_max_context"], 32768)
        self.assertEqual(leg["native_max_context"], 32768)

    def test_resolve_machine_gpu_multi_gpu_array(self) -> None:
        machine_cfg = {
            "gpu": {"index": 0, "sm": "sm_89"},
            "gpus": [
                {"index": 0, "sm": "sm_89"},
                {"index": 1, "sm": "sm_120"},
            ],
            "host": {"isa": "avx512"},
        }
        self.assertEqual(_common.resolve_machine_gpu(machine_cfg, 0)["sm"], "sm_89")
        self.assertEqual(_common.resolve_machine_gpu(machine_cfg, 1)["sm"], "sm_120")
        self.assertEqual(_common.resolve_machine_gpu(machine_cfg, 2), {})

        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "machine.toml"
            mpath.write_text(
                'schema_version = 1\n'
                '[gpu]\nindex = 0\nsm = "sm_89"\n'
                '[host]\nisa = "avx2"\n'
                '[[gpus]]\nindex = 0\nsm = "sm_89"\n'
                '[[gpus]]\nindex = 1\nsm = "sm_121"\n',
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"KERN_EDGE_CUDA_ARCH": "", "KERN_EDGE_CPU_ISA": ""}):
                arch0, isa0 = _common.resolve_targets(machine_path=mpath, gpu_index=0)
                arch1, isa1 = _common.resolve_targets(machine_path=mpath, gpu_index=1)
        self.assertEqual((arch0, isa0), ("sm_89", "avx2"))
        self.assertEqual((arch1, isa1), ("sm_121", "avx2"))

    def test_find_kern_edge_bin_and_include_fail_closed_on_bad_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_bin = Path(tmp) / "nonexistent-kern-edge"
            missing_inc = Path(tmp) / "nonexistent-include"
            with mock.patch.dict(os.environ, {"KERN_EDGE_BIN": str(missing_bin)}):
                with self.assertRaises(SystemExit):
                    _common.find_kern_edge_bin()
            with mock.patch.dict(os.environ, {"KERN_EDGE_INCLUDE": str(missing_inc)}):
                with self.assertRaises(SystemExit):
                    _common.find_include_dir()

    def test_atomic_write_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "nested" / "file.txt"
            _common.atomic_write_text(p, "hello\n")
            self.assertEqual(p.read_text(encoding="utf-8"), "hello\n")
            self.assertEqual(list(p.parent.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
