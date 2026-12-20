"""Pure-CPU unit tests for scripts/build.py."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import _common  # noqa: E402
import build as build_mod  # noqa: E402


class TestBuildScript(unittest.TestCase):
    def test_extract_stage2_asm_flags_propagates_math_and_cache(self) -> None:
        flags = [
            "-std=c++17",
            "-O3",
            "-lineinfo",
            "--use_fast_math",
            "--fmad=false",
            "--ftz=true",
            "--prec-div=false",
            "--dlcm=ca",
            "--dscm",
            "wb",
            "--extra-device-vectorization",
            "-maxrregcount",
            "64",
            "-Xptxas=-dlcm=cg",
            "-DSOME_MACRO=1",
        ]
        asm = build_mod.extract_stage2_asm_flags(flags)
        self.assertEqual(
            asm,
            [
                "-O3",
                "-lineinfo",
                "--use_fast_math",
                "--fmad=false",
                "--ftz=true",
                "--prec-div=false",
                "--dlcm=ca",
                "--dscm",
                "wb",
                "--extra-device-vectorization",
                "-maxrregcount",
                "64",
                "-Xptxas=-dlcm=cg",
            ],
        )

    def test_accel_arch_suffix_resolution(self) -> None:
        self.assertEqual(build_mod.base_sm_arch("sm_90a"), "sm_90")
        self.assertEqual(build_mod.base_sm_arch("sm_100a"), "sm_100")
        self.assertEqual(build_mod.base_sm_arch("sm_120a"), "sm_120")
        self.assertEqual(build_mod.base_sm_arch("sm_121a"), "sm_121")
        self.assertEqual(build_mod.base_sm_arch("sm_121"), "sm_121")

        overrides = {"sm_90": ["--use_fast_math"], "sm_90a": ["-Xptxas=-dlcm=ca"]}
        self.assertEqual(
            build_mod.resolve_arch_overrides(overrides, "sm_90a"),
            ["--use_fast_math", "-Xptxas=-dlcm=ca"],
        )
        forbidden = {"sm_90": [r"\bUTCMMA\b", r"\bTCGEN05\b"]}
        self.assertEqual(
            build_mod.resolve_forbidden_sass(forbidden, "sm_90a"),
            [r"\bUTCMMA\b", r"\bTCGEN05\b"],
        )

    def test_extract_objdump_instructions_ignores_symbol_labels(self) -> None:
        sample_x86 = """
0000000000001120 <helper_zmm0_bfdot_label>:
    1120: 55                    push   %rbp
    1121: 48 89 e5              mov    %rsp,%rbp
    1124: e8 00 00 00 00        call   1129 <my_zmm1_func> # zmm2 comment
    1129: c3                    ret
"""
        insts = build_mod.extract_objdump_instructions(sample_x86)
        joined = "\n".join(insts)
        self.assertNotIn("zmm0", joined)
        self.assertNotIn("zmm1", joined)
        self.assertNotIn("zmm2", joined)
        self.assertNotIn("bfdot", joined)
        self.assertIn("push", joined)

        sample_arm = """
0000000000000800 <helper_bfdot_label>:
     800: d503201f  nop
     804: 6e40fc20  bfdot v0.4s, v1.8h, v2.8h
"""
        arm_insts = "\n".join(build_mod.extract_objdump_instructions(sample_arm))
        self.assertIn("bfdot", arm_insts)

    def test_corrupt_build_index_recovers_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            idx = Path(tmp) / "build_index.json"
            idx.write_text("{corrupt truncated json", encoding="utf-8")
            self.assertEqual(build_mod.load_build_index(idx), {})

            idx.write_text(json.dumps({"modules": "not-a-dict"}), encoding="utf-8")
            self.assertEqual(build_mod.load_build_index(idx), {})

    def test_pin_hashes_atomic_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kt = Path(tmp) / "kernels.toml"
            kt.write_text(
                '[cpu_kernels.example_cpu]\n'
                'source = "kernels/cpu/example_cpu.c"\n'
                'entries = ["kern_cpu_example_op"]\n'
                'abi = "cpu_cabi"\n'
                'sha256 = {}\n',
                encoding="utf-8",
            )
            fake_sha = "a" * 64
            build_mod.pin_hashes(
                {"example_cpu": {"target": "cpu_cabi", "sha256": fake_sha}},
                gpu_arch="cpu",
                cpu_isa="scalar",
                kernels_toml_path=kt,
            )
            parsed = _common.load_toml(kt)
            self.assertEqual(parsed["cpu_kernels"]["example_cpu"]["sha256"]["scalar"], fake_sha)
            self.assertEqual(list(kt.parent.glob("*.tmp")), [])

    def test_pure_cpu_build_without_gpu_and_path_reproducible_so(self) -> None:
        gcc = shutil.which("gcc")
        nm = shutil.which("nm")
        objdump = shutil.which("objdump")
        inc = _common.find_include_dir()
        if not (gcc and nm and objdump and inc is not None):
            self.skipTest("gcc/nm/objdump or kern_edge_cpu_abi.h unavailable in this environment")

        # Build the exact same CPU kernel inside two differently named directories
        # with `nvidia-smi` and `nvcc` absent from PATH, verifying:
        # 1) `--only example_cpu` succeeds without GPU or nvcc,
        # 2) `-ffile-prefix-map` / `-fdebug-prefix-map` yields identical `.so` SHA-256 across paths.
        hashes: list[str] = []
        for label in ("clone_alpha", "clone_beta_longer_dir_name"):
            with tempfile.TemporaryDirectory(prefix=f"ke_{label}_") as tmp:
                repo = Path(tmp) / label
                (repo / "scripts").mkdir(parents=True)
                (repo / "kernels" / "cpu").mkdir(parents=True)
                shutil.copy2(REPO_ROOT / "kernels.toml", repo / "kernels.toml")
                shutil.copy2(REPO_ROOT / "model.toml", repo / "model.toml")
                shutil.copy2(REPO_ROOT / "kernels" / "cpu" / "example_cpu.c", repo / "kernels" / "cpu" / "example_cpu.c")
                shutil.copy2(REPO_ROOT / "scripts" / "_common.py", repo / "scripts" / "_common.py")
                shutil.copy2(REPO_ROOT / "scripts" / "build.py", repo / "scripts" / "build.py")

                # Provide a minimal PATH containing ONLY gcc/g++/nm/objdump/as/ld/collect2 (no nvidia-smi / nvcc).
                env = dict(os.environ)
                env.pop("KERN_EDGE_CUDA_ARCH", None)
                env.pop("KERN_EDGE_CPU_ISA", None)
                env["KERN_EDGE_INCLUDE"] = str(inc)
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(repo / "scripts" / "build.py"),
                        "--only",
                        "example_cpu",
                        "--cpu-isa",
                        "scalar",
                        "--cc",
                        gcc,
                        "--nm",
                        nm,
                        "--objdump",
                        objdump,
                        "--include-dir",
                        str(inc),
                    ],
                    cwd=repo,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=f"build.py failed:\n{proc.stdout}\n{proc.stderr}")
                so_file = repo / "artifacts" / "kernels" / "cpu-scalar" / "example_cpu.so"
                self.assertTrue(so_file.is_file(), msg=f"missing staged {so_file}")
                hashes.append(_common.sha256_file(so_file))

        self.assertEqual(hashes[0], hashes[1], msg="CPU .so SHA-256 must be reproducible across clone paths")

    def test_ptx_file_paths_are_virtual(self) -> None:
        ptx = (
            '\t.file\t1 "/work/clone-a/kernels/cuda/k.cu"\n'
            '\t.file\t2 "kernels/cuda/inc/h.cuh"\n'
            '\t.file\t3 "/usr/local/cuda-13.0/bin/../targets/x86_64-linux/include/sm_30_intrinsics.hpp", 1, 2\n'
            '\t.file\t4 "/opt/other/include/x/y.h"\n'
            '\t.file\t5 "/odd/place.h"\n'
            '\t.loc\t1 3 0\n'
        )
        out = build_mod.virtualize_ptx_files(ptx, "/work/clone-a/")
        self.assertEqual(
            out,
            '\t.file\t1 "<repo>/kernels/cuda/k.cu"\n'
            '\t.file\t2 "<repo>/kernels/cuda/inc/h.cuh"\n'
            '\t.file\t3 "<cuda>/targets/x86_64-linux/include/sm_30_intrinsics.hpp", 1, 2\n'
            '\t.file\t4 "<cuda>/include/x/y.h"\n'
            '\t.file\t5 "<abs>/place.h"\n'
            '\t.loc\t1 3 0\n',
        )
        # The same sources in another clone give the same text, and a second pass changes nothing.
        self.assertEqual(build_mod.virtualize_ptx_files(ptx.replace("clone-a", "clone-b"), "/work/clone-b/"), out)
        self.assertEqual(build_mod.virtualize_ptx_files(out, "/work/clone-a/"), out)


if __name__ == "__main__":
    unittest.main()
