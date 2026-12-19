"""Pure-CPU unit tests for scripts/check.py."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import _common  # noqa: E402
import check as check_mod  # noqa: E402


class TestCheckScript(unittest.TestCase):
    def test_repo_configs_validate_cleanly(self) -> None:
        errors: list[str] = []
        mcfg = _common.load_toml(REPO_ROOT / "model.toml")
        pcfg = _common.load_toml(REPO_ROOT / "precision.toml")
        check_mod.validate_model_config(mcfg, errors)
        check_mod.validate_precision(pcfg, errors)
        check_mod.validate_workloads(errors, model_cfg=mcfg)
        check_mod.validate_example_config(errors)
        self.assertEqual(errors, [])

    def test_example_config_accepts_preserve_expert_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "kern-edge.toml.example").write_text(
                "gpu = 0\n"
                "preserve_expert_cache = false\n"
                "[defaults]\n"
                "preserve_expert_cache = false\n"
                "[targets.default]\n"
                'manifest = "artifacts/manifests/sm_89-avx512/default.json"\n'
                "preserve_expert_cache = true\n",
                encoding="utf-8",
            )
            errors: list[str] = []
            check_mod.validate_example_config(errors, root=root)
            self.assertEqual(errors, [])

            # Non-boolean `preserve_expert_cache` must fail closed.
            (root / "kern-edge.toml.example").write_text(
                'gpu = 0\npreserve_expert_cache = "true"\n',
                encoding="utf-8",
            )
            bad_errors: list[str] = []
            check_mod.validate_example_config(bad_errors, root=root)
            self.assertTrue(any("preserve_expert_cache" in e and "boolean" in e for e in bad_errors), msg=bad_errors)

    def test_workload_accepts_list_tokens_prompt_and_synthetic_spec(self) -> None:
        doc = {
            "scenarios": [
                {
                    "name": "spec_tokens_list",
                    "phase": "spec_decode",
                    "tokens": [1, 2, 3, 4],
                    "seqs": 1,
                    "context": 128,
                    "weight": 1.0,
                },
                {
                    "name": "spec_prompt",
                    "phase": "spec_decode",
                    "prompt": "Hello world",
                    "seqs": 1,
                    "context": 256,
                    "weight": 1.0,
                },
                {
                    "name": "spec_synth",
                    "phase": "spec_decode",
                    "rows": 4,
                    "seqs": 1,
                    "context": 4096,
                    "weight": 2.0,
                    "synthetic_verify": True,
                },
            ]
        }
        errors: list[str] = []
        check_mod.validate_workload_doc(doc, "workloads/serve_spec.toml", errors)
        self.assertEqual(errors, [])

    def test_workload_rejects_unflagged_spec_decode(self) -> None:
        doc = {
            "scenarios": [
                {
                    "name": "spec_bad",
                    "phase": "spec_decode",
                    "rows": 4,
                    "seqs": 1,
                    "context": 1024,
                    "weight": 1.0,
                }
            ]
        }
        errors: list[str] = []
        check_mod.validate_workload_doc(doc, "workloads/serve_spec.toml", errors)
        self.assertTrue(any("synthetic_verify" in e for e in errors), msg=errors)

        # CLI opt-in allows it.
        errors_opt: list[str] = []
        check_mod.validate_workload_doc(doc, "workloads/serve_spec.toml", errors_opt, allow_synthetic_spec=True)
        self.assertEqual(errors_opt, [])

    def test_workload_rejects_non_monotonic_kv_duplicate_unknown_key_and_decode_rows_gt1(self) -> None:
        doc = {
            "scenarios": [
                {
                    "name": "dup",
                    "phase": "decode",
                    "rows": 1,
                    "seqs": 1,
                    "context": 4096,
                    "weight": 1.0,
                },
                {
                    "name": "dup",
                    "phase": "decode",
                    "rows": 2,
                    "seqs": 2,
                    "context": 1024,
                    "ctx": 1024,
                    "weight": 1.0,
                },
            ]
        }
        errors: list[str] = []
        check_mod.validate_workload_doc(doc, "workloads/serve.toml", errors)
        joined = "\n".join(errors)
        self.assertIn("duplicate scenario name", joined)
        self.assertIn("unknown key", joined)
        self.assertIn("rows = 2 > 1", joined)
        self.assertIn("non-monotonic total KV", joined)

    def test_workload_rejects_starter_shape_drift_when_serve_max_context_ge_16k(self) -> None:
        doc = {
            "scenarios": [
                {
                    "name": "decode_ctx4k",
                    "phase": "decode",
                    "rows": 1,
                    "seqs": 1,
                    "context": 4096,
                    "weight": 10.0,
                }
            ]
        }
        errors: list[str] = []
        check_mod.validate_workload_doc(doc, "workloads/serve.toml", errors, serve_max_context=32768)
        self.assertTrue(any("starter-shape drift" in e for e in errors), msg=errors)

    def test_precision_rejects_fp8_e4m3_and_accepts_edge1_dtypes(self) -> None:
        good = _common.load_toml(REPO_ROOT / "precision.toml")
        errs_good: list[str] = []
        check_mod.validate_precision(good, errs_good)
        self.assertEqual(errs_good, [])

        bad = _common.load_toml(REPO_ROOT / "precision.toml")
        bad["kv_cache"]["storage"] = "fp8_e4m3"
        errs_bad: list[str] = []
        check_mod.validate_precision(bad, errs_bad)
        self.assertTrue(any("fp8_e4m3" in e and "fp8e4m3" in e for e in errs_bad), msg=errs_bad)

    def test_artifact_pins_default_enforced_vs_skip_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            art = root / "artifacts" / "kernels" / "sm_120-avx512" / "example_cpu.so"
            art.parent.mkdir(parents=True)
            art.write_bytes(b"modified-binary")
            kcfg = {
                "cuda_kernels": {},
                "cpu_kernels": {
                    "example_cpu": {
                        "source": "kernels/cpu/example_cpu.c",
                        "sha256": {"avx512": "0" * 64},
                    }
                },
            }
            errors: list[str] = []
            check_mod.validate_compiled_artifact_pins(kcfg, errors, root=root)
            self.assertEqual(len(errors), 1)
            self.assertIn("SHA-256 mismatch", errors[0])

    def test_model_config_validates_targets_including_sm_121(self) -> None:
        mcfg = _common.load_toml(REPO_ROOT / "model.toml")
        self.assertIn("sm_121", mcfg["targets"]["supported_gpu_arches"])

        bad = _common.load_toml(REPO_ROOT / "model.toml")
        bad["targets"]["supported_gpu_arches"] = ["bad_arch"]
        bad["targets"]["supported_cpu_isas"] = ["not_an_isa"]
        errs: list[str] = []
        check_mod.validate_model_config(bad, errs)
        self.assertTrue(any("invalid SM arch" in e for e in errs))
        self.assertTrue(any("invalid CPU ISA" in e for e in errs))

    def test_repo_root_flag_validates_target_worktree_not_script_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "cand_repo"
            kernel_sources = sorted(
                str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / "kernels").rglob("*") if p.suffix in (".c", ".cu", ".h")
            )
            for rel in (
                ".clang-format",
                ".clang-tidy",
                "model.toml",
                "precision.toml",
                "kernels.toml",
                "kern-edge.toml.example",
                *kernel_sources,
                "workloads/serve.toml",
                "workloads/guard.toml",
                "scripts/gen.py",
            ):
                dst = cand / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(REPO_ROOT / rel, dst)

            inc_dir = check_mod.find_include_dir(REPO_ROOT)
            if inc_dir is None:
                inc_dir = Path(tmp) / "include"
                inc_dir.mkdir(parents=True, exist_ok=True)
                (inc_dir / "kern_edge_cpu_abi.h").write_text(
                    "#ifndef KERN_EDGE_CPU_ABI_H\n"
                    "#define KERN_EDGE_CPU_ABI_H\n"
                    "#include <stddef.h>\n"
                    "#include <stdint.h>\n"
                    "#define KERN_EDGE_CPU_ABI_VERSION 1u\n"
                    "typedef void (*kern_cpu_task_fn_t)(uint32_t, uint32_t, void*);\n"
                    "typedef struct KernCpuCtx {\n"
                    "    uint32_t abi_version; uint32_t struct_size; uint32_t num_workers;\n"
                    "    uint32_t numa_node; uint32_t num_numa_nodes; uint32_t flags;\n"
                    "    uint64_t step_id; uint64_t watch_value; void* pool_handle;\n"
                    "    const volatile uint32_t* cancel_flag; uint64_t reserved[2];\n"
                    "    void (*parallel_for)(void*, uint32_t, kern_cpu_task_fn_t, void*);\n"
                    "    void (*parallel_steal)(void*, uint32_t, kern_cpu_task_fn_t, void*);\n"
                    "    void* (*thread_scratch)(void*, uint32_t, size_t*);\n"
                    "    uint32_t (*worker_numa_node)(void*, uint32_t);\n"
                    "    void (*parallel_for_numa)(void*, uint32_t, uint32_t, kern_cpu_task_fn_t, void*);\n"
                    "} KernCpuCtx;\n"
                    "uint32_t kern_edge_cpu_abi_version(void);\n"
                    "#endif\n",
                    encoding="utf-8",
                )
            base_cmd = [
                sys.executable,
                "-B",
                str(REPO_ROOT / "scripts" / "check.py"),
                "--repo-root",
                str(cand),
                "--include-dir",
                str(inc_dir),
                "--strict-lint",
            ]

            # Clean candidate passes via baseline check.py --repo-root <cand>.
            ok_proc = subprocess.run(
                base_cmd,
                cwd=cand,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok_proc.returncode, 0, msg=f"{ok_proc.stdout}\n{ok_proc.stderr}")

            # 1) Broken Python syntax in candidate scripts/gen.py MUST fail even though baseline repo is clean.
            gen_file = cand / "scripts" / "gen.py"
            orig_gen = gen_file.read_text(encoding="utf-8")
            gen_file.write_text("def broken(:\n    pass\n", encoding="utf-8")
            bad_py = subprocess.run(
                base_cmd,
                cwd=cand,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad_py.returncode, 0)
            self.assertIn("python syntax error", bad_py.stderr)
            gen_file.write_text(orig_gen, encoding="utf-8")

            # 2) Unformatted C in candidate kernels/cpu/example_cpu.c MUST fail clang-format via --repo-root.
            if shutil.which("clang-format"):
                c_file = cand / "kernels" / "cpu" / "example_cpu.c"
                c_file.write_text(
                    c_file.read_text(encoding="utf-8") + "\nstatic int   bad_fmt(  int   x ){return   x+1;}\n",
                    encoding="utf-8",
                )
                bad_fmt = subprocess.run(
                    base_cmd,
                    cwd=cand,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(bad_fmt.returncode, 0)
                self.assertIn("clang-format failed", bad_fmt.stderr)


if __name__ == "__main__":
    unittest.main()
