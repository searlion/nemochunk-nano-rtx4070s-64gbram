"""Pure-CPU unit tests for scripts/gen.py."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import _common  # noqa: E402
import check as check_mod  # noqa: E402
import gen as gen_mod  # noqa: E402


class TestGenScript(unittest.TestCase):
    def test_manifest_builder_set_chat_extended_kwargs(self) -> None:
        mb = gen_mod.ManifestBuilder("demo")
        mb.set_chat(
            tool_parser="xml_function",
            reasoning_parser="think_tags",
            tool_call_end_token="</tool_call>",
            reasoning_open="<think>",
            reasoning_close="</think>",
            tool_open="<tool_call>",
            tool_close="</tool_call>",
            media_placeholder_token="<image>",
        )
        chat = mb.build()["chat"]
        self.assertEqual(chat["tool_parser"], "xml_function")
        self.assertEqual(chat["reasoning_parser"], "think_tags")
        self.assertEqual(chat["tool_call_end_token"], "</tool_call>")
        self.assertEqual(chat["reasoning_open"], "<think>")
        self.assertEqual(chat["reasoning_close"], "</think>")
        self.assertEqual(chat["tool_open"], "<tool_call>")
        self.assertEqual(chat["tool_close"], "</tool_call>")
        self.assertEqual(chat["media_placeholder_token"], "<image>")

        mb2 = gen_mod.ManifestBuilder("minimal")
        mb2.set_chat()
        self.assertEqual(mb2.build()["chat"], {"tool_parser": "none", "reasoning_parser": "none"})

    def test_write_workloads_matrix_8k_to_1m(self) -> None:
        contexts = (8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)
        for ctx in contexts:
            for max_seqs in (1, 2, 4):
                for spec_tokens in (0, 4, 8):
                    model_cfg = {
                        "model": {"name": "demo-model"},
                        "geometry": {
                            "num_layers": 16,
                            "dim": 2048,
                            "max_tokens": 1024,
                            "native_max_context": ctx,
                            "serve_max_context": ctx,
                            "max_seqs": max_seqs,
                            "kv_page_tokens": 16,
                            "kv_initial_tokens": min(32768, ctx),
                            "spec_tokens": spec_tokens,
                        },
                        "profiles": {
                            "default": {
                                "workload": "workloads/serve.toml",
                                "guard": "workloads/guard.toml",
                            }
                        },
                    }
                    docs = gen_mod.generate_workloads_for_model(model_cfg, "default")
                    self.assertIn("workloads/serve.toml", docs)
                    self.assertIn("workloads/guard.toml", docs)

                    serve_doc = _common.tomllib.loads(docs["workloads/serve.toml"])
                    guard_doc = _common.tomllib.loads(docs["workloads/guard.toml"])

                    # Both pass check.py workload validation with zero errors.
                    errs: list[str] = []
                    check_mod.validate_workload_doc(serve_doc, "workloads/serve.toml", errs, serve_max_context=ctx)
                    check_mod.validate_workload_doc(guard_doc, "workloads/guard.toml", errs, serve_max_context=ctx)
                    self.assertEqual(
                        errs,
                        [],
                        msg=f"validation failed for ctx={ctx} max_seqs={max_seqs} spec={spec_tokens}: {errs}",
                    )

                    scenarios = serve_doc["scenarios"]
                    # Strictly 10.0-normalized weights.
                    total_w = sum(float(s["weight"]) for s in scenarios)
                    self.assertAlmostEqual(total_w, 10.0, places=5)

                    # 80/20 split when max_seqs >= 2; 100% BS=1 when max_seqs == 1.
                    b_gt1_w = sum(float(s["weight"]) for s in scenarios if int(s["seqs"]) > 1)
                    if max_seqs >= 2:
                        self.assertAlmostEqual(b_gt1_w, 2.0, places=5)
                    else:
                        self.assertAlmostEqual(b_gt1_w, 0.0, places=5)

                    # Multi-chunk cold prefill rows == min(4096, serve_max_context), NOT capped by max_tokens=1024.
                    prefills = [s for s in scenarios if s["phase"] == "prefill"]
                    self.assertTrue(any(s["rows"] == min(4096, ctx) and s["context"] == min(4096, ctx) for s in prefills))
                    if ctx > 4096:
                        self.assertTrue(any(s["rows"] == min(4096, ctx) and s["context"] > s["rows"] for s in prefills))

                    # `max_context` ceiling decode/spec_decode weight capped at <= 0.5 (5%).
                    ceil_decode_w = sum(
                        float(s["weight"])
                        for s in scenarios
                        if s["phase"] in {"decode", "spec_decode"} and int(s["seqs"]) == 1 and int(s["context"]) == ctx
                    )
                    self.assertLessEqual(ceil_decode_w, 0.5 + 1e-6)

                    # Mandatory raw M=1 decode floor inside speculative serve.toml.
                    if spec_tokens > 0:
                        self.assertTrue(
                            any(s["phase"] == "decode" and s["rows"] == 1 and s["seqs"] == 1 for s in scenarios)
                        )
                        self.assertTrue(
                            any(
                                s["phase"] == "spec_decode" and s["rows"] == spec_tokens and s.get("synthetic_verify") is True
                                for s in scenarios
                            )
                        )

                    # Guard must be strictly non-speculative and contain orthogonal B>1 short guard when max_seqs >= 2.
                    g_scenarios = guard_doc["scenarios"]
                    self.assertTrue(all(s["phase"] in {"prefill", "decode"} for s in g_scenarios))
                    if max_seqs >= 2:
                        b_hi = min(4, max_seqs)
                        b_guards = [s for s in g_scenarios if s["name"] == f"guard_decode_b{b_hi}_short"]
                        self.assertEqual(len(b_guards), 1)
                        self.assertLessEqual(
                            int(b_guards[0]["seqs"]) * int(b_guards[0]["context"]),
                            min(32768, ctx),
                        )

    def test_write_kern_edge_toml_preserves_default_and_refreshes_stale_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cfg_path = base / "kern-edge.toml"
            old_dir = base / "artifacts" / "manifests" / "sm_89-avx2"
            new_dir = base / "artifacts" / "manifests" / "sm_120-avx512"
            old_dir.mkdir(parents=True)
            new_dir.mkdir(parents=True)
            old_mf = old_dir / "uva.json"
            old_mf.write_text("{}", encoding="utf-8")
            new_mf = new_dir / "uva.json"
            new_mf.write_text("{}", encoding="utf-8")
            b0_mf = new_dir / "block0.json"
            b0_mf.write_text("{}", encoding="utf-8")
            kdir = base / "artifacts" / "kernels" / "sm_120-avx512"
            kdir.mkdir(parents=True)

            # Seed existing config with default_target = "uva" and stale cross-arch reference.
            cfg_path.write_text(
                'default_target = "uva"\n'
                'gpu = 0\n\n'
                '[targets.uva]\n'
                f'manifest = "{old_mf}"\n'
                f'reference = "{old_mf}"\n',
                encoding="utf-8",
            )

            # Re-writing block0 WITHOUT --set-default must preserve default_target = "uva".
            gen_mod.write_kern_edge_toml(
                manifest_out=b0_mf,
                kernels_dir=kdir,
                profile_name="block0",
                profile_cfg={"workload": "workloads/guard.toml"},
                machine_path=None,
                checkpoint=None,
                cfg_path=cfg_path,
                gpu=1,
                set_default=False,
            )
            doc = _common.load_toml(cfg_path)
            self.assertEqual(doc["default_target"], "uva")
            self.assertEqual(doc["gpu"], 1)
            self.assertEqual(doc["targets"]["block0"]["gpu"], 1)

            # Re-writing uva on new target triple refreshes stale cross-arch `reference`.
            gen_mod.write_kern_edge_toml(
                manifest_out=new_mf,
                kernels_dir=kdir,
                profile_name="uva",
                profile_cfg={"workload": "workloads/serve.toml"},
                machine_path=None,
                checkpoint=None,
                cfg_path=cfg_path,
                set_default=False,
            )
            doc2 = _common.load_toml(cfg_path)
            self.assertEqual(doc2["targets"]["uva"]["manifest"], "artifacts/manifests/sm_120-avx512/uva.json")
            self.assertEqual(doc2["targets"]["uva"]["reference"], "artifacts/manifests/sm_120-avx512/uva.json")

            # Explicit --set-default updates default_target.
            gen_mod.write_kern_edge_toml(
                manifest_out=b0_mf,
                kernels_dir=kdir,
                profile_name="block0",
                profile_cfg={"workload": "workloads/guard.toml"},
                machine_path=None,
                checkpoint=None,
                cfg_path=cfg_path,
                set_default=True,
            )
            doc3 = _common.load_toml(cfg_path)
            self.assertEqual(doc3["default_target"], "block0")

            # Brand-new kern-edge.toml initializes `default_target` even without `--set-default`.
            fresh_cfg = base / "fresh-kern-edge.toml"
            gen_mod.write_kern_edge_toml(
                manifest_out=b0_mf,
                kernels_dir=kdir,
                profile_name="block0",
                profile_cfg={"workload": "workloads/guard.toml"},
                machine_path=None,
                checkpoint=None,
                cfg_path=fresh_cfg,
                set_default=False,
            )
            fresh_doc = _common.load_toml(fresh_cfg)
            self.assertEqual(fresh_doc["default_target"], "block0")

            # Subsequent write without `--set-default` preserves existing `default_target`,
            # while `--set-default` updates it cleanly (Phase 3 block0 -> Phase 4 uva).
            gen_mod.write_kern_edge_toml(
                manifest_out=new_mf,
                kernels_dir=kdir,
                profile_name="uva",
                profile_cfg={"workload": "workloads/serve.toml"},
                machine_path=None,
                checkpoint=None,
                cfg_path=fresh_cfg,
                set_default=False,
            )
            self.assertEqual(_common.load_toml(fresh_cfg)["default_target"], "block0")
            gen_mod.write_kern_edge_toml(
                manifest_out=new_mf,
                kernels_dir=kdir,
                profile_name="uva",
                profile_cfg={"workload": "workloads/serve.toml"},
                machine_path=None,
                checkpoint=None,
                cfg_path=fresh_cfg,
                set_default=True,
            )
            self.assertEqual(_common.load_toml(fresh_cfg)["default_target"], "uva")

            # Legacy config with `[targets.default]` and no explicit `default_target` does not get clobbered by block0.
            legacy_cfg = base / "legacy-kern-edge.toml"
            legacy_cfg.write_text(
                'gpu = 0\n\n[targets.default]\nmanifest = "artifacts/manifests/sm_120-avx512/default.json"\n',
                encoding="utf-8",
            )
            gen_mod.write_kern_edge_toml(
                manifest_out=b0_mf,
                kernels_dir=kdir,
                profile_name="block0",
                profile_cfg={"workload": "workloads/guard.toml"},
                machine_path=None,
                checkpoint=None,
                cfg_path=legacy_cfg,
                set_default=False,
            )
            self.assertNotIn("default_target", _common.load_toml(legacy_cfg))

    def test_validate_build_index_rejects_mismatched_triple(self) -> None:
        idx = {
            "gpu_arch": "sm_89",
            "cpu_isa": "avx2",
            "target_triple": "sm_89-avx2",
            "profile": "uva",
        }
        gen_mod.validate_build_index(
            idx,
            gpu_arch="sm_89",
            cpu_isa="avx2",
            target_triple="sm_89-avx2",
            profile_name="uva",
            index_path=Path("build_index.json"),
        )
        with self.assertRaises(SystemExit):
            gen_mod.validate_build_index(
                idx,
                gpu_arch="sm_120",
                cpu_isa="avx512",
                target_triple="sm_120-avx512",
                profile_name="uva",
                index_path=Path("build_index.json"),
            )
        with self.assertRaises(SystemExit):
            gen_mod.validate_build_index(
                idx,
                gpu_arch="sm_89",
                cpu_isa="avx2",
                target_triple="sm_89-avx2",
                profile_name="dma",
                index_path=Path("build_index.json"),
            )


if __name__ == "__main__":
    unittest.main()
