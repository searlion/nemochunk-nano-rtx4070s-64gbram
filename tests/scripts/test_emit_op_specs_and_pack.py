"""Pure-CPU unit tests for scripts/emit_op_specs.py and scripts/pack.py."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import emit_op_specs  # noqa: E402
import pack as pack_mod  # noqa: E402


class TestEmitOpSpecsAndPack(unittest.TestCase):
    def test_emit_op_specs_handles_list_tokens_list_context_memop_zero_launch_and_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            wl = tdir / "workload.toml"
            wl.write_text(
                '[[scenarios]]\n'
                'name = "prefill_chunked"\n'
                'phase = "prefill"\n'
                'rows = 128\n'
                'seqs = 1\n'
                'context = 128\n'
                'weight = 1.0\n\n'
                '[[scenarios]]\n'
                'name = "spec_tokens_list"\n'
                'phase = "spec_decode"\n'
                'tokens = [10, 20, 30, 40]\n'
                'seqs = 1\n'
                'context = [512, 1024]\n'
                'weight = 1.0\n',
                encoding="utf-8",
            )
            out_path = tdir / "op_specs.json"
            emit_op_specs.main(["--profile", "default", "--workload", str(wl), "--out", str(out_path)])
            doc = json.loads(out_path.read_text(encoding="utf-8"))

            self.assertEqual(doc["ops"]["wait_cpu_done"]["launches_per_call"], 0)
            # This package steps one token at a time (max_tokens=1) through 40 blocks, so
            # rows=128 splits into 128 chunks. emit_op_specs.py still models the template's
            # starter op set; only its chunk arithmetic is checked here.
            pf_sc = doc["scenarios"]["prefill_chunked"]
            self.assertEqual(pf_sc["chunks"], 128)
            pf_ops = doc["by_scenario"]["prefill_chunked"]
            self.assertEqual(pf_ops["wait_cpu_done"]["launches_per_call"], 0)
            self.assertEqual(pf_ops["embed_step"]["calls"], 128)
            self.assertEqual(pf_ops["publish_layer"]["calls"], 40 * 128)
            # GPU launches exclude wait_cpu_done: embed + copy once per chunk, publish/shared/combine per layer.
            self.assertEqual(pf_sc["launches"], 2 * 128 + 3 * 40 * 128)

            sp_sc = doc["scenarios"]["spec_tokens_list"]
            self.assertEqual(sp_sc["vars"]["context"], 1024)
            self.assertEqual(sp_sc["vars"]["rows"], 1)

    def test_emit_op_specs_reads_0abe519_per_scenario_vmm_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            single_bench = tdir / "bench_single.json"
            single_bench.write_text(
                json.dumps(
                    {
                        "scenarios": [
                            {
                                "name": "decode_ctx4k",
                                "rows": 1,
                                "seqs": 1,
                                "chunks": 1,
                                "context": 4096,
                                "vmm_kv_mib": 128.5,
                                "vmm_expert_mib": 4096.0,
                                "offload_frac_q16": 49152,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            out_single = tdir / "specs_single.json"
            emit_op_specs.main(["--bench", str(single_bench), "--out", str(out_single)])
            sdoc = json.loads(out_single.read_text(encoding="utf-8"))
            sc = sdoc["scenarios"]["decode_ctx4k"]
            self.assertEqual(sc["vmm_kv_mib"], 128.5)
            self.assertEqual(sc["vmm_expert_mib"], 4096.0)
            self.assertEqual(sc["offload_frac_q16"], 49152)

            abba_bench = tdir / "bench_abba.json"
            abba_bench.write_text(
                json.dumps(
                    {
                        "mode": "abba_compare",
                        "scenarios": [
                            {
                                "name": "prefill_chunk",
                                "rows": 64,
                                "seqs": 1,
                                "chunks": 2,
                                "context": [64],
                                "ref_vmm_kv_mib": 64.0,
                                "cand_vmm_kv_mib": 96.0,
                                "ref_vmm_expert_mib": 2048.0,
                                "cand_vmm_expert_mib": 2016.0,
                                "ref_offload_frac_q16": 32768,
                                "cand_offload_frac_q16": 40960,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            out_abba = tdir / "specs_abba.json"
            emit_op_specs.main(["--bench", str(abba_bench), "--out", str(out_abba)])
            adoc = json.loads(out_abba.read_text(encoding="utf-8"))
            asc = adoc["scenarios"]["prefill_chunk"]
            self.assertEqual(asc["vmm_kv_mib"], 96.0)
            self.assertEqual(asc["ref_vmm_kv_mib"], 64.0)
            self.assertEqual(asc["cand_vmm_expert_mib"], 2016.0)
            self.assertEqual(asc["cand_offload_frac_q16"], 40960)

    def test_pack_default_kew_out_dir_avoids_collisions_and_formats_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            mpath = base / "model.toml"
            mpath.write_text('[model]\nname = "demo-model"\n', encoding="utf-8")
            cpath = base / "kern-edge.toml"
            cpath.write_text('default_target = "uva"\n', encoding="utf-8")

            out1 = pack_mod.default_kew_out_dir(base / "nvme", config_path=cpath, model_toml_path=mpath)
            out2 = pack_mod.default_kew_out_dir(
                base / "nvme", config_path=cpath, target_name="dma", model_toml_path=mpath
            )
            self.assertEqual(out1.name, "demo-model-uva.kew")
            self.assertEqual(out2.name, "demo-model-dma.kew")
            self.assertNotEqual(out1, out2)

            # Non-zero pack exit produces clean SystemExit rather than raw CalledProcessError.
            fake_bin = base / "fake-kern-edge"
            fake_bin.write_text("#!/bin/sh\nexit 2\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            with self.assertRaises(SystemExit) as ctx:
                pack_mod.main(["--kern-edge-bin", str(fake_bin), "--out", str(base / "x.kew"), "--skip-verify"])
            self.assertIn("exit code 2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
