"""Pure-CPU unit tests for tests/e2e/run_eval.py."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import urllib.error

REPO_ROOT = Path(__file__).resolve().parents[2]
E2E_DIR = REPO_ROOT / "tests" / "e2e"
if str(E2E_DIR) not in sys.path:
    sys.path.insert(0, str(E2E_DIR))

import run_eval  # noqa: E402


class TestRunEval(unittest.TestCase):
    def test_unclosed_think_does_not_misgrade_scratchpad(self) -> None:
        # Unclosed <think> with empty prefix -> must return None (NOT grade intermediate "42").
        truncated = "<think>First we compute 20 + 22 = 42, then we need to double..."
        self.assertEqual(run_eval.strip_thinking(truncated), "")
        self.assertIsNone(run_eval.extract_predicted_answer(truncated))

        # Non-empty prefix before an unclosed <think> is preserved.
        prefixed = "#### 99\n<think>extra truncated notes 123"
        self.assertEqual(run_eval.strip_thinking(prefixed), "#### 99")
        self.assertEqual(run_eval.extract_predicted_answer(prefixed), "99")

        # Properly closed <think> works as expected.
        closed = "<think>intermediate 17</think>\n#### 42"
        self.assertEqual(run_eval.extract_predicted_answer(closed), "42")

        # Custom reasoning delimiters.
        custom = "[thought]intermediate 7[/thought] final answer is 88"
        self.assertEqual(
            run_eval.extract_predicted_answer(custom, reasoning_open="[thought]", reasoning_close="[/thought]"),
            "88",
        )
        custom_unclosed = "[thought]intermediate 7..."
        self.assertIsNone(
            run_eval.extract_predicted_answer(
                custom_unclosed, reasoning_open="[thought]", reasoning_close="[/thought]"
            )
        )

    def test_resolve_dataset_files_excludes_train_and_finds_data_subdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            train_only = Path(tmp) / "train_only"
            train_only.mkdir()
            (train_only / "train-00000-of-00001.parquet").write_bytes(b"")
            with self.assertRaises(SystemExit) as ctx:
                run_eval.resolve_dataset_files(train_only)
            self.assertIn("train*", str(ctx.exception))

            hf_data = Path(tmp) / "hf_data"
            (hf_data / "data").mkdir(parents=True)
            (hf_data / "data" / "train-00000.jsonl").write_text("", encoding="utf-8")
            test_shard = hf_data / "data" / "test-00000.jsonl"
            test_shard.write_text("", encoding="utf-8")
            found = run_eval.resolve_dataset_files(hf_data)
            self.assertEqual(found, [test_shard])

    def test_resume_meta_provenance_guard_fails_closed_on_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_jsonl = Path(tmp) / "eval.jsonl"
            prov_a = {"mode": "batch", "dataset": "/a", "target": "uva", "model": "default"}
            prov_b = {"mode": "batch", "dataset": "/a", "target": "dma", "model": "default"}

            meta_path = run_eval.verify_or_write_resume_meta(out_jsonl, prov_a, resume=False)
            self.assertTrue(meta_path.is_file())
            out_jsonl.write_text('{"id": 0, "generated_text": "#### 42"}\n', encoding="utf-8")

            # Matching provenance succeeds.
            run_eval.verify_or_write_resume_meta(out_jsonl, prov_a, resume=True)

            # Mismatched target fails closed.
            with self.assertRaises(SystemExit) as ctx:
                run_eval.verify_or_write_resume_meta(out_jsonl, prov_b, resume=True)
            self.assertIn("provenance mismatch", str(ctx.exception))
            self.assertIn("target", str(ctx.exception))

            # Missing .meta.json on non-empty out_jsonl fails closed.
            meta_path.unlink()
            with self.assertRaises(SystemExit) as ctx2:
                run_eval.verify_or_write_resume_meta(out_jsonl, prov_a, resume=True)
            self.assertIn("no provenance sidecar", str(ctx2.exception))

    def test_post_json_retries_http_503_and_fails_immediately_on_400(self) -> None:
        class _FakeResp:
            def __init__(self, body: bytes) -> None:
                self._body = body

            def read(self) -> bytes:
                return self._body

            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *_a: object) -> None:
                return None

        calls = [0]
        sleeps: list[float] = []

        def _flaky_urlopen(_req: object, timeout: float = 10.0) -> _FakeResp:
            calls[0] += 1
            if calls[0] <= 2:
                raise urllib.error.HTTPError("http://x", 503, "Service Unavailable", {}, io.BytesIO(b""))
            return _FakeResp(b'{"ok": true}')

        with mock.patch.object(run_eval.urllib.request, "urlopen", side_effect=_flaky_urlopen):
            res = run_eval.post_json(
                "http://127.0.0.1:8000/v1/chat/completions",
                {"hello": "world"},
                {"Content-Type": "application/json"},
                timeout=5.0,
                max_retries=4,
                backoff_base=0.1,
                sleep_fn=sleeps.append,
            )
        self.assertEqual(res, {"ok": True})
        self.assertEqual(calls[0], 3)
        self.assertEqual(len(sleeps), 2)

        # HTTP 400 must NOT retry.
        bad_calls = [0]

        def _bad_urlopen(_req: object, timeout: float = 10.0) -> _FakeResp:
            bad_calls[0] += 1
            raise urllib.error.HTTPError("http://x", 400, "Bad Request", {}, io.BytesIO(b""))

        with mock.patch.object(run_eval.urllib.request, "urlopen", side_effect=_bad_urlopen):
            with self.assertRaises(urllib.error.HTTPError) as err_ctx:
                run_eval.post_json(
                    "http://127.0.0.1:8000/v1/chat/completions",
                    {},
                    {},
                    timeout=5.0,
                    max_retries=3,
                    sleep_fn=lambda _d: None,
                )
            err_ctx.exception.close()
        self.assertEqual(bad_calls[0], 1)

    def test_batch_mode_enforces_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            prompts = tdir / "prompts.jsonl"
            prompts.write_text('{"id": 0, "prompt": "hi"}\n', encoding="utf-8")
            slow_bin = tdir / "slow-kern-edge"
            slow_bin.write_text("#!/bin/sh\nsleep 10\n", encoding="utf-8")
            slow_bin.chmod(0o755)
            with self.assertRaises(SystemExit) as ctx:
                run_eval.main(
                    [
                        "--mode",
                        "batch",
                        "--prompts-jsonl",
                        str(prompts),
                        "--out",
                        str(tdir / "eval.json"),
                        "--kern-edge-bin",
                        str(slow_bin),
                        "--timeout",
                        "0.2",
                    ]
                )
            self.assertIn("timed out", str(ctx.exception))

    def test_generic_jsonl_mcq_exact_and_spec_metrics_aggregation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            mcq_ds = tdir / "mcq.jsonl"
            mcq_ds.write_text(
                json.dumps({"id": 0, "question": "2+2?", "choices": ["3", "4", "5"], "answer": 1})
                + "\n"
                + json.dumps({"id": 1, "question": "Capital?", "choices": ["X", "Y"], "answer": "A"})
                + "\n",
                encoding="utf-8",
            )
            items = run_eval.load_eval_dataset(mcq_ds, limit=0, template=run_eval.DEFAULT_MCQ_TEMPLATE, raw_question=False, task_type="mcq")
            self.assertEqual([it["gold"] for it in items], ["B", "A"])

            outs = [
                {
                    "id": 0,
                    "generated_text": "<think>2+2 is 4</think>\n#### B",
                    "decode_tokens": 100,
                    "decode_ms": 500.0,
                    "decode_tok_s": 200.0,
                    "speculative_rounds": 25,
                    "total_accepted_tokens": 100,
                    "mean_accept_len": 4.0,
                },
                {
                    "id": 1,
                    "generated_text": "The answer is A.",
                    "decode_tokens": 50,
                    "decode_ms": 500.0,
                    "decode_tok_s": 100.0,
                    "speculative_rounds": 10,
                    "total_accepted_tokens": 30,
                    "mean_accept_len": 3.0,
                },
            ]
            metrics = run_eval.grade_dataset_records(items, outs, task_type="mcq")
            self.assertEqual(metrics["correct"], 2)
            self.assertEqual(metrics["accuracy"], 1.0)
            # Token-weighted effective_tok_s = 150 / 1.0s = 150.0; round-weighted mean_accept_len = 130 / 35 = 3.714
            self.assertEqual(metrics["effective_tok_s"], 150.0)
            self.assertEqual(metrics["mean_accept_len"], 3.714)

            exact_ds = tdir / "exact.jsonl"
            exact_ds.write_text(
                json.dumps({"id": "q1", "prompt": "Say hello", "expected": "hello world"}) + "\n",
                encoding="utf-8",
            )
            ex_items = run_eval.load_eval_dataset(exact_ds, limit=0, template="{question}", raw_question=True, task_type="exact")
            ex_metrics = run_eval.grade_dataset_records(
                ex_items,
                [{"id": "q1", "generated_text": "<think>ok</think>  hello   world  ", "decode_tokens": 2}],
                task_type="exact",
            )
            self.assertEqual(ex_metrics["correct"], 1)


if __name__ == "__main__":
    unittest.main()
