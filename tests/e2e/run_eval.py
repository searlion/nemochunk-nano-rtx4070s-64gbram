#!/usr/bin/env python3
"""L2 end-to-end evaluation harness for kern-edge model packages.

Supports two execution modes and built-in progressive dataset grading (zero PyTorch):
  1. Offline batch (`--mode batch`):
     Invokes `kern-edge run --prompts-jsonl <INPUT> --out-jsonl <OUTPUT> [--resume]`
     for deterministic, crash-resumable dataset evaluation without HTTP overhead.
  2. Live HTTP server (`--mode server`):
     Queries a running `kern-edge serve` instance via OpenAI `/v1/chat/completions`,
     Anthropic `/v1/messages`, or optional `lm-eval` (`--lm-eval --tasks <list>`).

Built-in task types (`--task-type`):
  - `gsm8k`: numeric math grading (`####`, `\\boxed{}`, final-answer phrasing, fallback literal)
  - `mcq`:   multiple-choice option letter (`A`..`J`) grading
  - `exact`: normalized exact-match grading for generic JSONL datasets

Reports accuracy alongside speculative Layer-2 metrics (`mean_accept_len`, `effective_tok_s`)
and enforces `.meta.json` provenance validation on `--resume`.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Callable
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = str(ROOT / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _common import atomic_write_text, find_kern_edge_bin, sha256_file  # noqa: E402

DEFAULT_GSM8K_TEMPLATE = (
    "Solve the following math problem step by step. "
    "Put your final numeric answer after `#### ` on the last line.\n\n"
    "Question: {question}"
)

DEFAULT_MCQ_TEMPLATE = (
    "Answer the following multiple-choice question. "
    "Put the final option letter after `#### ` on the last line.\n\n"
    "Question: {question}"
)

_NUM_BODY = r"(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
_FRAC_RE = re.compile(
    rf"(-?)\\(?:d|t)?frac\s*\{{\s*(-?{_NUM_BODY})\s*\}}\s*\{{\s*(-?{_NUM_BODY})\s*\}}"
)
_FRAC_TOKEN = (
    rf"(?<![A-Za-z0-9_])-?\\(?:d|t)?frac\s*\{{\s*-?{_NUM_BODY}\s*\}}\s*\{{\s*-?{_NUM_BODY}\s*\}}"
)
_NUM_TOKEN = rf"(?<![A-Za-z0-9_])(?:-[ \t]*\\?[\$£€]|\\?[\$£€][ \t]*-?|-[ \t]*)?{_NUM_BODY}(?:/{_NUM_BODY})?"
_TOKEN_RE = re.compile(rf"(?:{_FRAC_TOKEN}|{_NUM_TOKEN})")

_PHRASE_VAL = rf"(?:{_FRAC_TOKEN}|(?:-[ \t]*\\?[\$£€]|\\?[\$£€][ \t]*-?|-[ \t]*)?{_NUM_BODY}(?:/{_NUM_BODY})?)"
_FINAL_PHRASE_RE = re.compile(
    rf"(?:(?:final\s+answer|the\s+answer\s+is)[ \t]*(?:is|=|:)?[ \t]*(?:\*\*|\*|`|\$)*({_PHRASE_VAL})(?![ \t]*\))"
    rf"|(?<![A-Za-z])answer[ \t]*(?:is|=|:)[ \t]*(?:\*\*|\*|`|\$)*({_PHRASE_VAL})(?![ \t]*\)|\.\s+[A-Za-z]))",
    re.IGNORECASE,
)

_MCQ_PHRASE_RE = re.compile(
    r"(?:final\s+answer|the\s+answer\s+is|(?<![A-Za-z])answer)[ \t]*(?:is|=|:)?[ \t]*(?:\*\*|\*|`|\(|\$)*([A-Ja-j])\b",
    re.IGNORECASE,
)

_TRAIN_SPLIT_RE = re.compile(r"^train(?:[_.-]|$)", re.IGNORECASE)
_RETRYABLE_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})


def canonical_id_key(val: Any) -> str:
    return json.dumps(val, sort_keys=True, separators=(",", ":"))


def strip_thinking(
    text: str,
    *,
    reasoning_open: str = "<think>",
    reasoning_close: str = "</think>",
) -> str:
    """Remove reasoning blocks before extracting final answers.

    When an opening delimiter appears without a matching closing delimiter (truncated
    generation), returns only the text preceding the opening tag (`""` if empty) so
    intermediate scratchpad text is never mis-graded as a final answer.
    """
    if not reasoning_open or not reasoning_close:
        return text.strip()
    open_pat = re.escape(reasoning_open)
    close_pat = re.escape(reasoning_close)

    cleaned = re.sub(rf"{open_pat}.*?{close_pat}", "", text, flags=re.IGNORECASE | re.DOTALL)
    # Handle chat templates that append the opening tag in the prompt so only close appears in output.
    close_matches = list(re.finditer(close_pat, cleaned, flags=re.IGNORECASE))
    if close_matches:
        cleaned = cleaned[close_matches[-1].end() :]
    # Truncated unclosed reasoning block: preserve only non-empty text before the tag, never the unclosed body.
    open_match = re.search(open_pat, cleaned, flags=re.IGNORECASE)
    if open_match:
        cleaned = cleaned[: open_match.start()]
    return cleaned.strip()


def extract_boxed_contents(text: str) -> list[str]:
    """Extract all `\\boxed{...}` payloads handling balanced nested braces."""
    results: list[str] = []
    idx = 0
    marker = "\\boxed{"
    while True:
        pos = text.find(marker, idx)
        if pos < 0:
            break
        start = pos + len(marker)
        depth = 1
        cur = start
        while cur < len(text) and depth > 0:
            ch = text[cur]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            cur += 1
        if depth == 0:
            results.append(text[start : cur - 1])
            idx = cur
        else:
            break
    return results


def parse_decimal(raw: str) -> Decimal | None:
    """Parse a normalized numeric token or simple fraction into a `Decimal`."""
    if not raw:
        return None
    s = raw.strip()
    frac_m = _FRAC_RE.search(s)
    if frac_m:
        sign = Decimal(-1) if frac_m.group(1) == "-" else Decimal(1)
        num = parse_decimal(frac_m.group(2))
        den = parse_decimal(frac_m.group(3))
        if num is not None and den is not None and den != 0:
            return (sign * num) / den
        return None
    s = s.replace("\\$", "").replace(",", "").replace("$", "").replace("£", "").replace("€", "").strip()
    s = re.sub(r"^-\s+", "-", s)
    s = s.rstrip(".,;:!?%")
    if len(s) > 128:
        return None
    if "/" in s:
        parts = s.split("/", 1)
        try:
            num = Decimal(parts[0].strip())
            den = Decimal(parts[1].strip())
            if den != 0:
                return num / den
        except (InvalidOperation, ValueError):
            return None
        return None
    try:
        val = Decimal(s)
        return val if val.is_finite() else None
    except (InvalidOperation, ValueError):
        return None


def format_decimal(val: Decimal) -> str | None:
    if not val.is_finite():
        return None
    try:
        norm = val.normalize()
        if norm == norm.to_integral_value():
            return str(int(norm))
        return format(norm, "f").rstrip("0").rstrip(".")
    except (InvalidOperation, ValueError, OverflowError):
        return None


def extract_number_from_fragment(fragment: str, *, take_first: bool) -> str | None:
    frag = fragment.strip()
    matches = _TOKEN_RE.findall(frag)
    if not matches:
        return None
    ordered = matches if take_first else list(reversed(matches))
    for candidate in ordered:
        val = parse_decimal(candidate)
        if val is not None:
            formatted = format_decimal(val)
            if formatted is not None:
                return formatted
    return None


def _looks_like_gsm8k_hash_answer(fragment: str) -> bool:
    """Return True if a `#### ...` payload looks like a numeric GSM8K answer rather than a Markdown heading."""
    frag = fragment.strip()
    if not frag:
        return False
    frag = re.sub(r"^(?:\*\*|\*|`)+", "", frag).strip()
    if not frag:
        return False
    if re.match(r"^[A-Za-z]", frag) or re.match(r"^\d+[.)]\s+[A-Za-z]", frag):
        return False
    return True


def extract_gold_answer(raw: Any, *, task_type: str = "gsm8k") -> str | None:
    """Extract canonical ground truth for `gsm8k`, `mcq`, or `exact` datasets."""
    if raw is None:
        return None
    if task_type == "mcq":
        if isinstance(raw, int) and not isinstance(raw, bool) and 0 <= raw < 10:
            return chr(ord("A") + raw)
        text = str(raw).strip()
        if not text:
            return None
        if text.isdigit() and 0 <= int(text) < 10:
            return chr(ord("A") + int(text))
        m = re.match(r"^\(?([A-Ja-j])\)?(?:[.)]|\s|$)", text)
        return m.group(1).upper() if m else None
    if task_type == "exact":
        text = " ".join(str(raw).strip().split())
        return text if text else None

    text = str(raw).strip()
    if not text:
        return None
    hashes = re.findall(r"(?<!#)####(?!#)[ \t]*([^\n]+)", text)
    for frag in reversed(hashes):
        if _looks_like_gsm8k_hash_answer(frag):
            ans = extract_number_from_fragment(frag, take_first=True)
            if ans is not None:
                return ans
    return extract_number_from_fragment(text, take_first=False)


def extract_predicted_answer(
    text: str,
    *,
    task_type: str = "gsm8k",
    reasoning_open: str = "<think>",
    reasoning_close: str = "</think>",
) -> str | None:
    """Extract canonical prediction from model output for `gsm8k`, `mcq`, or `exact`."""
    cleaned = strip_thinking(text, reasoning_open=reasoning_open, reasoning_close=reasoning_close)
    if not cleaned:
        return None

    if task_type == "exact":
        hashes = re.findall(r"(?<!#)####(?!#)[ \t]*([^\n]+)", cleaned)
        if hashes:
            ans = " ".join(hashes[-1].strip().split())
            if ans:
                return ans
        return " ".join(cleaned.strip().split()) or None

    if task_type == "mcq":
        hashes = re.findall(r"(?<!#)####(?!#)[ \t]*([^\n]+)", cleaned)
        for frag in reversed(hashes):
            m = re.search(r"\b([A-Ja-j])\b", frag)
            if m:
                return m.group(1).upper()
        boxed = extract_boxed_contents(cleaned)
        if boxed:
            m = re.search(r"\b([A-Ja-j])\b", boxed[-1])
            if m:
                return m.group(1).upper()
        phrases = [m.group(1) for m in _MCQ_PHRASE_RE.finditer(cleaned)]
        if phrases:
            return phrases[-1].upper()
        standalone = re.findall(r"(?<![A-Za-z0-9])([A-J])(?![A-Za-z0-9])", cleaned)
        return standalone[-1].upper() if standalone else None

    # 1. Standard GSM8K `#### <number>` delimiter (ignoring Markdown headings like `#### Step 2:`)
    hashes = re.findall(r"(?<!#)####(?!#)[ \t]*([^\n]+)", cleaned)
    for frag in reversed(hashes):
        if _looks_like_gsm8k_hash_answer(frag):
            ans = extract_number_from_fragment(frag, take_first=True)
            if ans is not None:
                return ans

    # 2. LaTeX `\boxed{...}`
    boxed = extract_boxed_contents(cleaned)
    if boxed:
        ans = extract_number_from_fragment(boxed[-1], take_first=False)
        if ans is not None:
            return ans

    # 3. Explicit final-answer phrasing
    phrases = [m.group(1) or m.group(2) for m in _FINAL_PHRASE_RE.finditer(cleaned)]
    if phrases:
        ans = extract_number_from_fragment(phrases[-1], take_first=True)
        if ans is not None:
            return ans

    # 4. Standard GSM8K fallback: final numeric literal in cleaned text
    return extract_number_from_fragment(cleaned, take_first=False)


def numbers_equal(pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None:
        return False
    p_val = parse_decimal(pred)
    g_val = parse_decimal(gold)
    if p_val is None or g_val is None:
        return False
    return abs(p_val - g_val) <= Decimal("1e-6")


def answers_equal(pred: str | None, gold: str | None, *, task_type: str = "gsm8k") -> bool:
    if pred is None or gold is None:
        return False
    if task_type == "gsm8k":
        return numbers_equal(pred, gold)
    if task_type == "mcq":
        return pred.strip().upper() == gold.strip().upper()
    return " ".join(pred.strip().split()) == " ".join(gold.strip().split())


def resolve_dataset_files(dataset_path: Path) -> list[Path]:
    """Resolve a dataset file (`.jsonl`/`.parquet`) or HF dataset directory to ordered test-split shards.

    Automatically excludes `train*` shards when scanning directories so evaluation never
    silently grades on a training split.
    """
    if dataset_path.is_file():
        return [dataset_path]
    if not dataset_path.is_dir():
        raise SystemExit(f"Dataset path not found: {dataset_path}")

    saw_train_only = False
    for base in (dataset_path / "main", dataset_path / "data", dataset_path):
        if not base.is_dir():
            continue
        for pattern in (
            "test*.parquet",
            "validation*.parquet",
            "val*.parquet",
            "eval*.parquet",
            "*.parquet",
            "test*.jsonl",
            "validation*.jsonl",
            "val*.jsonl",
            "eval*.jsonl",
            "*.jsonl",
        ):
            raw_found = sorted(p for p in base.glob(pattern) if p.is_file())
            if not raw_found:
                continue
            if pattern.startswith("*."):
                filtered = [p for p in raw_found if not _TRAIN_SPLIT_RE.match(p.stem)]
                if not filtered:
                    saw_train_only = True
                    continue
                return filtered
            return raw_found

    if saw_train_only:
        raise SystemExit(
            f"Only `train*` dataset files were found under `{dataset_path}` (excluded from auto-discovery "
            "to prevent silently grading on a training split; pass an explicit test file path if intended)."
        )
    raise SystemExit(
        f"No `.parquet` or `.jsonl` dataset files found under directory: {dataset_path}"
    )


def iter_dataset_rows(files: list[Path]) -> list[tuple[str, dict[str, Any]]]:
    """Read raw rows from `.jsonl` or `.parquet` shard files."""
    rows: list[tuple[str, dict[str, Any]]] = []
    for path in files:
        if path.suffix.lower() == ".parquet":
            try:
                import pyarrow.parquet as pq
            except ModuleNotFoundError as exc:
                raise SystemExit(
                    f"Reading Parquet dataset `{path}` requires `pyarrow` "
                    "(run `uv sync --python 3.12`)."
                ) from exc
            table = pq.read_table(path)
            for idx, obj in enumerate(table.to_pylist()):
                rows.append((f"{path}:{idx + 1}", obj))
        else:
            for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
                line = line.strip()
                if not line:
                    continue
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise SystemExit(f"{path}:{idx + 1}: invalid JSON in dataset file: {exc}") from exc
                if not isinstance(parsed, dict):
                    raise SystemExit(f"{path}:{idx + 1}: dataset record must be a JSON object")
                rows.append((f"{path}:{idx + 1}", parsed))
    return rows


def load_eval_dataset(
    dataset_path: Path,
    limit: int,
    template: str,
    raw_question: bool,
    *,
    task_type: str = "gsm8k",
) -> list[dict[str, Any]]:
    """Load evaluation records from `.jsonl`, `.parquet`, or a HF dataset directory."""
    files = resolve_dataset_files(dataset_path)
    raw_rows = iter_dataset_rows(files)

    items: list[dict[str, Any]] = []
    for loc, obj in raw_rows:
        raw_id = obj.get("id")
        rec_id = raw_id if raw_id is not None else len(items)

        if "prompt" in obj and obj["prompt"] is not None:
            prompt_text = str(obj["prompt"])
        elif "question" in obj and obj["question"] is not None:
            q_text = str(obj["question"]).strip()
            choices = obj.get("choices")
            if task_type == "mcq" and isinstance(choices, list) and choices:
                choice_lines = "\n".join(f"{chr(ord('A') + i)}. {c}" for i, c in enumerate(choices))
                q_text = f"{q_text}\n\n{choice_lines}"
            prompt_text = q_text if raw_question else template.format(question=q_text)
        else:
            raise SystemExit(f"{loc}: record must contain `question` or `prompt`")

        raw_gold = None
        for key in ("answer", "gold", "expected", "target", "label"):
            if key in obj and obj[key] is not None:
                raw_gold = obj[key]
                break
        gold = extract_gold_answer(raw_gold, task_type=task_type)
        if gold is None:
            raise SystemExit(
                f"{loc}: could not parse `{task_type}` ground truth from `answer`/`gold`/`expected`/`target`/`label`"
            )

        items.append({"id": rec_id, "prompt": prompt_text, "gold": gold})
        if limit > 0 and len(items) >= limit:
            break

    if not items:
        raise SystemExit(f"Dataset is empty: {dataset_path}")
    return items


def load_gsm8k_dataset(
    dataset_path: Path,
    limit: int,
    template: str,
    raw_question: bool,
) -> list[dict[str, Any]]:
    """Backward-compatible wrapper for loading GSM8K datasets."""
    return load_eval_dataset(dataset_path, limit, template, raw_question, task_type="gsm8k")


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{idx}: invalid JSON in JSONL file: {exc}") from exc
        if isinstance(obj, dict):
            records.append(obj)
    return records


def provenance_path_for(out_jsonl: Path) -> Path:
    return out_jsonl.with_name(f"{out_jsonl.name}.meta.json")


def build_eval_provenance(
    args: argparse.Namespace,
    dataset_files: list[Path] | None = None,
) -> dict[str, Any]:
    """Build deterministic provenance fingerprint for `--resume` mismatch guarding."""
    manifest_sha = ""
    if args.manifest is not None and args.manifest.is_file():
        manifest_sha = sha256_file(args.manifest)
    files_meta = (
        [{"name": p.name, "size": p.stat().st_size} for p in dataset_files if p.is_file()]
        if dataset_files
        else []
    )
    return {
        "schema_version": 1,
        "mode": args.mode,
        "task_type": getattr(args, "task_type", "gsm8k"),
        "dataset": str(args.dataset) if args.dataset is not None else "",
        "dataset_files": files_meta,
        "prompts_jsonl": str(args.prompts_jsonl) if args.prompts_jsonl is not None else "",
        "limit": int(args.limit),
        "chat": bool(args.chat),
        "no_think": bool(args.no_think),
        "speculative": bool(args.speculative),
        "model": str(args.model),
        "api": str(args.api),
        "target": str(args.target or ""),
        "manifest": str(args.manifest) if args.manifest is not None else "",
        "manifest_sha256": manifest_sha,
        "kernels": str(args.kernels) if args.kernels is not None else "",
        "weights": str(args.weights) if args.weights is not None else "",
        "draft_weights": str(args.draft_weights) if args.draft_weights is not None else "",
        "kew_cache": str(args.kew_cache) if args.kew_cache is not None else "",
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "system": args.system,
        "raw_question": bool(args.raw_question),
        "prompt_template": str(args.prompt_template),
        "reasoning_open": str(getattr(args, "reasoning_open", "<think>")),
        "reasoning_close": str(getattr(args, "reasoning_close", "</think>")),
    }


def verify_or_write_resume_meta(
    out_jsonl: Path,
    provenance: dict[str, Any],
    *,
    resume: bool,
) -> Path:
    """Validate `.meta.json` when resuming a non-empty `--out-jsonl`; fail closed on mismatch."""
    meta_path = provenance_path_for(out_jsonl)
    has_existing = out_jsonl.is_file() and out_jsonl.stat().st_size > 0
    if resume and has_existing:
        if not meta_path.is_file():
            raise SystemExit(
                f"`--resume` refused: existing `{out_jsonl}` has no provenance sidecar `{meta_path}`. "
                "Start a fresh `--out-jsonl` (without `--resume`) to avoid mixing stale outputs."
            )
        try:
            saved = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise SystemExit(f"`--resume` refused: corrupt provenance sidecar `{meta_path}`: {exc}") from exc
        if not isinstance(saved, dict):
            raise SystemExit(f"`--resume` refused: invalid provenance sidecar `{meta_path}`")
        diffs = [
            f"{k} (saved={saved.get(k)!r}, current={v!r})"
            for k, v in provenance.items()
            if saved.get(k) != v
        ]
        if diffs:
            raise SystemExit(
                f"`--resume` provenance mismatch against `{meta_path}`:\n  - " + "\n  - ".join(diffs)
            )
        return meta_path

    atomic_write_text(meta_path, json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    return meta_path


def prepare_resume_jsonl(path: Path) -> tuple[list[dict[str, Any]], bool]:
    """Load existing JSONL for `--resume`, truncating any incomplete trailing line safely.

    Mirrors `kern-edge run --resume` (`batch.rs`): invalid UTF-8 or malformed JSON on the
    final line is truncated in place with a warning; corruption on earlier lines fails closed.
    Returns `(records, needs_leading_newline)`.
    """
    if not path.is_file():
        return [], False

    raw = path.read_bytes()
    records: list[dict[str, Any]] = []
    valid_prefix_bytes = 0
    had_truncated_tail = False

    offset = 0
    line_no = 0
    total_len = len(raw)
    while offset < total_len:
        nl_idx = raw.find(b"\n", offset)
        line_end = (nl_idx + 1) if nl_idx >= 0 else total_len
        is_last = line_end == total_len
        line_no += 1

        raw_line = raw[offset:line_end]
        try:
            line_str = raw_line.decode("utf-8")
        except UnicodeDecodeError as exc:
            if is_last:
                had_truncated_tail = True
                print(
                    f"warning: truncating incomplete UTF-8 trailing line {line_no} in `{path}` during --resume: {exc}",
                    file=sys.stderr,
                )
                break
            raise SystemExit(f"{path}:{line_no}: invalid UTF-8 in existing `--out-jsonl`: {exc}") from exc

        stripped = line_str.strip()
        if not stripped:
            valid_prefix_bytes = line_end
            offset = line_end
            continue

        try:
            val = json.loads(stripped)
        except json.JSONDecodeError as exc:
            if is_last:
                had_truncated_tail = True
                print(
                    f"warning: truncating incomplete trailing line {line_no} in `{path}` during --resume: {exc}",
                    file=sys.stderr,
                )
                break
            raise SystemExit(f"{path}:{line_no}: corrupted JSONL line in existing `--out-jsonl`: {exc}") from exc

        if isinstance(val, dict):
            records.append(val)
        valid_prefix_bytes = line_end
        offset = line_end

    if had_truncated_tail:
        with path.open("r+b") as fout:
            fout.truncate(valid_prefix_bytes)

    retained = raw[:valid_prefix_bytes]
    needs_leading_newline = len(retained) > 0 and not retained.endswith(b"\n")
    return records, needs_leading_newline


def aggregate_throughput_and_spec_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate decode throughput, effective_tok_s, and speculative mean_accept_len."""
    total_tok = sum(int(r.get("decode_tokens", 0)) for r in records)
    total_decode_ms = sum(float(r.get("decode_ms", 0.0)) for r in records if float(r.get("decode_ms", 0.0)) > 0.0)
    tps_vals = [float(r["decode_tok_s"]) for r in records if "decode_tok_s" in r]
    mean_tps = (sum(tps_vals) / len(tps_vals)) if tps_vals else 0.0

    eff_vals = [float(r["effective_tok_s"]) for r in records if float(r.get("effective_tok_s", 0.0)) > 0.0]
    if total_decode_ms > 0.0 and total_tok > 0:
        effective_tok_s = total_tok / (total_decode_ms / 1000.0)
    elif eff_vals:
        effective_tok_s = sum(eff_vals) / len(eff_vals)
    else:
        effective_tok_s = mean_tps

    total_rounds = sum(int(r.get("speculative_rounds", 0)) for r in records)
    total_accepted = sum(int(r.get("total_accepted_tokens", 0)) for r in records)
    acc_vals = [float(r["mean_accept_len"]) for r in records if float(r.get("mean_accept_len", 0.0)) > 0.0]
    if total_rounds > 0 and total_accepted > 0:
        mean_accept = total_accepted / total_rounds
    elif acc_vals:
        mean_accept = sum(acc_vals) / len(acc_vals)
    else:
        mean_accept = 0.0

    out: dict[str, Any] = {
        "total_decode_tokens": total_tok,
        "mean_decode_tok_s": round(mean_tps, 2),
        "effective_tok_s": round(effective_tok_s, 2),
    }
    if mean_accept > 0.0:
        out["mean_accept_len"] = round(mean_accept, 3)
    return out


def grade_dataset_records(
    dataset_items: list[dict[str, Any]],
    out_records: list[dict[str, Any]],
    *,
    task_type: str = "gsm8k",
    reasoning_open: str = "<think>",
    reasoning_close: str = "</think>",
) -> dict[str, Any]:
    """Grade model outputs against dataset ground truth (ordered by dataset slice)."""
    by_id: dict[str, dict[str, Any]] = {}
    for rec in out_records:
        if "id" in rec:
            by_id[canonical_id_key(rec["id"])] = rec

    matched_records: list[dict[str, Any]] = []
    correct = 0
    extracted = 0
    sample_failures: list[dict[str, Any]] = []

    for item in dataset_items:
        key = canonical_id_key(item["id"])
        rec = by_id.get(key)
        if rec is None:
            if len(sample_failures) < 10:
                sample_failures.append(
                    {"id": item["id"], "gold": item["gold"], "pred": None, "finish_reason": "missing"}
                )
            continue

        matched_records.append(rec)
        gen_text = str(rec.get("generated_text") or "")
        reasoning_text = str(rec.get("reasoning_text") or "")
        pred = extract_predicted_answer(
            gen_text,
            task_type=task_type,
            reasoning_open=reasoning_open,
            reasoning_close=reasoning_close,
        )
        if pred is not None:
            extracted += 1
        if answers_equal(pred, item["gold"], task_type=task_type):
            correct += 1
        elif len(sample_failures) < 10:
            tail = gen_text[-240:] if len(gen_text) > 240 else gen_text
            fail_entry: dict[str, Any] = {
                "id": item["id"],
                "gold": item["gold"],
                "pred": pred,
                "finish_reason": rec.get("finish_reason", ""),
                "decode_tokens": int(rec.get("decode_tokens", 0)),
                "tail": tail,
            }
            if reasoning_text:
                fail_entry["reasoning_tail"] = (
                    reasoning_text[-240:] if len(reasoning_text) > 240 else reasoning_text
                )
            sample_failures.append(fail_entry)

    total = len(dataset_items)
    completed = len(matched_records)
    accuracy = (correct / total) if total > 0 else 0.0
    perf = aggregate_throughput_and_spec_metrics(matched_records)

    return {
        "dataset": task_type,
        "total": total,
        "completed": completed,
        "correct": correct,
        "extracted": extracted,
        "accuracy": round(accuracy, 4),
        "accuracy_pct": round(accuracy * 100.0, 2),
        **perf,
        "sample_failures": sample_failures,
    }


def prepare_batch_prompts_file(
    args: argparse.Namespace,
    out_jsonl: Path,
    dataset_items: list[dict[str, Any]] | None,
) -> Path:
    """Create or locate the prompts JSONL consumed by `kern-edge run --prompts-jsonl`."""
    if dataset_items is not None:
        prompts_path = out_jsonl.with_name(f"{out_jsonl.stem}.prompts.jsonl")
        with prompts_path.open("w", encoding="utf-8") as fout:
            for item in dataset_items:
                rec: dict[str, Any] = {"id": item["id"], "prompt": item["prompt"]}
                if args.system is not None:
                    rec["system"] = args.system
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return prompts_path

    if args.prompts_jsonl is None:
        raise SystemExit("`--mode batch` requires `--dataset <dir_or_file>` or `--prompts-jsonl <path>`.")
    if not args.prompts_jsonl.is_file():
        raise SystemExit(f"Input JSONL not found: {args.prompts_jsonl}")

    if args.limit > 0:
        lines = [ln for ln in args.prompts_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        sliced = lines[: args.limit]
        prompts_path = out_jsonl.with_name(f"{out_jsonl.stem}.prompts.jsonl")
        prompts_path.write_text("\n".join(sliced) + "\n", encoding="utf-8")
        return prompts_path

    return args.prompts_jsonl


def run_batch_mode(args: argparse.Namespace) -> dict[str, Any]:
    out_jsonl = args.out_jsonl or args.out.with_suffix(".jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    dataset_items: list[dict[str, Any]] | None = None
    dataset_files: list[Path] | None = None
    if args.dataset is not None:
        dataset_files = resolve_dataset_files(args.dataset)
        dataset_items = load_eval_dataset(
            args.dataset,
            limit=args.limit,
            template=args.prompt_template,
            raw_question=args.raw_question,
            task_type=args.task_type,
        )

    t0 = time.monotonic()
    if not args.score_only:
        provenance = build_eval_provenance(args, dataset_files)
        verify_or_write_resume_meta(out_jsonl, provenance, resume=bool(args.resume))

        prompts_path = prepare_batch_prompts_file(args, out_jsonl, dataset_items)

        # Sensible deterministic defaults for dataset runs when not explicitly overridden.
        max_tokens = args.max_tokens if args.max_tokens is not None else (1024 if dataset_items is not None else None)
        temperature = (
            args.temperature if args.temperature is not None else (0.0 if dataset_items is not None else None)
        )

        kern_edge = find_kern_edge_bin(args.kern_edge_bin, required=True)
        assert kern_edge is not None
        cmd: list[str] = [str(kern_edge)]
        if args.config is not None:
            cmd.extend(["--config", str(args.config)])
        if args.target is not None:
            cmd.extend(["--target", args.target])
        cmd.extend(["run", "--prompts-jsonl", str(prompts_path), "--out-jsonl", str(out_jsonl)])

        if args.resume:
            cmd.append("--resume")
        if args.chat:
            cmd.append("--chat")
        if args.no_think:
            cmd.append("--no-think")
        if args.speculative:
            cmd.append("--speculative")
        for flag, val in (
            ("--manifest", args.manifest),
            ("--kernels", args.kernels),
            ("--weights", args.weights),
            ("--draft-weights", args.draft_weights),
            ("--kew-cache", args.kew_cache),
            ("--tokenizer", args.tokenizer),
            ("--machine", args.machine),
            ("--gpu", args.gpu),
            ("--ram-budget", args.ram_budget),
            ("--nvme-dir", args.nvme_dir),
            ("--system", args.system if dataset_items is None else None),
            ("--steps", max_tokens),
            ("--temperature", temperature),
            ("--seed", args.seed),
        ):
            if val is not None:
                cmd.extend([flag, str(val)])

        print("Running:", " ".join(cmd), file=sys.stderr)
        batch_timeout = args.timeout if (args.timeout is not None and args.timeout > 0) else None
        try:
            proc = subprocess.run(cmd, cwd=ROOT, timeout=batch_timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            raise SystemExit(f"`kern-edge run` timed out after {batch_timeout}s") from exc
        if proc.returncode != 0:
            raise SystemExit(f"`kern-edge run` failed with exit code {proc.returncode}")
    else:
        if dataset_items is None:
            raise SystemExit("`--score-only` requires `--dataset <dir_or_file>` and an existing `--out-jsonl`.")
        if not out_jsonl.is_file():
            raise SystemExit(f"`--score-only` requires an existing `--out-jsonl` file: {out_jsonl}")

    elapsed_s = round(time.monotonic() - t0, 2)
    records = load_jsonl_records(out_jsonl)

    if dataset_items is not None:
        summary: dict[str, Any] = {
            "mode": "batch",
            "dataset_path": str(args.dataset),
            "limit": args.limit,
            "out_jsonl": str(out_jsonl),
            "elapsed_s": elapsed_s,
            **grade_dataset_records(
                dataset_items,
                records,
                task_type=args.task_type,
                reasoning_open=args.reasoning_open,
                reasoning_close=args.reasoning_close,
            ),
        }
    else:
        perf = aggregate_throughput_and_spec_metrics(records)
        summary = {
            "mode": "batch",
            "prompts_jsonl": str(args.prompts_jsonl),
            "limit": args.limit,
            "out_jsonl": str(out_jsonl),
            "completed": len(records),
            **perf,
            "elapsed_s": elapsed_s,
        }

    atomic_write_text(args.out, json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


def post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
    *,
    max_retries: int = 4,
    backoff_base: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """POST JSON with bounded exponential backoff on transient HTTP 429/503/connection errors."""
    body = json.dumps(payload).encode("utf-8")
    attempts = max(1, int(max_retries) + 1)
    for attempt in range(attempts):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code not in _RETRYABLE_HTTP_CODES or attempt + 1 >= attempts:
                raise
            delay = backoff_base * (2**attempt)
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            exc.close()
            if retry_after:
                try:
                    delay = min(30.0, max(0.0, float(retry_after)))
                except ValueError:
                    pass
            sleep_fn(delay)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            if attempt + 1 >= attempts:
                raise
            sleep_fn(backoff_base * (2**attempt))
    raise RuntimeError(f"Unreachable retry exhaustion for {url}")


def run_server_mode(args: argparse.Namespace) -> dict[str, Any]:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    base_url = args.url.rstrip("/")
    req_timeout = args.timeout if (args.timeout is not None and args.timeout > 0) else 120.0

    def _join_api(suffix: str) -> str:
        if base_url.endswith(suffix):
            return base_url
        if base_url.endswith("/v1") and suffix.startswith("/v1/"):
            return f"{base_url}{suffix[3:]}"
        return f"{base_url}{suffix}"

    if args.lm_eval:
        if not shutil.which("lm_eval"):
            raise SystemExit("`lm_eval` not found on PATH; install optional `lm-eval` (`uv pip install 'lm-eval>=0.4'`).")
        is_completions = args.lm_eval_model == "local-completions"
        endpoint = _join_api("/v1/completions" if is_completions else "/v1/chat/completions")
        model_args = (
            f"model={args.model},base_url={endpoint},"
            f"num_concurrent={args.concurrent},tokenized_requests=False"
        )
        cmd = [
            "lm_eval",
            "--model",
            args.lm_eval_model,
            "--model_args",
            model_args,
            "--tasks",
            args.tasks,
            "--num_fewshot",
            str(args.num_fewshot),
            "--output_path",
            str(args.out),
        ]
        if not is_completions:
            cmd.append("--apply_chat_template")
        if args.limit > 0:
            cmd.extend(["--limit", str(args.limit)])
        print("Running:", " ".join(cmd), file=sys.stderr)
        subprocess.run(cmd, cwd=ROOT, check=True)
        return {"mode": "server", "lm_eval": True, "lm_eval_model": args.lm_eval_model, "out": str(args.out)}

    dataset_items: list[dict[str, Any]] | None = None
    dataset_files: list[Path] | None = None
    prompts: list[dict[str, Any]]
    if args.dataset is not None:
        dataset_files = resolve_dataset_files(args.dataset)
        dataset_items = load_eval_dataset(
            args.dataset,
            limit=args.limit,
            template=args.prompt_template,
            raw_question=args.raw_question,
            task_type=args.task_type,
        )
        prompts = [{"id": it["id"], "prompt": it["prompt"]} for it in dataset_items]
    elif args.prompts_jsonl is not None:
        if not args.prompts_jsonl.is_file():
            raise SystemExit(f"Input JSONL not found: {args.prompts_jsonl}")
        prompts = load_jsonl_records(args.prompts_jsonl)
        if args.limit > 0:
            prompts = prompts[: args.limit]
    else:
        raise SystemExit(
            "`--mode server` requires `--dataset <dir_or_file>`, `--prompts-jsonl <path>`, or `--lm-eval`."
        )

    out_jsonl = args.out_jsonl or args.out.with_suffix(".jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    if args.score_only:
        if dataset_items is None:
            raise SystemExit("`--score-only` requires `--dataset <dir_or_file>` and an existing `--out-jsonl`.")
        if not out_jsonl.is_file():
            raise SystemExit(f"`--score-only` requires an existing `--out-jsonl` file: {out_jsonl}")
        existing_records = load_jsonl_records(out_jsonl)
        needs_leading_newline = False
    else:
        provenance = build_eval_provenance(args, dataset_files)
        verify_or_write_resume_meta(out_jsonl, provenance, resume=bool(args.resume))
        if args.resume:
            existing_records, needs_leading_newline = prepare_resume_jsonl(out_jsonl)
        else:
            existing_records = []
            needs_leading_newline = False

    done_ids = {canonical_id_key(r["id"]) for r in existing_records if "id" in r}

    t0 = time.monotonic()
    if not args.score_only:
        default_max_toks = args.max_tokens if args.max_tokens is not None else (1024 if dataset_items else 128)
        default_temp = args.temperature if args.temperature is not None else 0.0
        mode_flag = "a" if args.resume and out_jsonl.is_file() else "w"
        with out_jsonl.open(mode_flag, encoding="utf-8") as fout:
            if mode_flag == "a" and needs_leading_newline:
                fout.write("\n")
                fout.flush()
            for idx, item in enumerate(prompts):
                raw_id = item.get("id")
                rec_id = raw_id if raw_id is not None else idx
                if args.resume and canonical_id_key(rec_id) in done_ids:
                    continue
                text = str(item["prompt"])
                max_toks = int(item.get("max_tokens", default_max_toks))
                temp = float(item.get("temperature", default_temp))
                eff_system = item.get("system") if item.get("system") is not None else args.system
                eff_seed = item.get("seed") if item.get("seed") is not None else args.seed
                eff_no_think = bool(item.get("no_think", args.no_think))

                req_t0 = time.monotonic()
                reasoning_text = ""
                if args.api == "anthropic":
                    endpoint = _join_api("/v1/messages")
                    headers = {
                        "Content-Type": "application/json",
                        "anthropic-version": "2023-06-01",
                    }
                    payload: dict[str, Any] = {
                        "model": args.model,
                        "max_tokens": max_toks,
                        "temperature": temp,
                        "messages": [{"role": "user", "content": text}],
                    }
                    if eff_system is not None:
                        payload["system"] = str(eff_system)
                    if eff_seed is not None:
                        payload["seed"] = int(eff_seed)
                    if eff_no_think:
                        payload["thinking"] = {"type": "disabled"}
                    resp = post_json(
                        endpoint,
                        payload,
                        headers,
                        timeout=req_timeout,
                        max_retries=args.max_retries,
                        backoff_base=args.retry_backoff,
                    )
                    blocks = resp.get("content", [])
                    generated_text = "".join(
                        str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"
                    )
                    reasoning_text = "".join(
                        str(b.get("thinking") or "")
                        for b in blocks
                        if isinstance(b, dict) and b.get("type") == "thinking"
                    )
                    finish_reason = str(resp.get("stop_reason") or "")
                    decode_tokens = int(resp.get("usage", {}).get("output_tokens", 0))
                else:
                    endpoint = _join_api("/v1/chat/completions")
                    headers = {"Content-Type": "application/json"}
                    messages: list[dict[str, str]] = []
                    if eff_system is not None:
                        messages.append({"role": "system", "content": str(eff_system)})
                    messages.append({"role": "user", "content": text})
                    payload = {
                        "model": args.model,
                        "max_tokens": max_toks,
                        "temperature": temp,
                        "messages": messages,
                    }
                    if eff_seed is not None:
                        payload["seed"] = int(eff_seed)
                    if eff_no_think:
                        payload["enable_thinking"] = False
                    resp = post_json(
                        endpoint,
                        payload,
                        headers,
                        timeout=req_timeout,
                        max_retries=args.max_retries,
                        backoff_base=args.retry_backoff,
                    )
                    choices = resp.get("choices", [])
                    msg = choices[0].get("message", {}) if choices else {}
                    generated_text = str(msg.get("content") or "")
                    reasoning_text = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                    finish_reason = str(choices[0].get("finish_reason") or "") if choices else ""
                    decode_tokens = int(resp.get("usage", {}).get("completion_tokens", 0))

                req_ms = round((time.monotonic() - req_t0) * 1000.0, 2)
                rec: dict[str, Any] = {
                    "id": rec_id,
                    "generated_text": generated_text,
                    "finish_reason": finish_reason,
                    "decode_tokens": decode_tokens,
                    "decode_ms": req_ms,
                }
                if req_ms > 0.0 and decode_tokens > 0:
                    rec["decode_tok_s"] = round(decode_tokens / (req_ms / 1000.0), 2)
                if reasoning_text:
                    rec["reasoning_text"] = reasoning_text
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()

    elapsed_s = round(time.monotonic() - t0, 2)
    records = load_jsonl_records(out_jsonl)

    if dataset_items is not None:
        summary: dict[str, Any] = {
            "mode": "server",
            "api": args.api,
            "url": base_url,
            "model": args.model,
            "dataset_path": str(args.dataset),
            "limit": args.limit,
            "out_jsonl": str(out_jsonl),
            "elapsed_s": elapsed_s,
            **grade_dataset_records(
                dataset_items,
                records,
                task_type=args.task_type,
                reasoning_open=args.reasoning_open,
                reasoning_close=args.reasoning_close,
            ),
        }
    else:
        perf = aggregate_throughput_and_spec_metrics(records)
        summary = {
            "mode": "server",
            "api": args.api,
            "url": base_url,
            "model": args.model,
            "limit": args.limit,
            "completed": len(records),
            **perf,
            "out_jsonl": str(out_jsonl),
            "elapsed_s": elapsed_s,
        }

    atomic_write_text(args.out, json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Level 2 evaluation runner with built-in GSM8K/MCQ/exact grading (offline batch or live server)."
    )
    ap.add_argument("--mode", choices=("batch", "server"), default="batch", help="Execution mode")
    ap.add_argument(
        "--task-type",
        choices=("gsm8k", "mcq", "exact"),
        default="gsm8k",
        help="Built-in grading schema for `--dataset` (default: gsm8k)",
    )
    ap.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Dataset path (`.jsonl`, `.parquet`, or HF dataset directory) for built-in accuracy grading",
    )
    ap.add_argument("--prompts-jsonl", type=Path, default=None, help="Raw input prompts JSONL file")
    ap.add_argument("--out-jsonl", type=Path, default=None, help="Output generations JSONL file")
    ap.add_argument("--out", type=Path, default=Path("results/eval.json"), help="Summary JSON output path")
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate first N items (0 = full dataset; e.g. 200 for fast iteration, 0 for full acceptance)",
    )
    ap.add_argument(
        "--prompt-template",
        default=None,
        help="Format string with `{question}` when converting dataset `question` fields",
    )
    ap.add_argument(
        "--raw-question",
        action="store_true",
        help="Send dataset `question` verbatim without wrapping in `--prompt-template`",
    )
    ap.add_argument("--reasoning-open", default="<think>", help="Opening reasoning delimiter (default: <think>)")
    ap.add_argument("--reasoning-close", default="</think>", help="Closing reasoning delimiter (default: </think>)")
    ap.add_argument("--system", default=None, help="Optional system prompt")
    ap.add_argument("--resume", action="store_true", help="Resume interrupted run skipping completed IDs (provenance-checked)")
    ap.add_argument(
        "--score-only",
        action="store_true",
        help="Grade existing `--out-jsonl` against `--dataset` without running inference",
    )
    ap.add_argument(
        "--min-accuracy",
        type=float,
        default=None,
        help="Optional accuracy floor in [0.0, 1.0]; exit non-zero if accuracy < min-accuracy",
    )
    ap.add_argument(
        "--min-accept-len",
        type=float,
        default=None,
        help="Optional Layer-2 speculative mean_accept_len floor; exit non-zero if below",
    )
    ap.add_argument(
        "--min-effective-tok-s",
        type=float,
        default=None,
        help="Optional Layer-2 effective_tok_s floor; exit non-zero if below",
    )
    ap.add_argument("--chat", action="store_true", help="Apply HF chat template in batch mode")
    ap.add_argument("--no-think", action="store_true", help="Disable thinking mode (batch and server modes)")
    ap.add_argument("--speculative", action="store_true", help="Enable speculative decoding in batch mode")
    ap.add_argument("--config", type=Path, default=None, help="Optional kern-edge.toml path")
    ap.add_argument("--target", default=None, help="Optional target name in kern-edge.toml")
    ap.add_argument("--manifest", type=Path, default=None, help="Optional manifest JSON path")
    ap.add_argument("--kernels", type=Path, default=None, help="Optional kernels directory")
    ap.add_argument("--weights", type=Path, default=None, help="Optional weights directory")
    ap.add_argument("--draft-weights", type=Path, default=None, help="Optional draft weights directory")
    ap.add_argument("--kew-cache", type=Path, default=None, help="Optional .kew cache directory")
    ap.add_argument("--tokenizer", type=Path, default=None, help="Optional tokenizer directory")
    ap.add_argument("--machine", type=Path, default=None, help="Optional machine.toml path")
    ap.add_argument("--gpu", type=int, default=None, help="CUDA device index")
    ap.add_argument("--ram-budget", default=None, help="Optional host RAM budget (e.g. 48G)")
    ap.add_argument("--nvme-dir", type=Path, default=None, help="Optional NVMe scratch directory")
    ap.add_argument("--max-tokens", type=int, default=None, help="Max decode tokens per prompt (default 1024 for --dataset)")
    ap.add_argument("--temperature", type=float, default=None, help="Sampling temperature (0 = greedy)")
    ap.add_argument("--seed", type=int, default=None, help="Sampling seed")
    ap.add_argument("--kern-edge-bin", default="", help="Optional path to `kern-edge` binary")
    # Server mode & retry options
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of `kern-edge serve`")
    ap.add_argument("--api", choices=("openai", "anthropic"), default="openai", help="HTTP endpoint schema")
    ap.add_argument("--model", default="default", help="Model name sent to server API")
    ap.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Timeout in seconds (per HTTP request in server mode [default 120s]; subprocess limit in batch mode)",
    )
    ap.add_argument("--max-retries", type=int, default=4, help="Max HTTP retries on 429/503/connection errors")
    ap.add_argument("--retry-backoff", type=float, default=0.5, help="Initial HTTP retry backoff in seconds")
    ap.add_argument("--lm-eval", action="store_true", help="Delegate to optional `lm_eval` against OpenAI endpoint")
    ap.add_argument(
        "--lm-eval-model",
        choices=("local-chat-completions", "local-completions"),
        default="local-chat-completions",
        help="lm-eval model backend (default: local-chat-completions)",
    )
    ap.add_argument("--tasks", default="gsm8k", help="lm-eval task list")
    ap.add_argument("--num-fewshot", type=int, default=8, help="lm-eval few-shot count")
    ap.add_argument("--concurrent", type=int, default=1, help="Concurrent HTTP requests for lm-eval")
    args = ap.parse_args(argv)

    if args.prompt_template is None:
        if args.task_type == "mcq":
            args.prompt_template = DEFAULT_MCQ_TEMPLATE
        elif args.task_type == "exact":
            args.prompt_template = "{question}"
        else:
            args.prompt_template = DEFAULT_GSM8K_TEMPLATE

    # Resolve all CLI Path args before spawning subprocesses with cwd=ROOT.
    for attr in (
        "dataset",
        "prompts_jsonl",
        "out_jsonl",
        "out",
        "config",
        "manifest",
        "kernels",
        "weights",
        "draft_weights",
        "kew_cache",
        "tokenizer",
        "machine",
        "nvme_dir",
    ):
        val = getattr(args, attr)
        if isinstance(val, Path):
            setattr(args, attr, val.resolve())

    if args.min_accuracy is not None and not (0.0 <= args.min_accuracy <= 1.0):
        raise SystemExit(
            f"`--min-accuracy` must be in [0.0, 1.0] (got {args.min_accuracy}); "
            "pass a fraction such as 0.85, not a percentage."
        )

    summary = run_batch_mode(args) if args.mode == "batch" else run_server_mode(args)

    if args.min_accuracy is not None:
        if "accuracy" not in summary:
            raise SystemExit(
                "`--min-accuracy` requires a graded `--dataset` run (summary has no `accuracy` metric)."
            )
        acc = float(summary["accuracy"])
        if acc < args.min_accuracy:
            raise SystemExit(
                f"{args.task_type} accuracy {acc:.4f} ({summary['correct']}/{summary['total']}) "
                f"is below --min-accuracy {args.min_accuracy:.4f}"
            )

    if args.min_accept_len is not None:
        accept = float(summary.get("mean_accept_len", 0.0))
        if accept < args.min_accept_len:
            raise SystemExit(
                f"mean_accept_len {accept:.3f} is below --min-accept-len {args.min_accept_len:.3f}"
            )

    if args.min_effective_tok_s is not None:
        eff_tps = float(summary.get("effective_tok_s", 0.0))
        if eff_tps < args.min_effective_tok_s:
            raise SystemExit(
                f"effective_tok_s {eff_tps:.2f} is below --min-effective-tok-s {args.min_effective_tok_s:.2f}"
            )


if __name__ == "__main__":
    main()
