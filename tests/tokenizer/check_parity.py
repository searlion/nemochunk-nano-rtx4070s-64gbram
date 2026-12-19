#!/usr/bin/env python3
"""Parity of the converted tokenizer.json with Mistral's own Tekken tokenizer.

Needs `mistral-common` and `tokenizers` (0.22, the series kern-edge builds against);
neither is a runtime dependency:

    uv run --no-project --with mistral-common --with "tokenizers==0.22.1" \
        python tests/tokenizer/check_parity.py --checkpoint <dir>

Text that spells a control token (e.g. "[INST]") is skipped: the converted
tokenizer maps it to the control id so chat templates work, while Tekken
encodes user text as plain bytes.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from mistral_common.tokens.tokenizers.tekken import Tekkenizer
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]

FIXED = [
    "The capital of France is",
    "Hello, world! 1234567890 12 123 1234 12345 1,234,567.89 3.14159 0x7fff 1e-5",
    "  leading spaces\tand\ttabs  \n\n\ntrailing newline\r\nCRLF line\r\n",
    "def f(x):\n    return x ** 2  # comment\n\n\nclass A:\n\tpass\n",
    "naïve café déjà vu — “quotes” … ‘single’ «guillemets» ½ ± × ÷",
    "中文分词测试，包括标点符号。日本語のテキストも含みます。한국어 문장입니다.",
    "Русский текст, Ελληνικά, עברית, العربية, हिन्दी, ไทย, Tiếng Việt",
    "emoji 😀👍🏽👨‍👩‍👧‍👦 🇫🇷 and symbols ∑∫√∞ ≠ ≤ ≥ → ← ↑ ↓",
    "ALLCAPS MixedCase camelCase snake_case kebab-case SCREAMING_SNAKE x86_64 UTF-8",
    "https://example.com/path?query=1&x=y#frag user@example.com 192.168.0.1",
    "a" * 300 + " " * 50 + "\n" * 20 + "9" * 40,
    "$\\frac{a}{b} = \\sum_{i=0}^{n} x_i^2$ and `code` **bold** _it_ ~~s~~ <tag attr=\"v\">",
    "",
    " ",
    "\n",
    "x",
]


def corpus(seed: int, random_cases: int) -> list[str]:
    texts = list(FIXED)
    for rel in ("README.md", "AGENTS.md", "docs/architecture.md", "checkpoint-meta/README.md", "kernels/cpu/nemo_moe_cpu.c", "scripts/nemo_manifest.py"):
        path = ROOT / rel
        if path.is_file():
            body = path.read_text(encoding="utf-8", errors="replace")
            texts.append(body)
            texts.extend(body.split("\n\n"))
            texts.extend(body.splitlines())
    rng = random.Random(seed)
    ranges = [(0x20, 0x7F), (0xA0, 0x24F), (0x370, 0x52F), (0x590, 0x6FF), (0x900, 0x97F), (0x3040, 0x30FF), (0x4E00, 0x9FFF), (0xAC00, 0xD7A3), (0x1F300, 0x1F64F), (0x2000, 0x206F)]
    for _ in range(random_cases):
        parts = []
        for _ in range(rng.randint(1, 40)):
            lo, hi = rng.choice(ranges)
            kind = rng.random()
            if kind < 0.25:
                parts.append(rng.choice([" ", "  ", "\n", "\t", "\r\n", " \n ", ""]))
            elif kind < 0.4:
                parts.append(str(rng.randint(0, 10 ** rng.randint(1, 12))))
            else:
                parts.append("".join(chr(rng.randint(lo, hi)) for _ in range(rng.randint(1, 8))))
        texts.append("".join(parts))
    return texts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--tokenizer", type=Path, default=ROOT / "artifacts" / "tokenizer" / "tokenizer.json")
    ap.add_argument("--random-cases", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ref = Tekkenizer.from_file(str(args.checkpoint / "tekken.json"))
    got = Tokenizer.from_file(str(args.tokenizer))
    specials = [s["token_str"] for s in json.loads((args.checkpoint / "tekken.json").read_text())["special_tokens"]]
    checked = skipped = tokens = 0
    failures: list[dict] = []
    for text in corpus(args.seed, args.random_cases):
        if any(s in text for s in specials):
            skipped += 1
            continue
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            skipped += 1
            continue
        want = ref.encode(text, bos=True, eos=False)
        have = got.encode(text).ids
        checked += 1
        tokens += len(want)
        if want != have or got.decode(have[1:], skip_special_tokens=False) != ref.decode(want[1:]):
            if len(failures) < 10:
                first = next((i for i, (a, b) in enumerate(zip(want, have)) if a != b), min(len(want), len(have)))
                failures.append({"text": text[:120], "first_diff": first, "want": want[first : first + 6], "have": have[first : first + 6]})
            else:
                failures.append({})
    print(json.dumps({"checked": checked, "skipped": skipped, "tokens": tokens, "mismatches": len(failures), "examples": [f for f in failures if f][:10]}, ensure_ascii=False, indent=1))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
