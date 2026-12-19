#!/usr/bin/env python3
"""Convert the checkpoint's Tekken tokenizer into the HuggingFace files kern-edge loads.

Tekken is a tiktoken-style byte-level BPE: text is split by a regex, then each
piece is merged greedily by token rank. The same result comes from a
HuggingFace `BPE` model whose merges list holds, in rank order, every way of
splitting each token into two tokens. Writes `tokenizer.json`,
`tokenizer_config.json`, `generation_config.json` and `chat_template.jinja`
into gitignored `artifacts/tokenizer/`. Standard library only.

Check the result against Mistral's own library with tests/tokenizer/check_parity.py.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import sys

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _common import ROOT, atomic_write_text  # noqa: E402

# Mistral v15 instruct format, as mistral_common renders it (checked by
# tests/tokenizer/check_chat_template.py). `reasoning_effort` is one of
# low | high | max (default high); a caller that only says "no thinking" gets low.
# Tools sit right after the leading system prompt, so an agent's tool list is
# part of the prefix every turn shares. An assistant turn is
# [THINK]reasoning[/THINK]content[TOOL_CALLS]name[ARGS]{json}...</s>; a tool
# result is [TOOL_RESULTS]content[/TOOL_RESULTS]. `tojson` is the server's
# Python-style serialiser (", " and ": " separators, no ASCII escaping).
CHAT_TEMPLATE = (
    "{%- macro text(c) -%}"
    "{%- if c is string -%}{{- c -}}"
    "{%- elif c is iterable and c is not mapping -%}"
    "{%- for part in c -%}"
    "{%- if part is string -%}{{- part -}}"
    "{%- elif part['type'] == 'text' -%}{{- part['text'] -}}{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{%- endmacro -%}"
    "{{- bos_token }}"
    "{%- if messages and messages[0]['role'] == 'system' %}"
    "{{- '[SYSTEM_PROMPT]' + text(messages[0]['content']) + '[/SYSTEM_PROMPT]' }}"
    "{%- set loop_messages = messages[1:] %}"
    "{%- else %}"
    "{%- set loop_messages = messages %}"
    "{%- endif %}"
    "{%- if tools is defined and tools %}"
    "{{- '[AVAILABLE_TOOLS][' }}"
    "{%- for tool in tools %}"
    "{%- set fn = tool['function'] if 'function' in tool else tool %}"
    "{%- set params = fn['parameters'] if 'parameters' in fn else (fn['input_schema'] if 'input_schema' in fn else {}) %}"
    "{{- '{\"type\": \"function\", \"function\": {\"name\": ' + (fn['name'] | tojson) }}"
    "{{- ', \"description\": ' + ((fn['description'] if 'description' in fn and fn['description'] else '') | tojson) }}"
    "{{- ', \"parameters\": ' + (params | tojson) + '}}' }}"
    "{%- if not loop.last %}{{- ', ' }}{%- endif %}"
    "{%- endfor %}"
    "{{- '][/AVAILABLE_TOOLS]' }}"
    "{%- endif %}"
    "{%- if reasoning_effort is defined and reasoning_effort %}"
    "{%- set effort = reasoning_effort %}"
    "{%- elif enable_thinking is defined and not enable_thinking %}"
    "{%- set effort = 'low' %}"
    "{%- else %}"
    "{%- set effort = 'high' %}"
    "{%- endif %}"
    "{{- '[MODEL_SETTINGS]{\"reasoning_effort\": \"' + effort + '\"}[/MODEL_SETTINGS]' }}"
    "{%- for message in loop_messages %}"
    "{%- if message['role'] == 'user' %}"
    "{{- '[INST]' + text(message['content']) + '[/INST]' }}"
    "{%- elif message['role'] == 'system' %}"
    "{{- '[SYSTEM_PROMPT]' + text(message['content']) + '[/SYSTEM_PROMPT]' }}"
    "{%- elif message['role'] == 'assistant' %}"
    "{%- if 'reasoning_content' in message and message['reasoning_content'] %}"
    "{{- '[THINK]' + message['reasoning_content'] + '[/THINK]' }}"
    "{%- endif %}"
    "{%- if 'content' in message and message['content'] %}{{- text(message['content']) }}{%- endif %}"
    "{%- if 'tool_calls' in message and message['tool_calls'] %}"
    "{%- for call in message['tool_calls'] %}"
    "{%- set fn = call['function'] if 'function' in call else call %}"
    "{%- set args = fn['arguments'] if 'arguments' in fn else (fn['input'] if 'input' in fn else {}) %}"
    "{{- '[TOOL_CALLS]' + fn['name'] + '[ARGS]' }}"
    "{%- if args is string %}{{- args }}{%- else %}{{- args | tojson }}{%- endif %}"
    "{%- endfor %}"
    "{%- endif %}"
    "{{- eos_token }}"
    "{%- elif message['role'] == 'tool' %}"
    "{{- '[TOOL_RESULTS]' + text(message['content']) + '[/TOOL_RESULTS]' }}"
    "{%- endif %}"
    "{%- endfor %}"
)


def byte_alphabet() -> list[str]:
    """GPT-2 byte-level alphabet: one printable character per byte value."""
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    table = {b: chr(b) for b in keep}
    extra = 0
    for b in range(256):
        if b not in table:
            table[b] = chr(256 + extra)
            extra += 1
    return [table[b] for b in range(256)]


def convert(tekken: dict) -> tuple[dict, dict]:
    cfg = tekken["config"]
    num_special = int(cfg["default_num_special_tokens"])
    alphabet = byte_alphabet()

    def text_of(raw: bytes) -> str:
        return "".join(alphabet[b] for b in raw)

    ranks: dict[bytes, int] = {}
    for entry in tekken["vocab"]:
        raw = base64.b64decode(entry["token_bytes"])
        if raw in ranks or int(entry["rank"]) != len(ranks):
            raise SystemExit(f"Unexpected vocab entry at rank {entry['rank']}.")
        ranks[raw] = len(ranks)
    if num_special + len(ranks) != int(cfg["default_vocab_size"]):
        raise SystemExit("Vocabulary size does not match the tokenizer config.")
    if any(bytes([b]) not in ranks for b in range(256)):
        raise SystemExit("Vocabulary does not cover every single byte.")

    vocab = {text_of(raw): num_special + rank for raw, rank in ranks.items()}
    merges: list[str] = []
    for raw in ranks:  # dict order is rank order
        if len(raw) < 2:
            continue
        splits = [(raw[:i], raw[i:]) for i in range(1, len(raw)) if raw[:i] in ranks and raw[i:] in ranks]
        if not splits:
            raise SystemExit(f"Token {raw!r} cannot be built from two smaller tokens.")
        splits.sort(key=lambda p: (ranks[p[0]], ranks[p[1]]))
        merges.extend(f"{text_of(a)} {text_of(b)}" for a, b in splits)

    specials = sorted(tekken["special_tokens"], key=lambda s: int(s["rank"]))
    added = []
    for s in specials:
        if s["token_str"] in vocab:
            raise SystemExit(f"Special token {s['token_str']!r} collides with a vocabulary entry.")
        added.append(
            {"id": int(s["rank"]), "content": s["token_str"], "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
        )
        vocab[s["token_str"]] = int(s["rank"])
    by_name = {s["token_str"]: int(s["rank"]) for s in specials}
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}
    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": cfg["pattern"]}, "behavior": "Isolated", "invert": False},
                byte_level,
            ],
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
            "special_tokens": {"<s>": {"id": "<s>", "ids": [by_name["<s>"]], "tokens": ["<s>"]}},
        },
        "decoder": byte_level,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    meta = {"bos": by_name["<s>"], "eos": by_name["</s>"], "pad": by_name["<pad>"], "merges": len(merges), "vocab": len(vocab), "version": cfg.get("version")}
    return tokenizer, meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, default=None, help="Directory holding tekken.json (default: NEMO_CKPT)")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "tokenizer")
    args = ap.parse_args(argv)
    checkpoint = args.checkpoint or (Path(os.environ["NEMO_CKPT"]) if os.environ.get("NEMO_CKPT") else None)
    if checkpoint is None or not (checkpoint / "tekken.json").is_file():
        raise SystemExit("Pass `--checkpoint <dir>` (or NEMO_CKPT) pointing at a directory with tekken.json.")
    tekken = json.loads((checkpoint / "tekken.json").read_text(encoding="utf-8"))
    tokenizer, meta = convert(tekken)
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write_text(args.out / "tokenizer.json", json.dumps(tokenizer, ensure_ascii=False) + "\n")
    config = {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "pad_token": "<pad>",
        "unk_token": "<unk>",
        "clean_up_tokenization_spaces": False,
        "model_max_length": 1048576,
        "tokenizer_class": "PreTrainedTokenizerFast",
        "chat_template": CHAT_TEMPLATE,
    }
    atomic_write_text(args.out / "tokenizer_config.json", json.dumps(config, indent=2) + "\n")
    # Sampling defaults follow the model card: temperature 1.0, top_p 1.0, min_p 0.005.
    generation = {"bos_token_id": meta["bos"], "eos_token_id": meta["eos"], "pad_token_id": meta["pad"], "temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
    atomic_write_text(args.out / "generation_config.json", json.dumps(generation, indent=2) + "\n")
    atomic_write_text(args.out / "chat_template.jinja", CHAT_TEMPLATE)
    print(json.dumps({"out": str(args.out), **meta}))


if __name__ == "__main__":
    main()
