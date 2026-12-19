#!/usr/bin/env python3
"""Parity of chat_template.jinja with Mistral's own rendering of conversations.

Renders agent-style conversations (system prompt, tools, reasoning, tool calls,
tool results) with the converted template and tokenizer, and requires the same
token ids as `mistral_common` produces for the same request. Needs
`mistral-common`, `jinja2` and `tokenizers`; none is a runtime dependency:

    uv run --no-project --with mistral-common --with jinja2 --with "tokenizers==0.22.1" \
        python tests/tokenizer/check_chat_template.py --checkpoint <dir>

`tojson` here is Python's `json.dumps(ensure_ascii=False)`, which is what the
server's filter reproduces. The server parses request JSON into sorted maps, so
through the server the keys inside a tool's `parameters` and a call's
`arguments` come out in alphabetical order; this check uses the caller's order.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import jinja2
from mistral_common.protocol.instruct.messages import AssistantMessage, SystemMessage, TextChunk, ThinkChunk, ToolMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from agent_proxy import CONTROL_TOKEN, defuse  # noqa: E402

TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {
        "type": "function",
        "function": {
            "name": "run",
            "description": 'Run "a" shell <command>\nwith é & more',
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}, "timeout": {"type": "integer", "default": 30}}, "required": ["cmd"], "additionalProperties": False},
        },
    },
]


def call(cid: str, name: str, args: dict) -> dict:
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


SYSTEM = {"role": "system", "content": "You are a coding agent.\nUse the tools."}
LOOP = [
    {"role": "user", "content": "What is in a.txt?"},
    {"role": "assistant", "reasoning_content": "I should read it.", "content": "Let me look.", "tool_calls": [call("abc123XYZ", "read_file", {"path": "a.txt"})]},
    {"role": "tool", "tool_call_id": "abc123XYZ", "content": "hello world\n"},
    {"role": "assistant", "content": "It says hello world."},
    {"role": "user", "content": "Now list files and read b.txt — «é» 中文 😀"},
    {"role": "assistant", "content": None, "tool_calls": [call("c1aaaaaaa", "run", {"cmd": "ls -la | head", "timeout": 5}), call("c2aaaaaaa", "read_file", {"path": "b.txt"})]},
    {"role": "tool", "tool_call_id": "c1aaaaaaa", "content": "a.txt\nb.txt"},
    {"role": "tool", "tool_call_id": "c2aaaaaaa", "content": '{"text": "bee", "n": [1, 2]}'},
    {"role": "assistant", "reasoning_content": "done", "content": "Two files; b.txt says bee."},
    {"role": "user", "content": [{"type": "text", "text": "thanks, "}, {"type": "text", "text": "one more"}]},
]
CASES: list[tuple[str, list[dict], dict]] = [
    ("plain user", LOOP[:1], {}),
    ("system", [SYSTEM, *LOOP[:1]], {}),
    ("tools, no system", LOOP[:1], {"tools": TOOLS}),
    ("effort low", [SYSTEM, *LOOP[:1]], {"tools": TOOLS, "reasoning_effort": "low"}),
    ("later system message", [SYSTEM, LOOP[0], {"role": "system", "content": "Be brief."}, LOOP[4]], {"tools": TOOLS}),
] + [(f"agent loop, {n} messages", [SYSTEM, *LOOP[:n]], {"tools": TOOLS}) for n in range(1, len(LOOP) + 1) if LOOP[n - 1]["role"] != "assistant"]


def to_mistral(msg: dict):
    role, content = msg["role"], msg.get("content")
    if isinstance(content, list):
        content = "".join(p["text"] for p in content)
    if role == "system":
        return SystemMessage(content=content)
    if role == "user":
        return UserMessage(content=content)
    if role == "tool":
        return ToolMessage(content=content, tool_call_id=msg["tool_call_id"])
    chunks = []
    if msg.get("reasoning_content"):
        chunks.append(ThinkChunk(thinking=msg["reasoning_content"]))
    if content:
        chunks.append(TextChunk(text=content))
    calls = [ToolCall(id=c["id"], function=FunctionCall(name=c["function"]["name"], arguments=c["function"]["arguments"])) for c in msg.get("tool_calls", [])]
    return AssistantMessage(content=chunks or None, tool_calls=calls or None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path, help="directory holding tekken.json")
    ap.add_argument("--tokenizer", type=Path, default=ROOT / "artifacts" / "tokenizer")
    args = ap.parse_args()
    reference = MistralTokenizer.from_file(str(args.checkpoint / "tekken.json"))
    converted = Tokenizer.from_file(str(args.tokenizer / "tokenizer.json"))
    env = jinja2.Environment()
    env.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
    template = env.from_string((args.tokenizer / "chat_template.jinja").read_text())
    failed = 0
    for name, messages, extra in CASES:
        tools = extra.get("tools")
        request = ChatCompletionRequest(
            messages=[to_mistral(m) for m in messages],
            tools=[Tool(function=Function(**t["function"])) for t in tools] if tools else None,
            reasoning_effort=extra.get("reasoning_effort"),
        )
        want = reference.encode_chat_completion(request)
        text = template.render(messages=messages, bos_token="<s>", eos_token="</s>", **extra)
        got = converted.encode(text, add_special_tokens=False).ids
        ok = got == list(want.tokens)
        failed += not ok
        print(f"  {name}: {len(got)} tokens {'PASS' if ok else 'FAIL'}")
        if not ok:
            print(f"    template: {text!r}\n    mistral:  {want.text!r}")
    # The proxy's pattern covers every control token, and defused text holds none.
    vocab = json.loads((args.tokenizer / "tokenizer.json").read_text())["added_tokens"]
    control = {t["content"]: t["id"] for t in vocab if t.get("special")}
    missed = [name for name in control if not CONTROL_TOKEN.fullmatch(name)]
    ids = converted.encode(defuse(" ".join(control)), add_special_tokens=False).ids
    leaked = sorted(set(ids) & set(control.values()))
    ok = not missed and not leaked
    failed += not ok
    print(f"  control tokens: {len(control)} names, {len(missed)} not matched by the proxy, {len(leaked)} surviving defusal {'PASS' if ok else 'FAIL'}")
    print(f"chat template parity: {'PASS' if not failed else 'FAIL'} ({len(CASES) - failed}/{len(CASES)} conversations)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
