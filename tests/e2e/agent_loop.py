#!/usr/bin/env python3
"""End-to-end agent loop: tool calls over a long, growing context.

Builds a small workspace (a long log, an error catalogue, a config file), then
lets the model work a task that needs several tool calls through the
OpenAI-compatible endpoint (`scripts/agent_proxy.py` in front of
`kern-edge serve`). The tools only read files inside that workspace. Reports,
per turn, the prompt size, how much of it the server reused from the previous
turn, and the time taken; passes when the final answer names the right config
key and a workable value. Standard library only.

    python3 tests/e2e/agent_loop.py --base-url http://127.0.0.1:8012/v1 [--out result.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import tempfile
import time
import urllib.request

TOOLS = [
    {"type": "function", "function": {"name": "list_files", "description": "List every file in the workspace with its size in lines.", "parameters": {"type": "object", "properties": {}}}},
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a workspace file. Returns the lines from `start` (1-based) for `count` lines, each prefixed with its line number.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer"}, "count": {"type": "integer"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Find lines containing `text` (case-sensitive) in all workspace files. Returns path:line: content.",
            "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        },
    },
]
SYSTEM = "You are an operations agent working in a workspace of files. Use the tools to investigate before answering; do not guess. When you know the answer, reply with a short final answer and no tool call."
TASK = (
    "The service went down last night. Work out from logs/app.log which error took it down, look that error code up in "
    "docs/errors.md, and tell me exactly which key in config/settings.toml has to change and to what value."
)


def build_workspace(root: Path, log_lines: int, seed: int = 7) -> dict[str, int]:
    """Writes the files; returns the facts the answer must contain."""
    rng = random.Random(seed)
    workers, pool = 48, 16
    (root / "logs").mkdir()
    (root / "docs").mkdir()
    (root / "config").mkdir()
    parts = ["auth", "billing", "cache", "ingest", "router", "scheduler", "search", "storage"]
    lines, crash_at = [], log_lines - 37
    for i in range(log_lines):
        stamp = f"2026-03-14T{(i // 3600) % 24:02d}:{(i // 60) % 60:02d}:{i % 60:02d}Z"
        if i == crash_at:
            lines.append(f"{stamp} FATAL db: E4172 while serving request {rng.randrange(10**6)}; shutting down workers")
        elif i > crash_at:
            lines.append(f"{stamp} INFO  supervisor: worker {rng.randrange(workers)} exited, restart suppressed")
        elif rng.random() < 0.04:
            lines.append(f"{stamp} WARN  {rng.choice(parts)}: retry {rng.randrange(1, 4)} after W{rng.randrange(1000, 4000)} ({rng.randrange(5, 900)} ms)")
        else:
            lines.append(f"{stamp} INFO  {rng.choice(parts)}: handled request {rng.randrange(10**6)} in {rng.randrange(1, 250)} ms")
    (root / "logs" / "app.log").write_text("\n".join(lines) + "\n")
    causes = ["disk quota reached", "certificate expired", "upstream timeout", "schema mismatch", "rate limit exceeded", "leader election lost", "checksum failure", "queue overflow"]
    fixes = ["raise `storage.quota_gb`", "renew via `tls.cert_path`", "raise `router.timeout_ms`", "run the migration tool", "raise `limits.rps`", "check `cluster.peers`", "re-sync the replica", "raise `ingest.queue_depth`"]
    entries = []
    for code in sorted(rng.sample(range(4000, 4400), 90) + [4172]):
        if code == 4172:
            entries.append("## E4172\nConnection pool exhausted: every database connection is held by a worker. Fix: set `pool.max_connections` to at least the value of `server.workers` plus 4 spare.\n")
        else:
            j = rng.randrange(len(causes))
            entries.append(f"## E{code}\n{causes[j].capitalize()}. Fix: {fixes[j]}.\n")
    (root / "docs" / "errors.md").write_text("# Error catalogue\n\n" + "\n".join(entries))
    (root / "config" / "settings.toml").write_text(
        f'[server]\nworkers = {workers}\nport = 8443\n\n[pool]\nmax_connections = {pool}\nidle_timeout_s = 30\n\n[router]\ntimeout_ms = 1500\n\n[limits]\nrps = 200\n'
    )
    (root / "README.md").write_text("Service workspace. Logs are in logs/, the error catalogue in docs/errors.md, configuration in config/settings.toml.\n")
    return {"min_value": workers + 4}


def run_tool(root: Path, name: str, args: dict) -> str:
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if name == "list_files":
        return "\n".join(f"{p.relative_to(root)} ({len(p.read_text().splitlines())} lines)" for p in files)
    if name == "read_file":
        path = (root / str(args.get("path", ""))).resolve()
        if root.resolve() not in path.parents or not path.is_file():
            return f"error: no such file: {args.get('path')}"
        lines = path.read_text().splitlines()
        start = max(int(args.get("start") or 1), 1)
        count = int(args.get("count") or len(lines))
        return "\n".join(f"{start + i}: {line}" for i, line in enumerate(lines[start - 1 : start - 1 + count])) or "(no lines in that range)"
    if name == "search":
        text = str(args.get("text", ""))
        if not text:
            return "error: `text` is empty"
        hits = [f"{p.relative_to(root)}:{n}: {line}" for p in files for n, line in enumerate(p.read_text().splitlines(), 1) if text in line]
        return "\n".join(hits[:200]) + (f"\n... {len(hits) - 200} more" if len(hits) > 200 else "") if hits else "no matches"
    return f"error: unknown tool {name}"


def chat(base_url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8012/v1")
    ap.add_argument("--model", default="nemochonk")
    ap.add_argument("--log-lines", type=int, default=600, help="length of the log the agent has to read (about 25 tokens a line)")
    ap.add_argument("--no-search", action="store_true", help="withhold the search tool, so the log has to be read into the context")
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--reasoning-effort", default=None, help="low | high | max (template default: high)")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    turns, answer = [], ""
    with tempfile.TemporaryDirectory(prefix="agent-loop-") as tmp:
        root = Path(tmp)
        facts = build_workspace(root, args.log_lines)
        tools = [t for t in TOOLS if not (args.no_search and t["function"]["name"] == "search")]
        messages: list[dict] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASK}]
        for turn in range(args.max_turns):
            payload = {"model": args.model, "messages": messages, "tools": tools, "temperature": 0, "max_tokens": args.max_tokens}
            if args.reasoning_effort:
                payload["reasoning_effort"] = args.reasoning_effort
            t0 = time.perf_counter()
            doc = chat(args.base_url, payload, args.timeout)
            seconds = time.perf_counter() - t0
            choice, usage = doc["choices"][0], doc.get("usage", {})
            msg = choice["message"]
            calls = msg.get("tool_calls") or []
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            row = {
                "turn": turn,
                "prompt_tokens": usage.get("prompt_tokens"),
                "cached_tokens": cached,
                "new_prompt_tokens": (usage.get("prompt_tokens") or 0) - cached,
                "completion_tokens": usage.get("completion_tokens"),
                "seconds": round(seconds, 2),
                "calls": [f"{c['function']['name']}({c['function']['arguments']})" for c in calls],
                "finish_reason": choice.get("finish_reason"),
            }
            turns.append(row)
            print(json.dumps(row), flush=True)
            # The client keeps only what the OpenAI format carries: content and tool calls.
            messages.append({"role": "assistant", "content": msg.get("content"), **({"tool_calls": calls} if calls else {})})
            if not calls:
                answer = msg.get("content") or ""
                break
            for call in calls:
                try:
                    result = run_tool(root, call["function"]["name"], json.loads(call["function"]["arguments"]))
                except (ValueError, TypeError) as exc:
                    result = f"error: bad arguments: {exc}"
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})

    numbers = [int(n) for n in re.findall(r"\b\d{2,4}\b", answer)]
    ok = "max_connections" in answer and any(facts["min_value"] <= n <= 4096 for n in numbers)
    total_prompt = sum(t["prompt_tokens"] or 0 for t in turns)
    summary = {
        "pass": ok,
        "turns": len(turns),
        "tool_calls": sum(len(t["calls"]) for t in turns),
        "final_prompt_tokens": turns[-1]["prompt_tokens"] if turns else 0,
        "cached_share": round(sum(t["cached_tokens"] for t in turns) / total_prompt, 4) if total_prompt else 0.0,
        "seconds": round(sum(t["seconds"] for t in turns), 1),
        "completion_tokens": sum(t["completion_tokens"] or 0 for t in turns),
        "answer": answer,
    }
    print(json.dumps(summary, ensure_ascii=False))
    if args.out:
        args.out.write_text(json.dumps({**summary, "rows": turns}, indent=1, ensure_ascii=False) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
