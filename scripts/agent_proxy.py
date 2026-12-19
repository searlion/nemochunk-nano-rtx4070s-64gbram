#!/usr/bin/env python3
"""OpenAI-compatible tool calling in front of `kern-edge serve` for this model.

The model writes tool calls in Mistral's own format,

    [TOOL_CALLS]name[ARGS]{"json": "arguments"}[TOOL_CALLS]other[ARGS]{...}

which none of the runtime's declarative tool parsers describes, so the server
runs with `tool_parser = "none"` and returns that text as content. This proxy
sits between an agent and the server and does two things to
`POST /v1/chat/completions` (everything else is passed through untouched):

1. Replies: the tool-call text becomes structured `tool_calls` with
   `finish_reason = "tool_calls"`, for plain and for streamed replies.
2. Requests: an assistant turn this proxy produced earlier is put back exactly
   as the model wrote it (reasoning included), instead of as the client's
   re-serialised copy. The prompt of turn N+1 then starts with the very tokens
   the server already holds from turn N, so only the new tool result has to be
   ingested. Turns it does not recognise are forwarded as the client sent them.
3. Requests: text supplied by the client (messages, tool results, tool
   definitions) that spells one of the tokenizer's control tokens, such as
   `[INST]` or `<s>`, gets a zero-width space after its first character. The
   server tokenises the rendered prompt as one string, so without this a file
   or web page the agent reads could close its own tool result and open an
   instruction. Mistral's own tokenizer never maps user text to control tokens.
   The space is taken out again in the arguments of the model's tool calls, so
   a string it copies from a file (for an exact-match edit, say) is the file's.

Standard library only. Usage:

    kern-edge serve --target agent --port 8011 &
    python3 scripts/agent_proxy.py --upstream http://127.0.0.1:8011 --port 8012
    # point the agent at http://127.0.0.1:8012/v1
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import sys
import threading
from typing import Any
from urllib.parse import urlsplit
import uuid

TOOL_OPEN = "[TOOL_CALLS]"
ARGS_OPEN = "[ARGS]"
CHAT_PATH = "/v1/chat/completions"
# Every control token of the model's tokenizer (tekken.json, v15).
CONTROL_TOKEN = re.compile(
    r"</?s>|<unk>|<pad>|<SPECIAL_\d+>|\[/?(?:INST|AVAILABLE_TOOLS|TOOL_RESULTS|SYSTEM_PROMPT|THINK|MODEL_SETTINGS)\]"
    r"|\[(?:TOOL_CALLS|TOOL_CONTENT|ARGS|CALL_ID|IMG|IMG_BREAK|IMG_END|PREFIX|MIDDLE|SUFFIX|AUDIO|BEGIN_AUDIO)\]"
)
DEFUSED_TOKEN = re.compile(r"([\[<])(?:\u200b|\\u200[bB])([^\]>\u200b\\]{1,24}[\]>])")
HOP_HEADERS = {"connection", "keep-alive", "transfer-encoding", "content-length", "host", "accept-encoding", "te", "upgrade"}


def parse_call(block: str) -> tuple[str, str]:
    """`name[ARGS]{json}` -> (name, arguments as a JSON string).

    Arguments that are valid JSON are passed on byte for byte; a JSON value
    followed by stray text keeps only the value; anything else is passed on as
    written, for the client to report.
    """
    name, sep, args = block.partition(ARGS_OPEN)
    name, args = name.strip(), args.strip()
    if not sep or not args:
        return name, "{}"
    try:
        json.loads(args)
    except ValueError:
        try:
            _, end = json.JSONDecoder().raw_decode(args)
        except ValueError:
            return name, args
        return name, args[:end]
    return name, args


def split_tool_calls(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Visible content and the (name, arguments) calls of one complete reply."""
    content, sep, rest = text.partition(TOOL_OPEN)
    if not sep:
        return text, []
    return content, [parse_call(block) for block in rest.split(TOOL_OPEN) if block.strip()]


def new_call_id() -> str:
    return "call_" + uuid.uuid4().hex[:24]


def openai_calls(calls: list[tuple[str, str]], first_index: int = 0) -> list[dict[str, Any]]:
    return [
        {"index": first_index + i, "id": new_call_id(), "type": "function", "function": {"name": name, "arguments": rearm(args)}}
        for i, (name, args) in enumerate(calls)
    ]


class ToolCallStream:
    """Incremental `split_tool_calls` for a streamed reply.

    `feed` returns the content that is safe to show (text that could still turn
    out to be the start of `[TOOL_CALLS]` is held back) and the calls completed
    so far: a call is complete when the next one starts or the reply ends.
    """

    def __init__(self) -> None:
        self.raw = ""  # everything fed, for the turn memory
        self._pending = ""
        self._in_calls = False

    def feed(self, delta: str) -> tuple[str, list[tuple[str, str]]]:
        self.raw += delta
        self._pending += delta
        content = ""
        if not self._in_calls:
            head, sep, rest = self._pending.partition(TOOL_OPEN)
            if not sep:
                keep = 0
                for n in range(min(len(TOOL_OPEN) - 1, len(head)), 0, -1):
                    if TOOL_OPEN.startswith(head[-n:]):
                        keep = n
                        break
                self._pending = head[len(head) - keep :]
                return head[: len(head) - keep], []
            content, self._pending, self._in_calls = head, rest, True
        blocks = self._pending.split(TOOL_OPEN)
        self._pending = blocks[-1]
        return content, [parse_call(block) for block in blocks[:-1] if block.strip()]

    def finish(self) -> tuple[str, list[tuple[str, str]]]:
        pending, self._pending = self._pending, ""
        if not self._in_calls:
            return pending, []
        return "", [parse_call(pending)] if pending.strip() else []


class TurnMemory:
    """What the model actually wrote for the assistant turns this proxy returned.

    Keyed by every tool-call id of the turn, and by a hash of the visible content
    for turns without calls. Bounded; forgetting an entry only costs prefix reuse.
    """

    def __init__(self, capacity: int = 4096) -> None:
        self._items: OrderedDict[str, tuple[str, str]] = OrderedDict()
        self._capacity = capacity
        self._lock = threading.Lock()

    @staticmethod
    def content_key(content: str) -> str:
        return "text:" + hashlib.sha256(content.encode()).hexdigest()

    def remember(self, raw_content: str, reasoning: str, call_ids: list[str]) -> None:
        keys = call_ids or ([self.content_key(raw_content)] if reasoning else [])
        with self._lock:
            for key in keys:
                self._items[key] = (raw_content, reasoning)
                self._items.move_to_end(key)
            while len(self._items) > self._capacity:
                self._items.popitem(last=False)

    def recall(self, key: str) -> tuple[str, str] | None:
        with self._lock:
            return self._items.get(key)


def defuse(value: Any) -> Any:
    """Copy of a JSON value in which no string spells a control token (keys are left alone)."""
    if isinstance(value, str):
        return CONTROL_TOKEN.sub(lambda m: m.group(0)[0] + "\u200b" + m.group(0)[1:], value)
    if isinstance(value, list):
        return [defuse(v) for v in value]
    if isinstance(value, dict):
        return {k: defuse(v) for k, v in value.items()}
    return value


def rearm(text: str) -> str:
    """Undo `defuse` in tool-call arguments, so a string the model copies from what it read matches the original."""

    def fix(m: re.Match[str]) -> str:
        token = m.group(1) + m.group(2)
        return token if CONTROL_TOKEN.fullmatch(token) else m.group(0)

    return DEFUSED_TOKEN.sub(fix, text)


def message_text(content: Any) -> str | None:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return None


def restore_turns(messages: list[Any], memory: TurnMemory) -> list[int]:
    """Put remembered assistant turns back as the model wrote them; returns their indices."""
    restored: list[int] = []
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        calls = msg.get("tool_calls") or []
        if calls:
            # Only if the client still presents the whole turn: the same calls, all of them.
            ids = [str(c.get("id")) for c in calls if isinstance(c, dict)]
            found = memory.recall(ids[0]) if len(ids) == len(calls) else None
            if found is None or any(memory.recall(k) != found for k in ids) or len(split_tool_calls(found[0])[1]) != len(ids):
                continue
            raw, reasoning = found
            turn: dict[str, Any] = {"role": "assistant", "content": raw}
        else:
            text = message_text(msg.get("content"))
            found = memory.recall(TurnMemory.content_key(text)) if text and not msg.get("reasoning_content") else None
            if found is None:
                continue
            raw, reasoning = found
            turn = {"role": "assistant", "content": raw}
        if reasoning:
            turn["reasoning_content"] = reasoning
        messages[i] = turn
        restored.append(i)
    return restored


def prepare_request(request: dict[str, Any], memory: TurnMemory) -> int:
    """Restore the model's own turns, defuse everything else; returns the number restored."""
    messages = request.get("messages")
    if not isinstance(messages, list):
        return 0
    restored = set(restore_turns(messages, memory))
    for i, msg in enumerate(messages):
        if i not in restored:
            messages[i] = defuse(msg)
    if "tools" in request:
        request["tools"] = defuse(request["tools"])
    return len(restored)


def rewrite_completion(doc: dict[str, Any], memory: TurnMemory) -> dict[str, Any]:
    """Turn tool-call text into `tool_calls` in a complete (non-streamed) reply."""
    for choice in doc.get("choices") or []:
        msg = choice.get("message") if isinstance(choice, dict) else None
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
            continue
        raw = msg["content"]
        content, calls = split_tool_calls(raw)
        ids: list[str] = []
        if calls:
            msg["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in openai_calls(calls)]
            ids = [c["id"] for c in msg["tool_calls"]]
            msg["content"] = content if content.strip() else None
            if choice.get("finish_reason") in ("stop", None):
                choice["finish_reason"] = "tool_calls"
        memory.remember(raw, msg.get("reasoning_content") or "", ids)
    return doc


class StreamRewriter:
    """Rewrites the `data:` events of a streamed chat completion, one at a time."""

    def __init__(self, memory: TurnMemory) -> None:
        self._memory = memory
        self._parser = ToolCallStream()
        self._reasoning = ""
        self._call_ids: list[str] = []
        self._template: dict[str, Any] = {}

    def _chunk(self, delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
        return {**self._template, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    def _emit(self, content: str, calls: list[tuple[str, str]]) -> list[dict[str, Any]]:
        out = []
        if content:
            out.append(self._chunk({"content": content}))
        if calls:
            made = openai_calls(calls, first_index=len(self._call_ids))
            self._call_ids += [c["id"] for c in made]
            out.append(self._chunk({"tool_calls": made}))
        return out

    def event(self, doc: dict[str, Any]) -> list[dict[str, Any]]:
        """Events to send in place of one upstream event."""
        choices = doc.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return [doc]  # e.g. the trailing usage event
        self._template = {k: v for k, v in doc.items() if k not in ("choices", "usage")}
        choice = choices[0]
        delta = dict(choice.get("delta") or {})
        if isinstance(delta.get("reasoning_content"), str):
            self._reasoning += delta["reasoning_content"]
        out: list[dict[str, Any]] = []
        text = delta.pop("content", None)
        if delta:  # role, reasoning: unchanged, ahead of any content
            out.append({**doc, "choices": [{**choice, "delta": delta, "finish_reason": None}]})
        if isinstance(text, str):
            out += self._emit(*self._parser.feed(text))
        finish = choice.get("finish_reason")
        if finish is not None:
            out += self._emit(*self._parser.finish())
            self._memory.remember(self._parser.raw, self._reasoning, self._call_ids)
            if self._call_ids and finish == "stop":
                finish = "tool_calls"
            last = self._chunk({}, finish)
            if "usage" in doc:
                last["usage"] = doc["usage"]
            out.append(last)
        return out


def make_handler(upstream: str, memory: TurnMemory, timeout: float, verbose: bool) -> type[BaseHTTPRequestHandler]:
    target = urlsplit(upstream)
    if target.scheme != "http" or not target.hostname:
        raise SystemExit(f"`--upstream` must be an http://host:port URL, got {upstream!r}.")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            if verbose:
                sys.stderr.write("agent_proxy: " + fmt % args + "\n")

        def _reply(self, status: int, headers: list[tuple[str, str]], body: bytes) -> None:
            self.send_response(status)
            for key, value in headers:
                if key.lower() not in HOP_HEADERS:
                    self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _forward(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            is_chat = self.command == "POST" and urlsplit(self.path).path == CHAT_PATH
            streaming = False
            if is_chat:
                try:
                    request = json.loads(body)
                    restored = prepare_request(request, memory)
                    streaming = bool(request.get("stream"))
                    body = json.dumps(request, ensure_ascii=False).encode()
                    self.log_message("chat request: %d messages, %d turns restored", len(request.get("messages") or []), restored)
                except (ValueError, AttributeError):
                    is_chat = False  # not ours to interpret: let the server answer it
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_HEADERS}
            conn = http.client.HTTPConnection(target.hostname, target.port or 80, timeout=timeout)
            try:
                conn.request(self.command, self.path, body=body or None, headers=headers)
                resp = conn.getresponse()
                if not (is_chat and resp.status == 200):
                    self._reply(resp.status, resp.getheaders(), resp.read())
                elif not streaming:
                    doc = rewrite_completion(json.loads(resp.read()), memory)
                    self._reply(200, [("Content-Type", "application/json")], json.dumps(doc, ensure_ascii=False).encode())
                else:
                    self._stream(resp)
            except (OSError, http.client.HTTPException, ValueError) as exc:
                self.log_message("upstream error: %s", exc)
                if not self.wfile.closed:
                    try:
                        self._reply(502, [("Content-Type", "application/json")], json.dumps({"error": {"message": f"upstream: {exc}", "type": "proxy_error"}}).encode())
                    except OSError:
                        pass
            finally:
                conn.close()

        def _stream(self, resp: http.client.HTTPResponse) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            rewriter = StreamRewriter(memory)
            while True:
                line = resp.readline()
                if not line:
                    break
                text = line.decode("utf-8", "replace").rstrip("\r\n")
                if not text.startswith("data:"):
                    if text:  # comments and other fields; event separators are re-added below
                        self.wfile.write(line)
                    continue
                payload = text[5:].strip()
                try:
                    events = rewriter.event(json.loads(payload)) if payload != "[DONE]" else None
                except ValueError:
                    events = None
                if events is None:
                    self.wfile.write(b"data: " + payload.encode() + b"\n\n")
                else:
                    for event in events:
                        self.wfile.write(b"data: " + json.dumps(event, ensure_ascii=False).encode() + b"\n\n")
                self.wfile.flush()

        do_GET = do_POST = do_DELETE = do_PUT = do_OPTIONS = _forward

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--upstream", default="http://127.0.0.1:8011", help="`kern-edge serve` base URL")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8012)
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds to wait on the server")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.upstream, TurnMemory(), args.timeout, args.verbose))
    server.daemon_threads = True
    print(f"agent_proxy: http://{args.host}:{args.port} -> {args.upstream}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
