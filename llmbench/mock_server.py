"""Minimal OpenAI-compatible streaming server used by `bench.py selftest`.

mode="oracle"  -> answers every benchmark item correctly (pipeline must score 100%)
mode="garbage" -> answers nonsense (pipeline must score ~0 and not crash)
mode="near_miss" -> well-formatted answers that are slightly wrong (scoring must not be lenient)
mode="overthink" -> coding prompts get a reply that spends the whole max_tokens budget reasoning (a cut-off
                    asm draft for assembly tasks, a repeating loop for Python ones) and no answer; the
                    out-of-budget follow-up then gets the reference solution

Emulates: reasoning_content deltas, usage (stream_options.include_usage), llama-server style
`timings`, max_tokens truncation, prefix caching keyed by cache_salt, and a context limit.
start(..., api_key=..., models=[...]) emulates an oMLX-style server: bearer key required on
/v1/*, OpenAI-shaped 401 bodies, and a custom /v1/models list.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .suites import coding, legal, medical, speed

CONTEXT = 32768


class _State:
    mode = "oracle"
    seen: set = set()
    lock = threading.Lock()
    token_delay = 0.0004
    prefill_delay_per_tok = 0.00002
    api_key: str | None = None
    models: list | None = None
    budget_msgs: list = []        # overthink mode: out-of-budget follow-ups received
    max_full_budget_msgs = 0      # most un-collapsed out-of-budget follow-ups seen in one request


def _overthink(messages, budget: int) -> list | None:
    """Reasoning pieces that use up the whole budget, or None if this request should be answered normally."""
    last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    full = [m["content"] for m in messages if m["role"] == "user" and m["content"].startswith(coding.BUDGET_PREFIX)
            and m["content"] != coding._OLD_BUDGET]
    with _State.lock:
        _State.max_full_budget_msgs = max(_State.max_full_budget_msgs, len(full))
    if last_user.startswith(coding.BUDGET_PREFIX):
        with _State.lock:
            _State.budget_msgs.append(last_user)
        return None
    first_user = next((m["content"] for m in messages if m["role"] == "user"), "")
    task = next((t for t in coding.load_tasks() if t.PROMPT.strip() in first_user), None)
    if task is None:
        return None
    if coding.is_asm(task):   # plausible planning, then a full draft that the budget cuts off mid-way
        text = "Plan: restate the spec.\n" + task.PROMPT.strip() + "\n\nDraft:\n```asm\n" + task.REFERENCE.strip()
    else:                     # stuck re-checking the same thing
        text = "Wait, let me re-check the order of the units once more before writing anything. " * 400
    n = len(text)   # exactly `budget` pieces, so the answer gets no room at all
    return [text[i * n // budget:(i + 1) * n // budget] for i in range(budget)]


def _answer(messages) -> str:
    if _State.mode == "garbage":
        return "I am not sure. Possibly something else entirely."
    if _State.mode == "near_miss":   # well-formatted, plausible, wrong: scoring must give ~0
        for fn in (medical.oracle, legal.oracle):
            out = fn(messages, wrong=True)
            if out is not None:
                return out
        return "OK"
    for fn in (speed.oracle, coding.oracle, medical.oracle, legal.oracle):
        out = fn(messages)
        if out is not None:
            return out
    return "OK"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # silence
        pass

    def _json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self) -> bool:
        if _State.api_key is None:
            return True
        auth = self.headers.get("Authorization", "")
        sent = auth[7:] if auth.startswith("Bearer ") else self.headers.get("x-api-key")
        if sent == _State.api_key:
            return True
        msg = "API key required" if sent is None else "Invalid API key"
        self._json(401, {"error": {"message": msg, "type": "authentication_error", "param": None, "code": None}})
        return False

    def do_GET(self):
        if not self._authorized():
            return
        if self.path.rstrip("/").endswith("/models"):
            data = _State.models or [{"id": "mock-model", "object": "model", "context_length": CONTEXT}]
            self._json(200, {"object": "list", "data": data})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        if not self._authorized():
            return
        if not self.path.rstrip("/").endswith("/chat/completions"):
            return self._json(404, {"error": "not found"})
        msgs = body.get("messages", [])
        prompt_chars = sum(len(m.get("content", "")) for m in msgs)
        prompt_tokens = max(1, prompt_chars // 4)
        if prompt_tokens > CONTEXT:
            return self._json(400, {"error": {"message": "context length exceeded"}})
        key = hashlib.sha256((str(body.get("cache_salt")) + json.dumps(msgs)).encode()).hexdigest()
        with _State.lock:
            cached = key in _State.seen and body.get("cache_salt") is not None
            _State.seen.add(key)
        cached_tokens = prompt_tokens - 8 if cached else 0
        answer = _answer(msgs)
        reasoning = ["Let me ", "think ", "about ", "this."]
        toks = [answer[i:i + 4] for i in range(0, len(answer), 4)]
        budget = max(1, int(body.get("max_tokens", 1 << 30)))
        if _State.mode == "overthink":
            reasoning = _overthink(msgs, budget) or reasoning
        finish = "stop"
        if len(reasoning) + len(toks) > budget:
            toks = toks[: max(0, budget - len(reasoning))]
            finish = "length"

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        t0 = time.perf_counter()
        time.sleep((prompt_tokens - cached_tokens) * _State.prefill_delay_per_tok)
        t_first = time.perf_counter()

        def send(obj):
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            self.wfile.flush()

        base = {"id": "mock", "object": "chat.completion.chunk", "model": "mock-model"}
        for r in reasoning:
            send({**base, "choices": [{"index": 0, "delta": {"reasoning_content": r}, "finish_reason": None}]})
            if len(reasoning) < 64:
                time.sleep(_State.token_delay)
        for t in toks:
            send({**base, "choices": [{"index": 0, "delta": {"content": t}, "finish_reason": None}]})
            time.sleep(_State.token_delay)
        t_end = time.perf_counter()
        n_out = len(reasoning) + len(toks)
        timings = {"prompt_n": prompt_tokens, "cache_n": cached_tokens, "predicted_n": n_out,
                   "prompt_ms": (t_first - t0) * 1000, "predicted_ms": (t_end - t_first) * 1000,
                   "prompt_per_second": (prompt_tokens - cached_tokens) / max(1e-6, t_first - t0),
                   "predicted_per_second": n_out / max(1e-6, t_end - t_first)}
        send({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "timings": timings})
        if (body.get("stream_options") or {}).get("include_usage"):
            send({**base, "choices": [], "usage": {
                "prompt_tokens": prompt_tokens, "completion_tokens": n_out, "total_tokens": prompt_tokens + n_out,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
                "completion_tokens_details": {"reasoning_tokens": len(reasoning)}}})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True


def start(mode: str = "oracle", port: int = 0, api_key: str | None = None, models: list | None = None):
    _State.mode = mode
    _State.seen = set()
    _State.budget_msgs = []
    _State.max_full_budget_msgs = 0
    _State.api_key = api_key
    _State.models = models
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.daemon_threads = True
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"
