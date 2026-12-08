"""OpenAI-compatible streaming chat client that records precise timing.

Works with Splash, oMLX, llama-server, LM Studio, Ollama (/v1), vLLM, MLX servers, etc.
Only the standard library is used.

Timing model (all times from time.perf_counter on the client):
  t_request      request sent
  t_first_token  first streamed token of any kind (reasoning or answer)  -> TTFT
  t_first_content first *answer* token (after any reasoning)            -> TTFA
  t_last_token   last streamed token
  t_done         stream closed

  decode tok/s  = (completion_tokens - 1) / (t_last_token - t_first_token)
  prefill tok/s = uncached prompt tokens / TTFT   (includes HTTP + queue overhead)

When the server reports a llama-server style `timings` object (Splash and
llama-server do), or oMLX's per-second fields in `usage`, the server-side
prompt/decode rates are recorded too.

API keys: --api-key, else $LLMBENCH_API_KEY, $OMLX_API_KEY, $OPENAI_API_KEY. If a
loopback server answers 401 and no key was given, the main key in oMLX's
settings file ($OMLX_BASE_PATH or ~/.omlx, settings.json -> auth.api_key) is tried.
"""
from __future__ import annotations

import json
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

API_KEY_ENV = ("LLMBENCH_API_KEY", "OMLX_API_KEY", "OPENAI_API_KEY")
# Entries in /v1/models that can't serve chat (oMLX also lists embedding models, rerankers, TTS).
_NON_CHAT_TYPES = ("embed", "rerank", "tts", "stt", "audio", "speech", "transcri")


def api_key_from_env(explicit: str | None = None) -> tuple[str | None, str | None]:
    """Return (key, where it came from). The key itself is never logged."""
    if explicit:
        return explicit, "--api-key"
    for name in API_KEY_ENV:
        if os.environ.get(name):
            return os.environ[name], f"${name}"
    return None, None


def omlx_settings_key() -> tuple[str | None, Path]:
    """The main API key from oMLX's settings file, if there is one."""
    base = Path(os.environ.get("OMLX_BASE_PATH") or Path.home() / ".omlx").expanduser()
    path = base / "settings.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, path
    auth = data.get("auth") if isinstance(data, dict) and isinstance(data.get("auth"), dict) else {}
    key = auth.get("api_key")
    return (key if isinstance(key, str) and key.strip() else None), path


def is_loopback(url: str) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "::1") or host.endswith(".localhost")


def _http_error_detail(e: urllib.error.HTTPError) -> str:
    try:
        raw = e.read().decode("utf-8", errors="replace")[:1500]
    except Exception:  # noqa: BLE001
        raw = ""
    try:
        obj = json.loads(raw)
        err = obj.get("error", obj.get("detail"))
        if isinstance(err, dict):
            err = err.get("message")
        if err:
            return str(err)
    except (ValueError, AttributeError):
        pass
    return raw.strip() or str(e.reason)


@dataclass
class ChatResult:
    content: str = ""
    reasoning: str = ""
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    cached_tokens: int | None = None
    token_source: str = "estimate"  # usage | timings | estimate
    t_request: float = 0.0
    t_first_token: float | None = None
    t_first_content: float | None = None
    t_last_token: float | None = None
    t_done: float = 0.0
    chunks: int = 0
    server_timings: dict | None = None
    error: str | None = None
    streamed: bool = True

    # ---- derived metrics -------------------------------------------------
    @property
    def ttft(self) -> float | None:
        if self.t_first_token is None:
            return None
        return self.t_first_token - self.t_request

    @property
    def ttfa(self) -> float | None:
        if self.t_first_content is None:
            return None
        return self.t_first_content - self.t_request

    @property
    def total_time(self) -> float:
        return self.t_done - self.t_request

    @property
    def gen_tokens(self) -> int:
        if self.completion_tokens is not None:
            return self.completion_tokens
        # Fallback estimate: one token per streamed chunk, or ~4 chars/token.
        text_len = len(self.content) + len(self.reasoning)
        return max(self.chunks, round(text_len / 4))

    @property
    def decode_tps(self) -> float | None:
        n = self.gen_tokens
        if self.t_first_token is None or self.t_last_token is None or n < 2:
            return None
        dt = self.t_last_token - self.t_first_token
        if dt <= 0:
            return None
        return (n - 1) / dt

    @property
    def prefill_tps(self) -> float | None:
        if self.prompt_tokens is None or not self.ttft:
            return None
        uncached = self.prompt_tokens - (self.cached_tokens or 0)
        if uncached <= 0:
            return None
        return uncached / self.ttft

    @property
    def e2e_tps(self) -> float | None:
        if self.total_time <= 0:
            return None
        return self.gen_tokens / self.total_time

    @property
    def server_decode_tps(self) -> float | None:
        t = self.server_timings or {}
        v = t.get("predicted_per_second")
        return float(v) if isinstance(v, (int, float)) else None

    @property
    def server_prefill_tps(self) -> float | None:
        t = self.server_timings or {}
        v = t.get("prompt_per_second")
        return float(v) if isinstance(v, (int, float)) else None

    def metrics(self) -> dict:
        def r(x, n=3):
            return None if x is None else round(x, n)

        return {
            "ttft_s": r(self.ttft),
            "ttfa_s": r(self.ttfa),
            "total_s": r(self.total_time),
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.gen_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "token_source": self.token_source,
            "decode_tps": r(self.decode_tps, 2),
            "prefill_tps": r(self.prefill_tps, 1),
            "e2e_tps": r(self.e2e_tps, 2),
            "server_decode_tps": r(self.server_decode_tps, 2),
            "server_prefill_tps": r(self.server_prefill_tps, 1),
            "finish_reason": self.finish_reason,
            "error": self.error,
        }


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)


def _split_inline_thinking(res: ChatResult) -> None:
    """Some servers put reasoning inline in `content` as <think>...</think>."""
    c = res.content
    if "</think>" not in c:
        return
    if "<think>" in c:
        inner = "\n".join(m.group(1) for m in _THINK_RE.finditer(c))
        rest = _THINK_RE.sub("", c)
        if "</think>" in rest:  # unbalanced; fall through to split below
            c = rest
        else:
            res.reasoning = (res.reasoning + "\n" + inner).strip()
            res.content = rest.strip()
            return
    # Template opened <think> in the prompt; content holds "...reasoning</think>answer"
    head, _, tail = c.rpartition("</think>")
    res.reasoning = (res.reasoning + "\n" + head).strip()
    res.content = tail.strip()


def normalize_base_url(url: str) -> str:
    url = url.rstrip("/")
    if not re.search(r"/v\d+$", url):
        url += "/v1"
    return url


class Client:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str | None = None,
        api_key: str | None = None,
        api_key_source: str | None = None,
        timeout: float = 1800.0,
        temperature: float | None = 0.0,
        seed: int | None = 1234,
        reasoning_effort: str | None = None,
        extra_body: dict | None = None,
        log=print,
    ):
        self.base_url = normalize_base_url(base_url)
        self.model = model
        self.api_key = api_key
        self.api_key_source = api_key_source if api_key else None
        self.timeout = timeout
        self.temperature = temperature
        self.seed = seed
        self.reasoning_effort = reasoning_effort
        self.extra_body = dict(extra_body or {})
        self.log = log
        # Optional fields we add automatically; dropped if the server rejects them.
        self._send_stream_options = True
        self._send_cache_salt = True
        self._send_seed = seed is not None
        self.server_info: dict = {}

    # ------------------------------------------------------------------ http
    def _headers(self) -> dict:
        h = {"Content-Type": "application/json", "Accept": "text/event-stream, application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def get_json(self, path: str, timeout: float = 15.0) -> Any:
        req = urllib.request.Request(self.base_url + path, headers=self._headers(), method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def discover(self) -> dict:
        """Query /v1/models; pick the served model if none was given."""
        info: dict = {"models": [], "context_length": None, "server": None}
        data = self._get_models()
        entries = data.get("data", []) if isinstance(data, dict) else data if isinstance(data, list) else []
        entries = [m for m in entries if isinstance(m, dict) and m.get("id")]
        info["models"] = [m["id"] for m in entries]
        if any(str(m.get("owned_by", "")).lower() == "omlx" for m in entries):
            info["server"] = "oMLX"
        chosen = None
        if self.model:
            chosen = next((m for m in entries if m.get("id") == self.model), None)
        elif entries:
            chat = [m for m in entries if not any(t in str(m.get("model_type") or "").lower() for t in _NON_CHAT_TYPES)]
            chat = chat or entries
            if len(chat) > 1 and info["server"] == "oMLX":
                # oMLX lists every model it has discovered; picking one would load an arbitrary model.
                listing = "\n".join(f"  {m['id']}" + (f"  (context {_find_context_length(m)})" if _find_context_length(m) else "")
                                    for m in chat[:40])
                raise ConnectionError(f"oMLX lists {len(chat)} models; choose one with --model:\n{listing}\n"
                                      f"e.g. python3 bench.py run --model {chat[0]['id']}")
            chosen = chat[0]
            self.model = chosen.get("id")
            if len(chat) > 1:
                self.log(f"  ! server lists {len(chat)} models; using the first, {self.model}. Pass --model to choose another.")
        if isinstance(chosen, dict):
            info["model_entry"] = chosen
            info["context_length"] = _find_context_length(chosen)
        if not self.model:
            raise ConnectionError("Server returned no models; pass --model explicitly.")
        self.server_info = info
        return info

    def _get_models(self) -> Any:
        """GET /models, turning auth and connection failures into actionable errors."""
        url = self.base_url + "/models"
        try:
            return self.get_json("/models")
        except urllib.error.HTTPError as e:
            code, detail = e.code, _http_error_detail(e)
            if code not in (401, 403):
                raise ConnectionError(f"{url} returned HTTP {code}: {detail}") from e
        except (urllib.error.URLError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise ConnectionError(
                f"Could not reach {url} ({reason}). Is the server running? Splash and oMLX both listen on "
                f"port 8000 by default; pass --base-url if yours uses another host or port."
            ) from e
        except ValueError as e:
            raise ConnectionError(f"{url} did not return JSON ({e}). Is --base-url an OpenAI-compatible endpoint?") from e

        # 401/403: the server wants an API key.
        if self.api_key:
            raise ConnectionError(
                f"{url} rejected the API key from {self.api_key_source or 'the config'} (HTTP {code}: {detail}). "
                f"For oMLX use the main API key or a sub key from its admin panel.")
        if is_loopback(self.base_url):
            key, path = omlx_settings_key()
            if key:
                self.api_key, self.api_key_source = key, str(path)
                try:
                    data = self.get_json("/models")
                except (urllib.error.URLError, OSError, ValueError):
                    self.api_key = self.api_key_source = None
                else:
                    self.log(f"  Using the oMLX API key from {path}")
                    return data
        raise ConnectionError(
            f"{url} needs an API key (HTTP {code}: {detail}). Pass --api-key KEY, or set OMLX_API_KEY "
            f"(oMLX) or LLMBENCH_API_KEY in the environment you run the bench from.")

    # ------------------------------------------------------------------ chat
    def chat(
        self,
        messages: list[dict],
        *,
        max_tokens: int,
        cache_salt: str | None = None,
        extra: dict | None = None,
        temperature: float | None | str = "default",
    ) -> ChatResult:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens,
        }
        temp = self.temperature if temperature == "default" else temperature
        if temp is not None:
            body["temperature"] = temp
        if self._send_seed and self.seed is not None:
            body["seed"] = self.seed
        if self._send_stream_options:
            body["stream_options"] = {"include_usage": True}
        if cache_salt and self._send_cache_salt:
            body["cache_salt"] = cache_salt
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        body.update(self.extra_body)
        if extra:
            body.update(extra)

        res = self._post_stream(body)
        if res.error and res.error.startswith("HTTP 4") and self._drop_optional(body, res.error):
            res = self._post_stream(body)
        return res

    _OPTIONAL = (("stream_options", "_send_stream_options"), ("cache_salt", "_send_cache_salt"), ("seed", "_send_seed"))

    def _drop_optional(self, body: dict, err: str, force: bool = False) -> bool:
        """Drop auto-added optional fields the server explicitly complained about.

        With force=True (used only by probe()), drop all of them on any 4xx.
        """
        dropped = []
        low = err.lower()
        for key, attr in self._OPTIONAL:
            if key in body and (force or key in low):
                body.pop(key)
                setattr(self, attr, False)
                dropped.append(key)
        if dropped:
            self.log(f"  ! server rejected request; retrying without {', '.join(dropped)}")
        return bool(dropped)

    def probe(self) -> ChatResult:
        """Tiny request to verify the endpoint and learn which optional fields it accepts."""
        msgs = [{"role": "user", "content": "Reply with the single word: OK"}]
        body: dict[str, Any] = {"model": self.model, "messages": msgs, "stream": True, "max_tokens": 16}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self._send_seed and self.seed is not None:
            body["seed"] = self.seed
        body["stream_options"] = {"include_usage": True}
        body["cache_salt"] = "llmbench-probe"
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        body.update(self.extra_body)
        res = self._post_stream(body)
        if res.error and res.error.startswith("HTTP 4"):
            if self._drop_optional(body, res.error, force=True):
                res = self._post_stream(body)
        return res

    def _post_stream(self, body: dict) -> ChatResult:
        res = ChatResult()
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=data, headers=self._headers(), method="POST"
        )
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        res.t_request = time.perf_counter()
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", errors="replace")[:1500]
            except Exception:  # noqa: BLE001
                pass
            res.error = f"HTTP {e.code}: {detail or e.reason}"
            res.t_done = time.perf_counter()
            return res
        except (urllib.error.URLError, socket.timeout, ConnectionError, OSError) as e:
            res.error = f"connection error: {e}"
            res.t_done = time.perf_counter()
            return res

        try:
            with resp:
                ctype = resp.headers.get("Content-Type", "")
                if "event-stream" not in ctype:
                    res.streamed = False
                    obj = json.loads(resp.read().decode("utf-8", errors="replace"))
                    now = time.perf_counter()
                    msg = (obj.get("choices") or [{}])[0].get("message", {})
                    content_parts.append(msg.get("content") or "")
                    reasoning_parts.append(msg.get("reasoning_content") or msg.get("reasoning") or "")
                    res.finish_reason = (obj.get("choices") or [{}])[0].get("finish_reason")
                    res.t_first_token = res.t_first_content = res.t_last_token = now
                    self._absorb_usage(res, obj)
                else:
                    for raw in resp:
                        line = raw.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            break
                        try:
                            obj = json.loads(payload)
                        except json.JSONDecodeError:
                            continue
                        if obj.get("error"):
                            err = obj["error"]
                            res.error = "stream error: " + (err.get("message") if isinstance(err, dict) else str(err))
                            break
                        now = time.perf_counter()
                        self._absorb_usage(res, obj)
                        for ch in obj.get("choices") or []:
                            delta = ch.get("delta") or {}
                            r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                            c = delta.get("content") or ""
                            if r or c:
                                if res.t_first_token is None:
                                    res.t_first_token = now
                                res.t_last_token = now
                                res.chunks += 1
                            if r:
                                reasoning_parts.append(r)
                            if c:
                                if res.t_first_content is None:
                                    res.t_first_content = now
                                content_parts.append(c)
                            if ch.get("finish_reason"):
                                res.finish_reason = ch["finish_reason"]
        except (socket.timeout, TimeoutError) as e:
            res.error = f"timeout while streaming: {e}"
        except Exception as e:  # noqa: BLE001
            res.error = f"stream failed: {e}"
        res.t_done = time.perf_counter()
        res.content = "".join(content_parts)
        res.reasoning = "".join(reasoning_parts)
        _split_inline_thinking(res)
        return res

    @staticmethod
    def _absorb_usage(res: ChatResult, obj: dict) -> None:
        usage = obj.get("usage")
        if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
            res.prompt_tokens = usage.get("prompt_tokens")
            res.completion_tokens = usage.get("completion_tokens")
            ptd = usage.get("prompt_tokens_details") or {}
            ctd = usage.get("completion_tokens_details") or {}
            if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
                res.cached_tokens = ptd.get("cached_tokens")
            if isinstance(ctd, dict) and ctd.get("reasoning_tokens") is not None:
                res.reasoning_tokens = ctd.get("reasoning_tokens")
            res.token_source = "usage"
        if isinstance(usage, dict) and not isinstance(obj.get("timings"), dict):
            # oMLX reports its own rates inside usage instead of a llama-server `timings` object.
            pps, gps = usage.get("prompt_tokens_per_second"), usage.get("generation_tokens_per_second")
            if isinstance(pps, (int, float)) or isinstance(gps, (int, float)):
                res.server_timings = {k: v for k, v in (("prompt_per_second", pps), ("predicted_per_second", gps))
                                      if isinstance(v, (int, float))}
        timings = obj.get("timings")
        if isinstance(timings, dict):
            res.server_timings = timings
            if res.token_source != "usage":
                if timings.get("predicted_n") is not None:
                    res.completion_tokens = timings.get("predicted_n")
                    res.token_source = "timings"
                if timings.get("prompt_n") is not None:
                    res.prompt_tokens = timings.get("prompt_n")
            if res.cached_tokens is None and timings.get("cache_n") is not None:
                res.cached_tokens = timings.get("cache_n")


def _find_context_length(entry: dict) -> int | None:
    keys = ("context_length", "max_model_len", "context_window", "max_context_length", "n_ctx", "n_ctx_train")

    def walk(o, depth=0):
        if depth > 3:
            return None
        if isinstance(o, dict):
            for k in keys:
                v = o.get(k)
                if isinstance(v, int) and v > 0:
                    return v
            for v in o.values():
                found = walk(v, depth + 1)
                if found:
                    return found
        return None

    return walk(entry)
