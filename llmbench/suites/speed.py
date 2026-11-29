"""Raw inference speed: decode tok/s, cold prefill tok/s by context size, cached TTFT, concurrency.

Every cold request gets a unique nonce at the very start of the prompt *and* a unique
`cache_salt` (Splash), so no server can reuse a cached prefix. The cached-TTFT test
then deliberately replays one prompt to show the prefix-cache benefit.
"""
from __future__ import annotations

import random
import threading
import time
import uuid

from ..util import median, rnd

DECODE_PROMPT = (
    "Write a long, richly detailed story about a lighthouse keeper on a remote island who finds a "
    "hand-drawn map hidden inside the lighthouse wall. Use many paragraphs, dialogue, and vivid "
    "description. Do not summarize or conclude early; keep the story going."
)

_SUBJ = ["The maintenance crew", "The regional office", "Our audit team", "The night shift", "The vendor",
         "The steering committee", "The field engineer", "The quality group", "The data platform team",
         "The logistics coordinator", "The finance department", "The safety officer", "The pilot site"]
_VERB = ["reviewed", "documented", "replaced", "escalated", "rescheduled", "calibrated", "approved",
         "inspected", "reconciled", "migrated", "flagged", "archived", "benchmarked", "summarized"]
_OBJ = ["the pump assembly", "the quarterly forecast", "the backup generator", "the access logs",
        "the supplier invoices", "the cooling loop", "the onboarding checklist", "the sensor array",
        "the shipping manifest", "the firmware image", "the incident report", "the warehouse layout",
        "the training materials", "the retention policy", "the network topology"]
_TAIL = ["after the morning inspection", "before the end of the week", "following a customer complaint",
         "as part of the annual review", "despite the storm delays", "under the revised budget",
         "with help from the contractor", "ahead of the regulatory deadline", "during the overnight window",
         "once the parts arrived", "at the request of the plant manager", "without any downtime"]


def filler_text(approx_tokens: int, seed: int, chars_per_token: float = 4.2) -> str:
    """Deterministic, realistic-looking operations log of roughly `approx_tokens` tokens."""
    rng = random.Random(seed)
    target_chars = int(approx_tokens * chars_per_token)
    parts, size, day = [], 0, 1
    while size < target_chars:
        para = []
        for _ in range(rng.randint(4, 7)):
            s = f"{rng.choice(_SUBJ)} {rng.choice(_VERB)} {rng.choice(_OBJ)} {rng.choice(_TAIL)}"
            if rng.random() < 0.35:
                s += f", logging {rng.randint(2, 980)} items under ticket {rng.randint(1000, 99999)}"
            para.append(s + ".")
        text = f"Day {day}. " + " ".join(para)
        day += 1
        parts.append(text)
        size += len(text) + 2
    return "\n\n".join(parts)


def _decode_messages(nonce: str) -> list[dict]:
    return [
        {"role": "system", "content": f"[run {nonce}] You are a novelist."},
        {"role": "user", "content": DECODE_PROMPT},
    ]


def _prefill_messages(nonce: str, filler: str) -> list[dict]:
    return [
        {"role": "system", "content": f"[run {nonce}] You are a concise assistant."},
        {"role": "user", "content": filler + "\n\nIn one short sentence, what kind of document is the text above?"},
    ]


def run(client, cfg, ctx) -> dict:
    log = ctx.log
    out: dict = {"decode": [], "prefill": [], "cached": None, "concurrency": [], "notes": []}
    ctx_limit = (client.server_info or {}).get("context_length")

    # ---- warm-up (loads weights / compiles kernels; not scored)
    log("  warm-up ...")
    w = client.chat(_decode_messages(uuid.uuid4().hex), max_tokens=32, cache_salt=uuid.uuid4().hex)
    out["warmup"] = w.metrics()
    if w.error:
        log(f"  ! warm-up failed: {w.error}")
        out["error"] = w.error
        return out

    # ---- decode throughput
    for i in range(cfg.decode_repeats):
        r = client.chat(_decode_messages(uuid.uuid4().hex), max_tokens=cfg.decode_tokens, cache_salt=uuid.uuid4().hex)
        m = r.metrics()
        out["decode"].append(m)
        log(f"  decode run {i + 1}/{cfg.decode_repeats}: {m['completion_tokens']} tok @ {m['decode_tps']} tok/s "
            f"(server {m['server_decode_tps']}), TTFT {m['ttft_s']}s" + (f"  ERROR {r.error}" if r.error else ""))

    # ---- cold prefill by context size
    cpt = 4.2  # chars per token; calibrated from the first measurement
    last_ok = None
    for target in cfg.contexts:
        if ctx_limit and target + 300 > ctx_limit:
            out["prefill"].append({"target_tokens": target, "skipped": f"exceeds server context {ctx_limit}"})
            log(f"  prefill {target}: skipped (server context {ctx_limit})")
            continue
        runs = []
        for rep in range(cfg.prefill_repeats):
            nonce = uuid.uuid4().hex
            filler = filler_text(target, seed=target * 7 + rep, chars_per_token=cpt)
            msgs = _prefill_messages(nonce, filler)
            salt = uuid.uuid4().hex
            r = client.chat(msgs, max_tokens=cfg.prefill_gen_tokens, cache_salt=salt)
            if r.error:
                log(f"  prefill {target}: ERROR {r.error[:200]}")
                runs.append({"error": r.error})
                break
            if r.prompt_tokens:
                cpt = max(2.0, min(8.0, len(filler) / max(1, r.prompt_tokens)))
            m = r.metrics()
            runs.append(m)
            last_ok = (target, msgs, salt, m)
            log(f"  prefill ~{target}: {m['prompt_tokens']} prompt tok, TTFT {m['ttft_s']}s, "
                f"{m['prefill_tps']} tok/s (server {m['server_prefill_tps']})")
        ok = [x for x in runs if not x.get("error")]
        out["prefill"].append({
            "target_tokens": target,
            "prompt_tokens": median([x["prompt_tokens"] for x in ok]),
            "ttft_s": rnd(median([x["ttft_s"] for x in ok]), 3),
            "prefill_tps": rnd(median([x["prefill_tps"] for x in ok]), 1),
            "server_prefill_tps": rnd(median([x["server_prefill_tps"] for x in ok]), 1),
            "runs": runs,
        })

    # ---- cached prefix replay (same prompt, same salt)
    if last_ok:
        target, msgs, salt, cold = last_ok
        r = client.chat(msgs, max_tokens=cfg.prefill_gen_tokens, cache_salt=salt)
        m = r.metrics()
        out["cached"] = {"target_tokens": target, "cold_ttft_s": cold["ttft_s"], **m}
        log(f"  cached replay ~{target}: TTFT {m['ttft_s']}s (cold {cold['ttft_s']}s), cached tokens {m['cached_tokens']}")

    # ---- concurrency / batching
    for n in cfg.concurrency:
        results: list = [None] * n

        def worker(idx):
            results[idx] = client.chat(_decode_messages(uuid.uuid4().hex), max_tokens=cfg.concurrency_tokens,
                                       cache_salt=uuid.uuid4().hex)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - t0
        good = [r for r in results if r and not r.error]
        toks = sum(r.gen_tokens for r in good)
        entry = {
            "streams": n,
            "ok": len(good),
            "wall_s": rnd(wall, 3),
            "total_tokens": toks,
            "aggregate_tps": rnd(toks / wall if wall > 0 else None, 2),
            "per_stream_decode_tps": rnd(median([r.decode_tps for r in good]), 2),
            "errors": [r.error for r in results if r and r.error],
        }
        out["concurrency"].append(entry)
        log(f"  concurrency {n}: aggregate {entry['aggregate_tps']} tok/s, per-stream {entry['per_stream_decode_tps']} tok/s"
            + (f", {n - len(good)} errors" if len(good) < n else ""))

    out["summary"] = summarize(out)
    return out


def summarize(out: dict) -> dict:
    dec = [d for d in out.get("decode", []) if not d.get("error")]
    s = {
        "decode_tps": rnd(median([d["decode_tps"] for d in dec]), 2),
        "server_decode_tps": rnd(median([d["server_decode_tps"] for d in dec]), 2),
        "short_prompt_ttft_s": rnd(median([d["ttft_s"] for d in dec]), 3),
        "prefill": {str(p["target_tokens"]): {k: p.get(k) for k in ("prompt_tokens", "ttft_s", "prefill_tps", "server_prefill_tps")}
                    for p in out.get("prefill", []) if not p.get("skipped")},
    }
    if out.get("cached"):
        s["cached_ttft_s"] = out["cached"].get("ttft_s")
        s["cached_vs_cold"] = f"{out['cached'].get('ttft_s')}s vs {out['cached'].get('cold_ttft_s')}s"
    if out.get("concurrency"):
        s["concurrency_aggregate_tps"] = {str(c["streams"]): c["aggregate_tps"] for c in out["concurrency"]}
    return s


def oracle(messages: list[dict]) -> str | None:
    """Mock-server answer for selftest."""
    text = messages[-1]["content"]
    if DECODE_PROMPT in text:
        return ("The keeper climbed the stairs again. " * 400).strip()
    if "what kind of document is the text above" in text:
        return "It is an operations log."
    return None
