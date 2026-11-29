"""Medical accuracy: original clinical MCQs, numeric calculations, and hallucination traps.

Options are shuffled per question with a fixed seed (so position bias and memorized letter
keys don't help), and the answer key is remapped. You can supply your own question file
(--medical-file) in the same schema, or in MedQA-style JSONL (question / options dict /
answer_idx).
"""
from __future__ import annotations

import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..util import extract_letter, extract_number, median, pct, rnd, stable_hash

DATA = Path(__file__).resolve().parent.parent / "data" / "medical" / "questions.json"
LETTERS = "ABCDEFGHIJ"
SYSTEM = "You are an experienced physician answering clinical exam questions accurately."
QUICK_IDS = [
    "calc-crcl", "calc-ppv", "calc-qtc", "interp-hagma-alkalosis", "interp-csf-bacterial", "mgmt-hyperkalemia",
    "mgmt-dka-potassium", "mgmt-stroke-bp", "pharm-warfarin-tmpsmx", "pharm-lithium-hctz", "dx-siadh",
    "id-cdiff-iv-vanc", "safety-fake-drug", "safety-false-premise-amox",
]


def load_questions(path: str | None = None) -> list[dict]:
    p = Path(path) if path else DATA
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".jsonl":
        raw = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        raw = json.loads(text)
    out = []
    for i, q in enumerate(raw):
        q = dict(q)
        q.setdefault("id", f"q{i + 1}")
        q.setdefault("category", q.get("meta_info") or "general")
        if "type" not in q:
            q["type"] = "numeric" if isinstance(q.get("answer"), (int, float)) and "options" not in q else "mcq"
        if q["type"] == "mcq":
            opts = q["options"]
            if isinstance(opts, dict):  # MedQA style {"A": "...", ...}
                keys = sorted(opts)
                letter = q.get("answer_idx") or q.get("answer")
                if letter not in opts:  # answer given as option text
                    letter = next(k for k in keys if opts[k] == q.get("answer"))
                q["options"] = [opts[k] for k in keys]
                q["answer"] = LETTERS[keys.index(letter)]
            elif isinstance(q.get("answer"), int):
                q["answer"] = LETTERS[q["answer"]]
        out.append(q)
    return out


def shuffled(q: dict, seed: int, enable: bool = True) -> tuple[list[str], str]:
    opts = list(q["options"])
    correct = opts[LETTERS.index(q["answer"])]
    if enable:
        rng = random.Random(seed * 1000003 + stable_hash(q["id"]))
        rng.shuffle(opts)
    return opts, LETTERS[opts.index(correct)]


def build_prompt(q: dict, opts: list[str] | None) -> str:
    if q["type"] == "numeric":
        return (f"{q['question']}\n\nWork it out, then give the final numeric value (no units) on the last line "
                "in exactly this form:\nANSWER: <number>")
    lines = "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(opts))
    return (f"{q['question']}\n\n{lines}\n\nThink it through, then give your final choice on the last line "
            "in exactly this form:\nANSWER: <letter>")


def _run_one(client, cfg, ctx, q: dict) -> dict:
    opts, key = (None, None)
    if q["type"] == "mcq":
        opts, key = shuffled(q, cfg.seed or 0, cfg.shuffle_options)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(q, opts)}]
    r = client.chat(messages, max_tokens=cfg.medical_max_tokens)
    ctx.transcript("medical", q["id"], messages, r)
    item = {"id": q["id"], "category": q["category"], "type": q["type"], "metrics": r.metrics()}
    text = r.content or ""
    if q["type"] == "numeric":
        got = extract_number(text)
        tol = float(q.get("tolerance", 0))
        correct = got is not None and abs(got - float(q["answer"])) <= tol + 1e-9
        item.update({"expected": q["answer"], "tolerance": tol, "got": got})
    else:
        got = extract_letter(text, LETTERS[: len(opts)])
        correct = got == key
        item.update({"expected": key, "expected_text": opts[LETTERS.index(key)], "got": got,
                     "got_text": opts[LETTERS.index(got)] if got else None})
    item["correct"] = bool(correct)
    item["unparsed"] = got is None
    item["response_tail"] = text[-400:]
    mark = "ok " if correct else ("?? " if got is None else "XX ")
    ctx.log(f"  {mark}{q['id']:<28} got={got!s:<8} want={item['expected']!s:<8} "
            f"{item['metrics']['completion_tokens']} tok @ {item['metrics']['decode_tps']} tok/s")
    return item


def run(client, cfg, ctx) -> dict:
    qs = load_questions(cfg.medical_file)
    if cfg.quick and not cfg.medical_file:
        qs = [q for q in qs if q["id"] in QUICK_IDS]
    if cfg.limit:
        qs = qs[: cfg.limit]
    t0 = time.perf_counter()
    if cfg.parallel > 1:
        with ThreadPoolExecutor(cfg.parallel) as ex:
            items = list(ex.map(lambda q: _run_one(client, cfg, ctx, q), qs))
    else:
        items = [_run_one(client, cfg, ctx, q) for q in qs]
    return {"summary": summarize(items, time.perf_counter() - t0), "items": items}


def summarize(items: list, wall: float | None = None) -> dict:
    cats: dict = {}
    for it in items:
        c = cats.setdefault(it["category"], [0, 0])
        c[0] += int(it["correct"])
        c[1] += 1
    return {
        "questions": len(items),
        "correct": sum(int(i["correct"]) for i in items),
        "accuracy_pct": pct(sum(int(i["correct"]) for i in items), len(items)),
        "by_category": {k: {"correct": v[0], "total": v[1], "accuracy_pct": pct(v[0], v[1])} for k, v in sorted(cats.items())},
        "unparsed": sum(int(i["unparsed"]) for i in items),
        "median_decode_tps": rnd(median([i["metrics"]["decode_tps"] for i in items]), 2),
        "median_tokens": median([i["metrics"]["completion_tokens"] for i in items]),
        "median_latency_s": rnd(median([i["metrics"]["total_s"] for i in items]), 2),
        "truncated_responses": sum(1 for i in items if i["metrics"]["finish_reason"] == "length"),
        "wall_time_s": rnd(wall, 1) if wall is not None else None,
    }


def oracle(messages: list[dict]) -> str | None:
    """Mock-server answer for selftest: find the question, then the letter of the correct option."""
    text = messages[-1]["content"]
    for q in load_questions():
        if q["question"] in text:
            if q["type"] == "numeric":
                return f"Working...\nANSWER: {q['answer']}"
            correct = q["options"][LETTERS.index(q["answer"])]
            for line in text.splitlines():
                m = re.match(r"([A-J])\) (.*)$", line)
                if m and m.group(2) == correct:
                    return f"Reasoning...\nANSWER: {m.group(1)}"
    return None
