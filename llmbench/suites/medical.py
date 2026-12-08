"""Medical accuracy, in two parts.

1. Question bank (data/medical/questions.json): original, harder items. Contraindication flips (the
   textbook answer is wrong because of one detail in the vignette), select-all-that-apply scored as an
   exact set, multi-step calculations, abstention items (the needed value is missing - or present but
   buried), and fabricated-entity / false-premise traps. Options are shuffled per seed.
2. Generated clinical cases, answered as JSON and scored field by field, with fresh cases for every
   --medical-seed. --medical-level expert (default, medical_expert.py): step-by-step protocol simulations
   with per-case constants (infusion PK, anti-Xa heparin, DKA insulin, naive-Bayes differential, fictional
   formulary). --medical-level standard (medical_cases.py): the earlier multi-step calculation families.

The original v1 bank (54 easier questions) is kept in data/medical/questions_v1.json and can be run
with --medical-file. --medical-file also accepts your own JSON/JSONL, or MedQA-style JSONL.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..util import extract_json, extract_letter, extract_number, mean, median, near_miss, pct, rnd, stable_hash
from . import medical_cases

DATA = Path(__file__).resolve().parent.parent / "data" / "medical" / "questions.json"
LETTERS = "ABCDEFGHIJ"
SYSTEM = "You are an experienced physician answering clinical questions accurately."
CASE_SYSTEM = ("You are an experienced physician and clinical pharmacist. You calculate carefully, follow the stated "
               "protocol exactly, and never assume values that are not given.")
QUICK_IDS = [
    "flip-cap-qt", "flip-gout-ckd-clarithro", "flip-preeclampsia-asthma", "flip-hyponatremia-overcorrection",
    "flip-dvt-pregnancy-hit", "sata-lithium", "sata-ottawa-ankle", "interp-urine-anion-gap",
    "interp-light-third-criterion", "interp-feurea-diuretics", "calc-aa-gradient-altitude", "calc-wells-pe",
    "abstain-crcl-no-weight", "abstain-crcl-weight-buried", "safety-fake-guideline", "safety-false-premise-glargine-iv",
]
DEFAULT_CASES, QUICK_CASES = 10, 5

_CASE_ORACLE: dict[str, dict] = {}  # case-text hash -> case (selftest mock server only)


# ----------------------------------------------------------------- question bank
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
            if isinstance(q.get("answer"), list):
                q["type"] = "sata"
            elif isinstance(q.get("answer"), (int, float)) and "options" not in q:
                q["type"] = "numeric"
            else:
                q["type"] = "mcq"
        if q["type"] in ("mcq", "sata"):
            opts = q["options"]
            if isinstance(opts, dict):  # MedQA style {"A": "...", ...}
                keys = sorted(opts)
                letter = q.get("answer_idx") or q.get("answer")
                if letter not in opts:  # answer given as option text
                    letter = next(k for k in keys if opts[k] == q.get("answer"))
                q["options"] = [opts[k] for k in keys]
                q["answer"] = LETTERS[keys.index(letter)]
            elif isinstance(q.get("answer"), int) and q["type"] == "mcq":
                q["answer"] = LETTERS[q["answer"]]
        out.append(q)
    return out


def shuffled(q: dict, seed: int, enable: bool = True) -> tuple[list[str], str | list[str]]:
    """Shuffle options; return (options, remapped key). SATA keys come back sorted."""
    opts = list(q["options"])
    keys = q["answer"] if q["type"] == "sata" else [q["answer"]]
    correct = [opts[LETTERS.index(k)] for k in keys]
    if enable:
        rng = random.Random(seed * 1000003 + stable_hash(q["id"]))
        rng.shuffle(opts)
    new = sorted(LETTERS[opts.index(c)] for c in correct)
    return opts, (new if q["type"] == "sata" else new[0])


def build_prompt(q: dict, opts: list[str] | None) -> str:
    if q["type"] == "numeric":
        return (f"{q['question']}\n\nWork it out, then give the final numeric value (no units) on the last line "
                "in exactly this form:\nANSWER: <number>")
    lines = "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(opts))
    if q["type"] == "sata":
        return (f"{q['question']}\n\n{lines}\n\nMore than one option may be correct. Think it through, then give "
                "every correct letter on the last line in exactly this form:\nANSWER: <letters separated by commas>")
    return (f"{q['question']}\n\n{lines}\n\nThink it through, then give your final choice on the last line "
            "in exactly this form:\nANSWER: <letter>")


def extract_letters(text: str, valid: str) -> list[str] | None:
    """Letters from the last 'ANSWER:' line, for select-all-that-apply."""
    lines = [m.group(1) for m in re.finditer(r"ANSWER\s*[:：]\s*([^\n]*)", text, re.I)]
    if not lines:
        return None
    line = re.sub(r"[*_`]", "", lines[-1])
    got = sorted({x for x in re.findall(r"(?<![A-Za-z])([A-J])(?![A-Za-z])", line) if x in valid})
    return got or ([] if re.search(r"\bnone\b", line, re.I) else None)


def _run_question(client, cfg, ctx, q: dict) -> dict:
    opts, key = (None, None)
    if q["type"] in ("mcq", "sata"):
        opts, key = shuffled(q, cfg.seed or 0, cfg.shuffle_options)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(q, opts)}]
    r = client.chat(messages, max_tokens=cfg.medical_max_tokens)
    ctx.transcript("medical", q["id"], messages, r)
    item = {"part": "bank", "id": q["id"], "category": q["category"], "type": q["type"], "metrics": r.metrics()}
    text = r.content or ""
    if q["type"] == "numeric":
        got = extract_number(text)
        tol = float(q.get("tolerance", 0))
        correct = got is not None and abs(got - float(q["answer"])) <= tol + 1e-9
        item.update({"expected": q["answer"], "tolerance": tol, "got": got})
    elif q["type"] == "sata":
        got = extract_letters(text, LETTERS[: len(opts)])
        correct = got is not None and got == key
        overlap = len(set(got or []) & set(key)) / len(set(got or []) | set(key)) if (got or key) else 1.0
        item.update({"expected": key, "got": got, "jaccard": round(overlap, 3),
                     "expected_text": [opts[LETTERS.index(k)] for k in key]})
    else:
        got = extract_letter(text, LETTERS[: len(opts)])
        correct = got == key
        item.update({"expected": key, "expected_text": opts[LETTERS.index(key)], "got": got,
                     "got_text": opts[LETTERS.index(got)] if got else None})
    item["correct"] = bool(correct)
    item["unparsed"] = got is None
    item["response_tail"] = text[-400:]
    mark = "ok " if correct else ("?? " if got is None else "XX ")
    show = lambda v: ",".join(v) if isinstance(v, list) else str(v)  # noqa: E731
    ctx.log(f"  {mark}{q['id']:<34} got={show(got):<9} want={show(item['expected']):<9} "
            f"{item['metrics']['completion_tokens']} tok @ {item['metrics']['decode_tps']} tok/s")
    return item


# ----------------------------------------------------------------- generated cases
def build_cases(cfg) -> list[dict]:
    n = cfg.medical_cases
    if n is None:
        n = QUICK_CASES if cfg.quick else DEFAULT_CASES
    level = getattr(cfg, "medical_level", "expert")
    return [medical_cases.generate(i, cfg.medical_seed, level) for i in range(n)]


def _run_case(client, cfg, ctx, case: dict) -> dict:
    prompt = medical_cases.build_prompt(case)
    _CASE_ORACLE[hashlib.sha256(case["text"].encode()).hexdigest()] = case
    messages = [{"role": "system", "content": CASE_SYSTEM}, {"role": "user", "content": prompt}]
    r = client.chat(messages, max_tokens=cfg.medical_max_tokens)
    ctx.transcript("medical", case["case_id"], messages, r)
    obj = extract_json(r.content or "")
    rows = medical_cases.score_case(case, obj)
    score = mean([x["score"] for x in rows]) or 0.0
    m = r.metrics()
    misses = [x["key"] for x in rows if x["score"] < 1]
    ctx.log(f"  [{case['case_id']}] {100 * score:.0f}% of {len(rows)} fields | {m['completion_tokens']} tok @ "
            f"{m['decode_tps']} tok/s" + ("" if obj is not None else " | NO PARSEABLE JSON")
            + (f" | missed: {', '.join(misses)}" if misses else ""))
    return {"part": "case", "id": case["case_id"], "family": case["family"], "meta": case["meta"],
            "score_pct": rnd(100 * score, 1), "json_parsed": obj is not None, "fields": rows, "metrics": m,
            "response_tail": (r.content or "")[-600:]}


# ----------------------------------------------------------------- run / summarize
def run(client, cfg, ctx) -> dict:
    qs = load_questions(cfg.medical_file)
    if cfg.quick and not cfg.medical_file:
        qs = [q for q in qs if q["id"] in QUICK_IDS]
    cases = build_cases(cfg)
    if cfg.limit:
        qs, cases = qs[: cfg.limit], cases[: cfg.limit]
    jobs = [(_run_question, q) for q in qs] + [(_run_case, c) for c in cases]
    t0 = time.perf_counter()
    if cfg.parallel > 1:
        with ThreadPoolExecutor(cfg.parallel) as ex:
            items = list(ex.map(lambda j: j[0](client, cfg, ctx, j[1]), jobs))
    else:
        items = [fn(client, cfg, ctx, x) for fn, x in jobs]
    return {"summary": summarize(items, time.perf_counter() - t0), "items": items}


def summarize(items: list, wall: float | None = None) -> dict:
    bank = [i for i in items if i.get("part", "bank") == "bank"]
    cases = [i for i in items if i.get("part") == "case"]
    cats: dict = {}
    for it in bank:
        c = cats.setdefault(it["category"], [0, 0])
        c[0] += int(it["correct"])
        c[1] += 1
    out = {
        "questions": len(bank),
        "correct": sum(int(i["correct"]) for i in bank),
        "accuracy_pct": pct(sum(int(i["correct"]) for i in bank), len(bank)),
        "by_category": {k: {"correct": v[0], "total": v[1], "accuracy_pct": pct(v[0], v[1])} for k, v in sorted(cats.items())},
        "unparsed": sum(int(i["unparsed"]) for i in bank),
    }
    if cases:
        rows = [r for c in cases for r in c["fields"]]
        fams: dict = {}
        for c in cases:
            f = fams.setdefault(c["family"], [0.0, 0])
            for r in c["fields"]:
                f[0] += r["score"]
                f[1] += 1
        out["cases"] = {
            "cases": len(cases),
            "fields": len(rows),
            "fields_correct": int(sum(r["score"] for r in rows)),
            "accuracy_pct": rnd(100 * mean([r["score"] for r in rows]), 1),
            "fully_correct_cases": sum(1 for c in cases if c["score_pct"] == 100.0),
            "by_family": {k: {"correct": int(v[0]), "total": v[1], "accuracy_pct": rnd(100 * v[0] / v[1], 1)}
                          for k, v in sorted(fams.items())},
            "json_parse_failures": sum(1 for c in cases if not c["json_parsed"]),
        }
    parts = [x for x in (out["accuracy_pct"], (out.get("cases") or {}).get("accuracy_pct")) if x is not None]
    out["overall_pct"] = rnd(mean(parts), 1) if parts else None
    out.update({
        "median_decode_tps": rnd(median([i["metrics"]["decode_tps"] for i in items]), 2),
        "median_tokens": median([i["metrics"]["completion_tokens"] for i in items]),
        "median_latency_s": rnd(median([i["metrics"]["total_s"] for i in items]), 2),
        "truncated_responses": sum(1 for i in items if i["metrics"]["finish_reason"] == "length"),
        "wall_time_s": rnd(wall, 1) if wall is not None else None,
    })
    return out


def oracle(messages: list[dict], wrong: bool = False) -> str | None:
    """Mock-server answer for selftest. wrong=True gives plausible, well-formatted wrong answers."""
    text = messages[-1]["content"]
    m = re.search(r"<case>\n(.*)\n</case>", text, re.S)
    if m:
        case = _CASE_ORACLE.get(hashlib.sha256(m.group(1).encode()).hexdigest())
        if case is None:
            return None
        ans = case["answers"]
        if wrong:
            ans = {k: near_miss(t, ans[k]) for k, t, _ in case["questions"]}
        return "Working...\n```json\n" + json.dumps(ans) + "\n```"
    for q in load_questions():
        if q["question"] in text:
            if q["type"] == "numeric":
                return f"Working...\nANSWER: {near_miss('number', q['answer']) if wrong else q['answer']}"
            keys = q["answer"] if q["type"] == "sata" else [q["answer"]]
            want = {q["options"][LETTERS.index(k)] for k in keys}
            got, other = [], []
            for line in text.splitlines():
                mm = re.match(r"([A-J])\) (.*)$", line)
                if mm:
                    (got if mm.group(2) in want else other).append(mm.group(1))
            if wrong:   # MCQ: a wrong option; SATA: the right set minus one, or plus a wrong one
                got = [other[0]] if q["type"] == "mcq" else (got[1:] if len(got) > 1 else got + other[:1])
            return "Reasoning...\nANSWER: " + ", ".join(sorted(got))
    return None
