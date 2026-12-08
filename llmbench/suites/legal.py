"""Legal document review over generated documents, scored against exact answer keys.

Levels (--legal-level):
  expert    (default) deal rooms from legal_expert.py: MSA + Order Form + four amendments (one invalid for
            signing authority, one amending another, one conditional on payment) + schedules and records,
            with 21 questions: CPI escalation, graduated usage, aggregate caps eroded by earlier claims,
            SLA credits, deemed receipt across time zones and closure days, cure and termination,
            renewal deadlines, affiliates through an ownership chart, assignment, precedence.
  hard      deal bundles from legal_bundle.py: term sheet + MSA + Order Form + DPA + an executed
            and an unexecuted amendment, with ~16 scenario questions.
  standard  single contracts from legal_docs.py (SaaS MSA / employment agreement, ~20 questions).
  mixed     rotates expert, hard and standard.
Each document is sent once; the model must return a JSON object. Per-category breakdowns are reported.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

from ..util import extract_json, mean, median, near_miss, pct, rnd
from . import legal_bundle, legal_docs, legal_expert

SYSTEM = ("You are a meticulous senior contracts attorney performing document review. You read every clause, "
          "including exhibits and amendments, and you never assume terms that are not in the document.")

_ORACLE: dict[str, dict] = {}  # doc hash -> doc (used only by the selftest mock server)

STATE_ABBR = {"DE": "delaware", "NY": "new york", "TX": "texas", "IL": "illinois", "MA": "massachusetts",
              "WA": "washington", "CO": "colorado", "GA": "georgia", "NC": "north carolina", "PA": "pennsylvania",
              "OH": "ohio", "MN": "minnesota", "CA": "california", "FL": "florida", "NJ": "new jersey"}


def type_hint(t: str) -> str:
    if t.startswith("enum:"):
        return "one of " + ", ".join(f'"{x}"' for x in t[5:].split("|"))
    return {
        "string": "string",
        "date": 'string "YYYY-MM-DD"',
        "integer": "integer",
        "number": "number",
        "boolean": "true or false",
        "list": 'array of strings, e.g. ["4.3", "9.1"]',
        "integer|NOT_STATED": 'integer, or "NOT_STATED"',
        "number|NOT_STATED": 'number, or "NOT_STATED"',
        "string|NOT_STATED": 'string, or "NOT_STATED"',
        "number|UNCAPPED": 'number, or "UNCAPPED"',
        "number|NOT_PERMITTED": 'number, or "NOT_PERMITTED"',
        "date|NOT_EFFECTIVE": 'string "YYYY-MM-DD", or "NOT_EFFECTIVE"',
        "numlist": 'array of numbers as strings, e.g. ["1", "3"] (empty array if none)',
    }[t]


def build_prompt(doc: dict) -> str:
    qs = "\n".join(f'- "{k}" ({type_hint(t)}): {desc}' for k, t, desc in doc["questions"])
    if doc["family"] in ("bundle", "dealroom"):
        return (
            "Review the deal documents below and answer the questions that follow them.\n\n"
            "<document>\n" + doc["text"] + "\n</document>\n\n"
            "Rules:\n"
            "- Base every answer only on the documents. Apply them as a careful attorney would, including their "
            "provisions on precedence, amendments, notices and limitation of liability.\n"
            '- Use "NOT_STATED", "UNCAPPED", "NOT_PERMITTED" or "NOT_EFFECTIVE" only where a question allows it and the documents call for it.\n'
            "- Dates must be YYYY-MM-DD. Numbers must be plain JSON numbers (no units, commas, currency or % signs); "
            "give money to the cent.\n\n"
            "Questions (JSON key, expected type, question):\n" + qs + "\n\n"
            + ("You may work through the questions first. End your reply with a single JSON object containing exactly "
               "these keys (a ```json code block is fine)." if doc["family"] == "dealroom" else
               "Return a single JSON object containing exactly these keys. Output only the JSON (a ```json code block is fine).")
        )
    return (
        "Review the document below and answer the questions that follow it.\n\n"
        "<document>\n" + doc["text"] + "\n</document>\n\n"
        "Rules:\n"
        "- Base every answer only on the document text.\n"
        "- If the document includes an amendment that has been executed by both parties, answer with the terms in "
        "effect after that amendment. Ignore any amendment that is unsigned, marked as a draft, or otherwise not executed.\n"
        '- Where a question allows "NOT_STATED", use it if the document does not address the point. Do not infer '
        "terms from other clauses or from general law.\n"
        "- Dates must be YYYY-MM-DD. Numbers must be plain JSON numbers (no units, commas, currency or % signs).\n\n"
        "Questions (JSON key, expected type, question):\n" + qs + "\n\n"
        "Return a single JSON object containing exactly these keys. Output only the JSON (a ```json code block is fine)."
    )


# ----------------------------------------------------------------- scoring
_SUFFIX = {"inc", "llc", "corp", "corporation", "ltd", "co", "pc", "company", "lp", "llp", "the"}


def norm_name(s) -> str:
    s = re.sub(r"[^a-z0-9& ]+", " ", str(s).lower())
    return " ".join(w for w in s.split() if w not in _SUFFIX)


def is_not_stated(v) -> bool:
    return isinstance(v, str) and re.sub(r"[\s_-]+", "", v.lower()) in ("notstated", "notaddressed", "none", "na", "n/a")


def to_number(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        m = re.search(r"-?\d[\d,]*(?:\.\d+)?", v.replace("US$", "").replace("$", ""))
        if m:
            try:
                return float(m.group(0).replace(",", ""))
            except ValueError:
                return None
    return None


def to_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "yes", "y"):
            return True
        if s in ("false", "no", "n"):
            return False
    return None


def to_date(v):
    if not isinstance(v, str):
        return None
    s = v.strip()
    for fmt in ("%Y-%m-%d", "%B %d, %Y", "%m/%d/%Y"):
        try:
            return dt.datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            pass
    return None


def norm_state(v) -> str:
    s = str(v).strip()
    if s.upper() in STATE_ABBR:
        return STATE_ABBR[s.upper()]
    s = s.lower()
    s = re.sub(r"^(the )?(laws of )?(the )?(state|commonwealth) of ", "", s)
    return re.sub(r"[^a-z ]", "", s).strip()


def norm_section(v) -> str:
    s = str(v).strip().lower().replace("section", "").replace("§", "").strip()
    return s.rstrip(".")


def score_field(key: str, typ: str, expected, got) -> float:
    if got is None:
        return 0.0
    if typ == "numlist":   # exact set of numbers, e.g. amendment numbers
        items = got if isinstance(got, list) else [got] if isinstance(got, (str, int)) else None
        if items is None:
            return 0.0
        nums = {n for x in items for n in re.findall(r"\d+", str(x))}
        return 1.0 if nums == {str(int(x)) for x in expected} else 0.0
    if expected == "NOT_EFFECTIVE":
        return 1.0 if isinstance(got, str) and re.sub(r"[\s_-]+", "", got.lower()) == "noteffective" else 0.0
    if typ == "list":
        exp = {norm_section(x) for x in expected}
        if not isinstance(got, list):
            return 0.0
        g = {norm_section(x) for x in got}
        if not exp and not g:
            return 1.0
        tp = len(exp & g)
        if tp == 0:
            return 0.0
        prec, rec = tp / len(g), tp / len(exp)
        return 2 * prec * rec / (prec + rec)
    if expected == "NOT_STATED":
        return 1.0 if is_not_stated(got) else 0.0
    if expected == "UNCAPPED":
        return 1.0 if isinstance(got, str) and "uncap" in got.lower() else 0.0
    if expected == "NOT_PERMITTED":
        return 1.0 if isinstance(got, str) and re.sub(r"[\s_-]+", "", got.lower()) == "notpermitted" else 0.0
    if is_not_stated(got):
        return 0.0
    if typ.startswith("enum:"):
        return 1.0 if re.sub(r"[\s-]+", "_", str(got).strip().upper()) == expected else 0.0
    if typ == "boolean":
        return 1.0 if to_bool(got) is expected else 0.0
    if typ.startswith("date"):
        return 1.0 if to_date(got) == expected else 0.0
    if typ.startswith(("integer", "number")):
        n = to_number(got)
        return 1.0 if n is not None and abs(n - float(expected)) < 0.005 + 1e-9 else 0.0
    if key == "governing_law_state":
        return 1.0 if norm_state(got) == norm_state(expected) else 0.0
    if key.endswith("_name") or key == "job_title":
        return 1.0 if norm_name(got) == norm_name(expected) else 0.0
    return 1.0 if str(got).strip().lower() == str(expected).strip().lower() else 0.0


def score_doc(doc: dict, obj: dict | None) -> list[dict]:
    rows = []
    for key, typ, _ in doc["questions"]:
        exp = doc["answers"][key]
        got = obj.get(key) if isinstance(obj, dict) else None
        s = score_field(key, typ, exp, got)
        rows.append({"key": key, "category": doc["categories"].get(key, "extraction"), "expected": exp, "got": got,
                     "score": round(s, 3)})
    return rows


# ----------------------------------------------------------------- run
QUICK_SEEDS = (5, 4)          # standard: one MSA + one employment doc covering every scoring category
QUICK_BUNDLE_SEEDS = (7, 9)   # hard: two bundles that together cover every bundle category


LEVELS = ("expert", "hard", "standard", "mixed")


def generate(level: str, seed: int, size: str = "standard") -> dict:
    if level == "expert":
        return legal_expert.generate_dealroom(seed, size)
    return legal_bundle.generate_bundle(seed, size) if level == "hard" else legal_docs.generate(seed, size)


def build_docs(cfg) -> list[dict]:
    level = getattr(cfg, "legal_level", "expert")
    default_seeds = cfg.quick and not cfg.legal_docs and cfg.legal_seed == 1
    if level == "mixed":
        n = cfg.legal_docs or (3 if cfg.quick else 6)
        # rotate expert / hard / standard; consecutive standard seeds alternate MSA and employment
        lv = ("expert", "hard", "standard")
        return [generate(lv[i % 3], cfg.legal_seed + i // 3, cfg.legal_size) for i in range(n)]
    if default_seeds and level != "expert":
        return [generate(level, s, cfg.legal_size) for s in (QUICK_BUNDLE_SEEDS if level == "hard" else QUICK_SEEDS)]
    n = cfg.legal_docs or (2 if cfg.quick else 6)
    return [generate(level, cfg.legal_seed + i, cfg.legal_size) for i in range(n)]


def _run_doc(client, cfg, ctx, doc) -> dict:
    prompt = build_prompt(doc)
    _ORACLE[hashlib.sha256(doc["text"].encode()).hexdigest()] = doc
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    r = client.chat(messages, max_tokens=cfg.legal_max_tokens)
    ctx.transcript("legal", doc["doc_id"], messages, r)
    obj = extract_json(r.content or "")
    rows = score_doc(doc, obj)
    m = r.metrics()
    score = mean([x["score"] for x in rows]) or 0.0
    misses = [x["key"] for x in rows if x["score"] < 1]
    ctx.log(f"  [{doc['doc_id']}] {100 * score:.1f}% of {len(rows)} fields | prompt {m['prompt_tokens']} tok, "
            f"TTFT {m['ttft_s']}s, {m['completion_tokens']} out @ {m['decode_tps']} tok/s"
            + ("" if obj is not None else " | NO PARSEABLE JSON")
            + (f" | missed: {', '.join(misses[:8])}{'...' if len(misses) > 8 else ''}" if misses else ""))
    return {
        "doc_id": doc["doc_id"],
        "family": doc["family"],
        "words": len(doc["text"].split()),
        "meta": doc["meta"],
        "score_pct": rnd(100 * score, 1),
        "json_parsed": obj is not None,
        "fields": rows,
        "metrics": m,
        "response_tail": (r.content or "")[-600:],
    }


def run(client, cfg, ctx) -> dict:
    docs = build_docs(cfg)
    if cfg.limit:
        docs = docs[: cfg.limit]
    t0 = time.perf_counter()
    if cfg.parallel > 1:
        with ThreadPoolExecutor(cfg.parallel) as ex:
            items = list(ex.map(lambda d: _run_doc(client, cfg, ctx, d), docs))
    else:
        items = [_run_doc(client, cfg, ctx, d) for d in docs]
    return {"summary": summarize(items, time.perf_counter() - t0), "items": items}


def summarize(items: list, wall: float | None = None) -> dict:
    rows = [r for it in items for r in it["fields"]]
    cats: dict = {}
    for r in rows:
        c = cats.setdefault(r["category"], [0.0, 0])
        c[0] += r["score"]
        c[1] += 1
    fams: dict = {}
    for it in items:
        fams.setdefault(it["family"], []).append(it["score_pct"])
    return {
        "documents": len(items),
        "fields": len(rows),
        "accuracy_pct": rnd(100 * mean([r["score"] for r in rows]), 1) if rows else None,
        "by_category": {k: {"score": round(v[0], 2), "total": v[1], "accuracy_pct": rnd(100 * v[0] / v[1], 1)}
                        for k, v in sorted(cats.items())},
        "by_family": {k: rnd(mean(v), 1) for k, v in fams.items()},
        "fully_correct_documents": sum(1 for it in items if it["score_pct"] == 100.0),
        "json_parse_failures": sum(1 for it in items if not it["json_parsed"]),
        "median_prompt_tokens": median([it["metrics"]["prompt_tokens"] for it in items]),
        "median_ttft_s": rnd(median([it["metrics"]["ttft_s"] for it in items]), 2),
        "median_prefill_tps": rnd(median([it["metrics"]["prefill_tps"] for it in items]), 1),
        "median_decode_tps": rnd(median([it["metrics"]["decode_tps"] for it in items]), 2),
        "truncated_responses": sum(1 for it in items if it["metrics"]["finish_reason"] == "length"),
        "wall_time_s": rnd(wall, 1) if wall is not None else None,
    }


def oracle(messages: list[dict], wrong: bool = False) -> str | None:
    text = messages[-1]["content"]
    m = re.search(r"<document>\n(.*)\n</document>", text, re.S)
    if not m:
        return None
    doc = _ORACLE.get(hashlib.sha256(m.group(1).encode()).hexdigest())
    if doc is None:
        return None
    ans = doc["answers"]
    if wrong:
        ans = {k: near_miss(t, ans[k]) for k, t, _ in doc["questions"]}
    return "```json\n" + json.dumps(ans, indent=1) + "\n```"
