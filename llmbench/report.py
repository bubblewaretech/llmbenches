"""Markdown summaries and multi-run comparison tables."""
from __future__ import annotations

import json
from pathlib import Path


def _g(d, *path, default=None):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d


def _fmt(v, suffix=""):
    if v is None:
        return "-"
    if isinstance(v, float):
        if abs(v) < 10:
            v = f"{v:.3f}".rstrip("0").rstrip(".") if v else "0"
        else:
            v = f"{v:,.1f}".rstrip("0").rstrip(".")
    return f"{v}{suffix}"


def _ctx_label(k) -> str:
    k = int(k)
    return f"{k // 1024}K" if k >= 1024 and k % 1024 == 0 else str(k)


def headline(res: dict) -> list[tuple[str, str]]:
    sp = _g(res, "speed", "summary") or {}
    co = _g(res, "coding", "summary") or {}
    me = _g(res, "medical", "summary") or {}
    le = _g(res, "legal", "summary") or {}
    rows = []
    if sp:
        rows.append(("Decode speed (tok/s)", _fmt(sp.get("decode_tps"))))
        if sp.get("server_decode_tps"):
            rows.append(("Decode speed, server-reported (tok/s)", _fmt(sp.get("server_decode_tps"))))
        rows.append(("TTFT, short prompt (s)", _fmt(sp.get("short_prompt_ttft_s"))))
        for k, v in (sp.get("prefill") or {}).items():
            rows.append((f"Prefill ~{_ctx_label(k)} prompt: TTFT s / tok/s",
                         f"{_fmt(v.get('ttft_s'))} / {_fmt(v.get('prefill_tps'))}"))
        if sp.get("cached_ttft_s") is not None:
            rows.append(("Cached-prefix TTFT (s)", _fmt(sp.get("cached_ttft_s"))))
        for k, v in (sp.get("concurrency_aggregate_tps") or {}).items():
            rows.append((f"Aggregate tok/s, {k} parallel stream{'s' if str(k) != '1' else ''}", _fmt(v)))
    if co and co.get("tasks"):
        if co.get("level"):
            rows.append(("Coding level", co["level"]))
        rows.append(("Coding pass@1", f"{co.get('solved_first_try')}/{co.get('tasks')} ({_fmt(co.get('pass_at_1_pct'), '%')})"))
        rows.append(("Coding solved incl. fix attempts", f"{co.get('solved_with_fixes')}/{co.get('tasks')} ({_fmt(co.get('pass_with_fixes_pct'), '%')})"))
        rows.append(("Coding hidden tests passed (1st try)", _fmt(co.get("tests_passed_first_try_pct"), "%")))
        if co.get("tests_passed_final_pct") is not None:
            rows.append(("Coding hidden tests passed (after fixes)", _fmt(co.get("tests_passed_final_pct"), "%")))
        langs = co.get("by_lang") or {}
        if len(langs) > 1 or "asm" in langs:
            for lang, d in langs.items():
                label = "RV32 asm" if lang == "asm" else lang.capitalize()
                rows.append((f"Coding {label}: solved 1st try / with fixes",
                             f"{d['solved_first_try']}/{d['tasks']} / {d['solved']}/{d['tasks']}"))
                rows.append((f"Coding {label}: hidden tests 1st try / final",
                             f"{_fmt(d['tests_first_try_pct'], '%')} / {_fmt(d['tests_final_pct'], '%')}"))
                if "built_first_try" in d:
                    rows.append((f"Coding {label}: {'assembled' if lang == 'asm' else 'loaded'} on 1st try",
                                 f"{d['built_first_try']}/{d['tasks']}"))
        if co.get("truncated_responses"):
            rows.append(("Coding responses cut off at max tokens", str(co["truncated_responses"])))
        if co.get("build_retries"):
            rows.append(("Coding free retries for code that did not assemble/load", str(co["build_retries"])))
        if co.get("no_answer_responses"):
            rows.append(("Coding replies with no answer (token budget spent reasoning)",
                         f"{co['no_answer_responses']}"
                         + (f", {co['repetitive_reasoning']} with repetitive reasoning" if co.get("repetitive_reasoning") else "")))
        rows.append(("Coding decode speed (tok/s, median)", _fmt(co.get("median_decode_tps"))))
        rows.append(("Coding median time-to-solution (s)", _fmt(co.get("median_time_to_solution_s"))))
    for lh in (co or {}).get("long_horizon") or []:
        name = f"Long-horizon {lh['id']}"
        rows.append((f"{name}: stages solved", f"{lh['stages_solved']}/{lh['stages_total']} "
                                                 f"({lh['stages_solved_first_try']} on first try)"))
        rows.append((f"{name}: all tests at final stage",
                     f"{lh['final_tests_passed']}/{lh['final_tests_total']} "
                     f"({_fmt(100.0 * lh['final_tests_passed'] / lh['final_tests_total'], '%')})"))
        rows.append((f"{name}: regressions (earlier tests broken later)",
                     f"{lh['regression_events']} events, {len(lh['regressed_at_end'])} still broken at end"))
        if lh.get("no_answer_responses"):
            rows.append((f"{name}: replies with no answer (token budget spent reasoning)", str(lh["no_answer_responses"])))
    if me:
        if me.get("questions"):
            rows.append(("Medical bank accuracy", f"{me.get('correct')}/{me.get('questions')} ({_fmt(me.get('accuracy_pct'), '%')})"))
            for cat, label in (("contraindication", "contraindication flips"), ("multi_select", "select-all (exact set)"),
                               ("calculation", "calculations"), ("abstention", "abstention (missing vs buried data)"),
                               ("safety", "hallucination / false-premise traps")):
                c = _g(me, "by_category", cat)
                if c:
                    rows.append((f"Medical: {label}", f"{c['correct']}/{c['total']}"))
        cs = me.get("cases")
        if cs:
            rows.append(("Medical generated cases: field accuracy", f"{cs['fields_correct']}/{cs['fields']} ({_fmt(cs['accuracy_pct'], '%')})"))
            rows.append(("Medical generated cases: fully correct", f"{cs['fully_correct_cases']}/{cs['cases']}"))
        if me.get("overall_pct") is not None and cs and me.get("questions"):
            rows.append(("Medical overall (mean of bank and cases)", _fmt(me.get("overall_pct"), "%")))
    if le:
        rows.append(("Legal review field accuracy", _fmt(le.get("accuracy_pct"), "%")))
        if le.get("documents"):
            rows.append(("Legal documents fully correct", f"{le.get('fully_correct_documents', 0)}/{le['documents']}"))
        order = ["calculation", "liability", "sla", "amendments", "notices", "term", "corporate",
                 "precedence", "deadline", "scenario", "amended", "unexecuted_trap", "draft_trap",
                 "not_stated", "risk_terms", "reasoning", "drafting_errors", "extraction"]
        cats = le.get("by_category") or {}
        for cat in sorted(cats, key=lambda c: order.index(c) if c in order else 99):
            rows.append((f"Legal: {cat.replace('_', ' ')}", _fmt(cats[cat].get("accuracy_pct"), "%")))
    return rows


def summary_markdown(res: dict) -> str:
    meta = res.get("meta", {})
    out = [f"# llmbench results: {meta.get('model')}", "",
           f"- Endpoint: `{meta.get('base_url')}`" + (f" ({meta['server']})" if meta.get("server") else ""),
           f"- Started: {meta.get('started')}  |  Duration: {_fmt(meta.get('duration_s'))} s",
           f"- Settings: temperature={meta.get('temperature')}, seed={meta.get('seed')}, "
           f"reasoning_effort={meta.get('reasoning_effort') or 'server default'}, tag={meta.get('tag') or '-'}", ""]
    out += ["## Headline", "", "| Metric | Value |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in headline(res)]

    co = res.get("coding")
    single = [it for it in (co or {}).get("items", []) if it.get("kind") != "staged"]
    if single:
        out += ["", "## Coding tasks", "", "| Task | Lang | Difficulty | 1st try | Final | Solved | Tokens | tok/s | Time to solution (s) |",
                "|---|---|---|---|---|---|---|---|---|"]
        for it in single:
            a0 = it["attempts"][0]["metrics"]
            out.append(f"| {it['id']} | {it.get('lang', 'python')} | {it['difficulty']} | {it['first_try_tests']} | "
                       f"{it.get('final_tests', it['first_try_tests'])} | "
                       f"{'yes (attempt ' + str(it['solved_at_attempt']) + ')' if it['solved'] else 'no'} | "
                       f"{a0['completion_tokens']} | {_fmt(a0['decode_tps'])} | {_fmt(it['time_to_solution_s'])} |")
    for it in [it for it in (co or {}).get("items", []) if it.get("kind") == "staged"]:
        out += ["", f"## Long-horizon task: {it['id']}", "",
                "Each stage is a follow-up change request in the same conversation. After every stage, the hidden tests "
                "of all stages so far are run; a regression is an earlier-stage test that passed at the end of its own "
                "stage and fails later.", "",
                "| Stage | Change request | New tests | Earlier-stage tests | Solved | Regressions | Tokens | tok/s |",
                "|---|---|---|---|---|---|---|---|"]
        for st in it["stages"]:
            a = st["attempts"][-1]
            toks = sum(x["metrics"]["completion_tokens"] or 0 for x in st["attempts"])
            out.append(f"| {st['stage']} | {st['title']} | {a['new_passed']}/{a['new_total']} | "
                       f"{(str(a['old_passed']) + '/' + str(a['old_total'])) if a['old_total'] else '-'} | "
                       f"{'yes (attempt ' + str(st['solved_at_attempt']) + ')' if st['solved'] else 'no'} | "
                       f"{', '.join(r.split(':', 1)[1] for r in st['regressions']) or '-'} | {toks} | "
                       f"{_fmt(a['metrics']['decode_tps'])} |")
        if it.get("stopped"):
            out += ["", f"Stopped early: {it['stopped']}"]
    me = res.get("medical")
    if me:
        bank = [i for i in me["items"] if i.get("part", "bank") == "bank"]
        if bank:
            out += ["", "## Medical question bank by category", "", "| Category | Correct | Accuracy |", "|---|---|---|"]
            for k, v in me["summary"]["by_category"].items():
                out.append(f"| {k} | {v['correct']}/{v['total']} | {_fmt(v['accuracy_pct'], '%')} |")
            wrong = [i for i in bank if not i["correct"]]
            if wrong:
                show = lambda v: ",".join(v) if isinstance(v, list) else v  # noqa: E731
                out += ["", "Missed questions: " + ", ".join(f"`{i['id']}` (got {show(i['got'])}, want {show(i['expected'])})"
                                                            for i in wrong)]
        cases = [i for i in me["items"] if i.get("part") == "case"]
        if cases:
            out += ["", "## Medical generated cases", "", "| Family | Fields correct | Accuracy |", "|---|---|---|"]
            for k, v in me["summary"]["cases"]["by_family"].items():
                out.append(f"| {k} | {v['correct']}/{v['total']} | {_fmt(v['accuracy_pct'], '%')} |")
            out += ["", "| Case | Score | Missed fields |", "|---|---|---|"]
            for c in cases:
                miss = [f"{r['key']} (got {r['got']}, want {r['expected']})" for r in c["fields"] if r["score"] < 1]
                out.append(f"| {c['id']} | {_fmt(c['score_pct'], '%')} | {'; '.join(miss) or '-'} |")
    le = res.get("legal")
    if le:
        out += ["", "## Legal review by category", "", "| Category | Score | Accuracy |", "|---|---|---|"]
        for k, v in le["summary"]["by_category"].items():
            out.append(f"| {k} | {v['score']}/{v['total']} | {_fmt(v['accuracy_pct'], '%')} |")
        out += ["", "| Document | Words | Score | Prompt tok | TTFT (s) | Misses |", "|---|---|---|---|---|---|"]
        for it in le["items"]:
            miss = [f"{r['key']}" for r in it["fields"] if r["score"] < 1]
            out.append(f"| {it['doc_id']} | {it['words']} | {_fmt(it['score_pct'], '%')} | {it['metrics']['prompt_tokens']} | "
                       f"{_fmt(it['metrics']['ttft_s'])} | {', '.join(miss) or '-'} |")
    return "\n".join(out) + "\n"


def compare(paths: list[str]) -> str:
    runs = []
    for p in paths:
        pp = Path(p)
        f = pp / "results.json" if pp.is_dir() else pp
        res = json.loads(f.read_text())
        label = res.get("meta", {}).get("model", f.parent.name)
        if res.get("meta", {}).get("tag"):
            label += f" [{res['meta']['tag']}]"
        runs.append((label, dict(headline(res))))
    keys: list[str] = []
    for _, h in runs:
        for k in h:
            if k not in keys:
                keys.append(k)
    out = ["| Metric | " + " | ".join(l for l, _ in runs) + " |", "|---|" + "---|" * len(runs)]
    for k in keys:
        out.append(f"| {k} | " + " | ".join(h.get(k, "-") for _, h in runs) + " |")
    return "\n".join(out) + "\n"
