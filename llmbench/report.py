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
    if co:
        rows.append(("Coding pass@1", f"{co.get('solved_first_try')}/{co.get('tasks')} ({_fmt(co.get('pass_at_1_pct'), '%')})"))
        rows.append(("Coding solved incl. fix attempts", f"{co.get('solved_with_fixes')}/{co.get('tasks')} ({_fmt(co.get('pass_with_fixes_pct'), '%')})"))
        rows.append(("Coding hidden tests passed (1st try)", _fmt(co.get("tests_passed_first_try_pct"), "%")))
        rows.append(("Coding decode speed (tok/s, median)", _fmt(co.get("median_decode_tps"))))
        rows.append(("Coding median time-to-solution (s)", _fmt(co.get("median_time_to_solution_s"))))
    if me:
        rows.append(("Medical accuracy", f"{me.get('correct')}/{me.get('questions')} ({_fmt(me.get('accuracy_pct'), '%')})"))
        saf = _g(me, "by_category", "safety")
        if saf:
            rows.append(("Medical hallucination traps", f"{saf['correct']}/{saf['total']}"))
        calc = _g(me, "by_category", "calculation")
        if calc:
            rows.append(("Medical calculations", f"{calc['correct']}/{calc['total']}"))
    if le:
        rows.append(("Legal review field accuracy", _fmt(le.get("accuracy_pct"), "%")))
        for cat in ("not_stated", "amended", "draft_trap", "precedence", "reasoning", "drafting_errors"):
            c = _g(le, "by_category", cat)
            if c:
                rows.append((f"Legal: {cat.replace('_', ' ')}", _fmt(c.get("accuracy_pct"), "%")))
    return rows


def summary_markdown(res: dict) -> str:
    meta = res.get("meta", {})
    out = [f"# llmbench results: {meta.get('model')}", "",
           f"- Endpoint: `{meta.get('base_url')}`",
           f"- Started: {meta.get('started')}  |  Duration: {_fmt(meta.get('duration_s'))} s",
           f"- Settings: temperature={meta.get('temperature')}, seed={meta.get('seed')}, "
           f"reasoning_effort={meta.get('reasoning_effort') or 'server default'}, tag={meta.get('tag') or '-'}", ""]
    out += ["## Headline", "", "| Metric | Value |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in headline(res)]

    co = res.get("coding")
    if co:
        out += ["", "## Coding tasks", "", "| Task | Difficulty | 1st try | Solved | Tokens | tok/s | Time to solution (s) |",
                "|---|---|---|---|---|---|---|"]
        for it in co["items"]:
            a0 = it["attempts"][0]["metrics"]
            out.append(f"| {it['id']} | {it['difficulty']} | {it['first_try_tests']} | "
                       f"{'yes (attempt ' + str(it['solved_at_attempt']) + ')' if it['solved'] else 'no'} | "
                       f"{a0['completion_tokens']} | {_fmt(a0['decode_tps'])} | {_fmt(it['time_to_solution_s'])} |")
    me = res.get("medical")
    if me:
        out += ["", "## Medical by category", "", "| Category | Correct | Accuracy |", "|---|---|---|"]
        for k, v in me["summary"]["by_category"].items():
            out.append(f"| {k} | {v['correct']}/{v['total']} | {_fmt(v['accuracy_pct'], '%')} |")
        wrong = [i for i in me["items"] if not i["correct"]]
        if wrong:
            out += ["", "Missed questions: " + ", ".join(f"`{i['id']}` (got {i['got']}, want {i['expected']})" for i in wrong)]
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
