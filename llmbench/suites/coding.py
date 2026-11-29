"""Coding: original spec-driven Python tasks scored by hidden tests, plus generation speed.

The model sees only the spec. Its code runs in a separate `python3 -I` process with a scrubbed
environment, a temp working directory, CPU limits and per-case timeouts. This is isolation, not a
security sandbox - see README.
"""
from __future__ import annotations

import importlib
import json
import os
import pkgutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..util import extract_code, mean, median, pct, rnd

RUNNER = Path(__file__).resolve().parent.parent / "sandbox_runner.py"
QUICK_IDS = ["parse_duration", "dose_schedule", "stack_vm", "spreadsheet"]

SYSTEM = ("You are an expert Python engineer. You write correct, complete code that follows the "
          "specification exactly, including every edge case it describes.")


def load_tasks():
    import llmbench.data.coding as pkg

    mods = []
    for info in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda i: i.name):
        if info.name.startswith("t") and info.name[1:3].isdigit():
            mods.append(importlib.import_module(f"{pkg.__name__}.{info.name}"))
    return mods


def build_prompt(task) -> str:
    entry = task.TASK["entry_point"]
    return (
        task.PROMPT.strip()
        + "\n\nRequirements:\n"
        "- Python 3.10+, standard library only.\n"
        f"- Define `{entry}` at module top level (helper functions and classes are fine).\n"
        "- Do not read input, print, or include tests or example usage at top level.\n"
        "- Reply with the complete solution in a single ```python code block."
    )


def _sandbox_env() -> dict:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONIOENCODING": "utf-8",
    }


def run_tests(task, code: str, timeout: float = 90.0) -> dict:
    total = len(task.CASES)
    if not code.strip():
        return {"passed": 0, "total": total, "load_error": "no code found in response", "cases": []}
    with tempfile.TemporaryDirectory(prefix="llmbench_") as td:
        sol = Path(td) / "solution.py"
        out = Path(td) / "result.json"
        sol.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(RUNNER), task.__file__, str(sol), str(out)],
                cwd=td, capture_output=True, text=True, timeout=timeout, env=_sandbox_env(),
            )
        except subprocess.TimeoutExpired:
            return {"passed": 0, "total": total, "load_error": f"test run exceeded {timeout}s", "cases": []}
        if not out.exists():
            tail = (proc.stderr or proc.stdout or "")[-800:]
            return {"passed": 0, "total": total, "load_error": f"test process crashed (exit {proc.returncode}): {tail}", "cases": []}
        res = json.loads(out.read_text(encoding="utf-8"))
        if res.get("load_error"):
            res["load_error"] = res["load_error"].replace(str(sol), "solution.py")
    cases = res.get("cases", [])
    return {
        "passed": sum(1 for c in cases if c["passed"]),
        "total": total,
        "load_error": res.get("load_error"),
        "cases": cases,
    }


def feedback_message(tr: dict) -> str:
    if tr.get("load_error"):
        body = f"Your code could not be loaded or run:\n{tr['load_error']}"
    else:
        fails = [c for c in tr["cases"] if not c["passed"]][:5]
        body = (f"Your solution passed {tr['passed']}/{tr['total']} hidden tests. Failing cases (up to 5):\n"
                + "\n".join(f"- {c['name']}: {c['message']}" for c in fails))
    return body + "\n\nFix the code. Reply with the complete corrected solution in a single ```python code block."


def _run_task(client, cfg, ctx, task) -> dict:
    tid = task.TASK["id"]
    entry = task.TASK["entry_point"]
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(task)}]
    attempts = []
    for attempt in range(1 + cfg.fix_attempts):
        r = client.chat(messages, max_tokens=cfg.coding_max_tokens)
        code = extract_code(r.content, entry) if r.content else ""
        if r.error and not code:
            tr = {"passed": 0, "total": len(task.CASES), "load_error": f"request failed: {r.error}", "cases": []}
        else:
            tr = run_tests(task, code)
        m = r.metrics()
        attempts.append({
            "attempt": attempt + 1,
            "passed": tr["passed"],
            "total": tr["total"],
            "load_error": tr.get("load_error"),
            "failures": [c for c in tr["cases"] if not c["passed"]][:10],
            "metrics": m,
            "code": code,
        })
        ctx.transcript("coding", f"{tid}#{attempt + 1}", messages, r)
        status = "PASS" if tr["passed"] == tr["total"] else f"{tr['passed']}/{tr['total']}"
        trunc = " (truncated: hit max_tokens)" if m["finish_reason"] == "length" else ""
        ctx.log(f"  [{tid}] attempt {attempt + 1}: {status} | {m['completion_tokens']} tok, "
                f"{m['decode_tps']} tok/s, {m['total_s']}s{trunc}"
                + (f" | {tr['load_error'][:120]}" if tr.get("load_error") else ""))
        if tr["passed"] == tr["total"] or r.error:
            break
        if attempt < cfg.fix_attempts:
            messages = messages + [
                {"role": "assistant", "content": r.content},
                {"role": "user", "content": feedback_message(tr)},
            ]
    solved_at = next((a["attempt"] for a in attempts if a["passed"] == a["total"]), None)
    return {
        "id": tid,
        "title": task.TASK["title"],
        "difficulty": task.TASK["difficulty"],
        "solved_first_try": solved_at == 1,
        "solved": solved_at is not None,
        "solved_at_attempt": solved_at,
        "first_try_tests": f"{attempts[0]['passed']}/{attempts[0]['total']}",
        "time_to_solution_s": rnd(sum(a["metrics"]["total_s"] or 0 for a in attempts[: solved_at]), 2) if solved_at else None,
        "attempts": attempts,
    }


def run(client, cfg, ctx) -> dict:
    tasks = load_tasks()
    if cfg.coding_tasks:
        wanted = set(cfg.coding_tasks)
        tasks = [t for t in tasks if t.TASK["id"] in wanted]
    elif cfg.quick:
        tasks = [t for t in tasks if t.TASK["id"] in QUICK_IDS]
    if cfg.limit:
        tasks = tasks[: cfg.limit]
    t0 = time.perf_counter()
    if cfg.parallel > 1:
        with ThreadPoolExecutor(cfg.parallel) as ex:
            items = list(ex.map(lambda t: _run_task(client, cfg, ctx, t), tasks))
    else:
        items = [_run_task(client, cfg, ctx, t) for t in tasks]
    wall = time.perf_counter() - t0
    return {"summary": summarize(items, wall), "items": items}


def summarize(items: list, wall: float | None = None) -> dict:
    n = len(items)
    all_attempts = [a for it in items for a in it["attempts"]]
    first = [it["attempts"][0] for it in items]
    by_diff: dict = {}
    for it in items:
        d = by_diff.setdefault(it["difficulty"], {"tasks": 0, "solved_first_try": 0, "solved": 0})
        d["tasks"] += 1
        d["solved_first_try"] += int(it["solved_first_try"])
        d["solved"] += int(it["solved"])
    tps = [a["metrics"]["decode_tps"] for a in all_attempts]
    return {
        "tasks": n,
        "solved_first_try": sum(int(it["solved_first_try"]) for it in items),
        "solved_with_fixes": sum(int(it["solved"]) for it in items),
        "pass_at_1_pct": pct(sum(int(it["solved_first_try"]) for it in items), n),
        "pass_with_fixes_pct": pct(sum(int(it["solved"]) for it in items), n),
        "tests_passed_first_try_pct": pct(sum(a["passed"] for a in first), sum(a["total"] for a in first)),
        "by_difficulty": by_diff,
        "median_decode_tps": rnd(median(tps), 2),
        "median_ttft_s": rnd(median([a["metrics"]["ttft_s"] for a in all_attempts]), 3),
        "mean_tokens_per_attempt": rnd(mean([a["metrics"]["completion_tokens"] for a in all_attempts]), 0),
        "total_generated_tokens": sum(a["metrics"]["completion_tokens"] or 0 for a in all_attempts),
        "median_time_to_solution_s": rnd(median([it["time_to_solution_s"] for it in items]), 2),
        "mean_first_attempt_s": rnd(mean([a["metrics"]["total_s"] for a in first]), 2),
        "truncated_responses": sum(1 for a in all_attempts if a["metrics"]["finish_reason"] == "length"),
        "wall_time_s": rnd(wall, 1) if wall is not None else None,
    }


def oracle(messages: list[dict]) -> str | None:
    """Mock-server answer for selftest: return the reference solution."""
    first_user = next((m["content"] for m in messages if m["role"] == "user"), "")
    for t in load_tasks():
        if t.PROMPT.strip() in first_user:
            return "Here is the solution.\n\n```python\n" + t.REFERENCE.strip() + "\n```\n"
    return None
