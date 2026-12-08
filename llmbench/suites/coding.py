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


def build_stage_prompt(task, stage: int) -> str:
    """Stage 1 is the normal prompt; later stages are follow-up change requests in the same chat."""
    if stage == 1:
        return build_prompt(task)
    return (task.STAGES[stage - 1]["prompt"].strip()
            + "\n\nReply with the complete updated module (not a diff) in a single ```python code block.")


def is_staged(task) -> bool:
    return bool(getattr(task, "STAGES", None))


def _sandbox_env() -> dict:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONIOENCODING": "utf-8",
    }


def stage_cases(task, stage: int | None) -> list:
    if stage is None:
        return list(task.CASES)
    return [c for c in task.CASES if int(c[0].split(":", 1)[0][1:]) <= stage]


def run_tests(task, code: str, timeout: float = 90.0, stage: int | None = None) -> dict:
    total = len(stage_cases(task, stage))
    if not code.strip():
        return {"passed": 0, "total": total, "load_error": "no code found in response", "cases": []}
    with tempfile.TemporaryDirectory(prefix="llmbench_") as td:
        sol = Path(td) / "solution.py"
        out = Path(td) / "result.json"
        sol.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(RUNNER), task.__file__, str(sol), str(out)]
                + ([str(stage)] if stage is not None else []),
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
    if is_staged(task):
        return _run_staged_task(client, cfg, ctx, task)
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


def _run_staged_task(client, cfg, ctx, task) -> dict:
    """Multi-turn task: stage k arrives as a follow-up message; tests of stages 1..k run after each stage.

    A regression is a test from an earlier stage that passed at the end of its own stage and fails later.
    """
    tid = task.TASK["id"]
    entry = task.TASK["entry_point"]
    n = len(task.STAGES)
    messages = [{"role": "system", "content": SYSTEM}]
    own_stage_pass: dict[str, bool] = {}
    stages = []
    t0 = time.perf_counter()
    stopped = None
    for k in range(1, n + 1):
        messages = messages + [{"role": "user", "content": build_stage_prompt(task, k)}]
        names = [c[0] for c in stage_cases(task, k)]
        attempts = []
        for attempt in range(1 + cfg.fix_attempts):
            r = client.chat(messages, max_tokens=cfg.coding_max_tokens)
            code = extract_code(r.content, entry) if r.content else ""
            if r.error and not code:
                tr = {"passed": 0, "total": len(names), "load_error": f"request failed: {r.error}", "cases": []}
            else:
                tr = run_tests(task, code, stage=k)
            res = {c["name"]: c["passed"] for c in tr["cases"]}
            new = [nm for nm in names if nm.startswith(f"s{k}:")]
            old = [nm for nm in names if not nm.startswith(f"s{k}:")]
            m = r.metrics()
            attempts.append({
                "attempt": attempt + 1, "passed": tr["passed"], "total": tr["total"],
                "new_passed": sum(1 for nm in new if res.get(nm)), "new_total": len(new),
                "old_passed": sum(1 for nm in old if res.get(nm)), "old_total": len(old),
                "load_error": tr.get("load_error"),
                "failures": [c for c in tr["cases"] if not c["passed"]][:10],
                "results": res, "metrics": m, "code": code,
            })
            ctx.transcript("coding", f"{tid}#stage{k}.{attempt + 1}", messages, r)
            messages = messages + [{"role": "assistant", "content": r.content or ""}]
            a = attempts[-1]
            trunc = " (truncated: hit max_tokens)" if m["finish_reason"] == "length" else ""
            ctx.log(f"  [{tid}] stage {k}/{n} attempt {attempt + 1}: "
                    f"{'PASS' if tr['passed'] == tr['total'] else str(tr['passed']) + '/' + str(tr['total'])} "
                    f"(new {a['new_passed']}/{a['new_total']}, earlier stages {a['old_passed']}/{a['old_total']}) | "
                    f"{m['completion_tokens']} tok, {m['decode_tps']} tok/s, {m['total_s']}s{trunc}"
                    + (f" | {tr['load_error'][:120]}" if tr.get("load_error") else ""))
            if tr["passed"] == tr["total"] or r.error:
                break
            if attempt < cfg.fix_attempts:
                messages = messages + [{"role": "user", "content": feedback_message(tr)}]
        final = attempts[-1]
        regressions = [nm for nm in names if not nm.startswith(f"s{k}:")
                       and own_stage_pass.get(nm) and not final["results"].get(nm)]
        for nm in names:
            if nm.startswith(f"s{k}:"):
                own_stage_pass[nm] = bool(final["results"].get(nm))
        solved_at = next((a["attempt"] for a in attempts if a["passed"] == a["total"]), None)
        stages.append({
            "stage": k, "title": task.STAGES[k - 1]["title"], "solved": solved_at is not None,
            "solved_at_attempt": solved_at, "tests": f"{final['passed']}/{final['total']}",
            "regressions": regressions, "attempts": attempts,
        })
        if final["load_error"] and final["load_error"].startswith("request failed"):
            stopped = f"stopped at stage {k}: {final['load_error'][:200]}"
            ctx.log(f"  [{tid}] {stopped}")
            break
    last = stages[-1]["attempts"][-1]
    last_res = last["results"]
    all_names = [c[0] for c in stage_cases(task, n)]
    final_regressed = [nm for nm in all_names if own_stage_pass.get(nm) and not last_res.get(nm)] if len(stages) == n else []
    all_attempts = [a for st in stages for a in st["attempts"]]
    return {
        "id": tid,
        "title": task.TASK["title"],
        "difficulty": task.TASK["difficulty"],
        "kind": "staged",
        "stages_total": n,
        "stages_completed": len(stages),
        "stages_solved": sum(1 for st in stages if st["solved"]),
        "stages_solved_first_try": sum(1 for st in stages if st["solved_at_attempt"] == 1),
        "final_tests_passed": last["passed"] if len(stages) == n else 0,
        "final_tests_total": len(all_names),
        "regression_events": sum(len(st["regressions"]) for st in stages),
        "regressed_at_end": final_regressed,
        "total_tokens": sum(a["metrics"]["completion_tokens"] or 0 for a in all_attempts),
        "median_decode_tps": rnd(median([a["metrics"]["decode_tps"] for a in all_attempts]), 2),
        "wall_s": rnd(time.perf_counter() - t0, 1),
        "stopped": stopped,
        "stages": stages,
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
    staged = [it for it in items if it.get("kind") == "staged"]
    items = [it for it in items if it.get("kind") != "staged"]
    out = _summarize_single(items, wall)
    if staged:
        out["long_horizon"] = [{k: v for k, v in it.items() if k != "stages"} for it in staged]
    return out


def _summarize_single(items: list, wall: float | None = None) -> dict:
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
    for t in load_tasks():  # staged tasks: the final reference passes every stage
        if t.PROMPT.strip() in first_user:
            return "Here is the solution.\n\n```python\n" + t.REFERENCE.strip() + "\n```\n"
    return None
