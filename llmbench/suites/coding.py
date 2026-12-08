"""Coding: original spec-driven tasks scored by hidden tests, plus generation speed.

Levels (--coding-level):
  expert   (default) mostly RISC-V assembly (RV32IM, GNU syntax) run in a checking emulator, plus two
           hard Python tasks. Assembly punishes what long-horizon coding punishes: every register,
           stack slot and struct offset is shared state, and the harness enforces the calling
           convention and memory bounds, so "almost right" code fails loudly.
  standard the original twelve single-function Python tasks plus the multi-stage order book.
  mixed    both.

The model sees only the spec. Its code runs in a separate `python3 -I` process with a scrubbed
environment, a temp working directory, CPU limits and per-case timeouts. This is isolation, not a
security sandbox - see README. Assembly never runs natively: it is interpreted by llmbench/rv32.py.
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

import re

from ..util import (asm_label_count, extract_asm, extract_code, fenced_blocks, mean, median, pct,
                    repetition_ratio, rnd)

RUNNER = Path(__file__).resolve().parent.parent / "sandbox_runner.py"
LEVELS = ("expert", "standard", "mixed")
QUICK_IDS = {"standard": ["parse_duration", "dose_schedule", "stack_vm", "spreadsheet"],
             "expert": ["bignum", "msort", "linker"]}
QUICK_IDS["mixed"] = QUICK_IDS["expert"] + QUICK_IDS["standard"][:2]

SYSTEM = ("You are an expert Python engineer. You write correct, complete code that follows the "
          "specification exactly, including every edge case it describes.")
SYSTEM_ASM = ("You are an expert assembly programmer. You write correct, complete RISC-V assembly (RV32IM, GNU "
              "assembler syntax) that follows the specification, the memory rules and the calling convention "
              "exactly, including every edge case the specification describes.")

ASM_ENV = """Target and test harness (the same for every assembly task):
- RV32IM: 32-bit RISC-V, base integer ISA plus the M extension (mul/mulh/mulhu/div/divu/rem/remu).
  Little-endian. No compressed (C), floating-point, atomic, Zb* or CSR instructions; no ecall/ebreak.
- GNU assembler syntax (a .s file). Standard pseudo-instructions work (li, la, mv, not, neg, j, jr, call,
  tail, ret, beqz/bnez/bltz/bgez/blez/bgtz, bgt/ble/bgtu/bleu, seqz/snez, nop), as do %hi/%lo,
  %pcrel_hi/%pcrel_lo, numeric local labels (1: with 1b/1f), .equ/.set, .macro/.endm and the usual data
  directives (.byte .half .word .ascii .asciz .zero .align .balign). Comments start with #. There is no C
  preprocessor and no C library: the only external functions are the harness functions the task names.
- Calling convention: standard ILP32. Arguments in a0-a7, result in a0, return with `ret`. On return, s0-s11,
  sp, gp and tp must hold their values from entry; t0-t6, a0-a7 and ra may be changed. Harness functions you
  call obey the same convention and DO overwrite every caller-saved register (t0-t6, a0-a7 apart from their
  result, and ra). sp is 16-byte aligned on entry and must be 16-byte aligned whenever you call a harness
  function.
- Memory is checked on every access. You may only touch your own .data/.bss/.rodata, your stack (64 KiB below
  the entry sp; nothing at or above the entry sp), and the buffers you are given, within their stated sizes.
  Input buffers are read-only unless the task says otherwise; output buffers start out full of garbage.
  Halfword and word loads/stores must be naturally aligned (2 / 4 bytes) or they fault. .text and .rodata are
  read-only. Registers hold garbage on entry apart from the arguments, sp and ra.
- Every test starts from a fresh copy of your program, so static data is re-initialised for each test (but
  persists across the calls made within one test). Each call may execute at most {steps:,} instructions. That
  limit only stops runaway loops: it is at least ten times what a straightforward implementation needs, so
  write simple, correct code rather than fast code (a task states any performance rule it has).
- Define every required function as a label in .text (.globl is optional). Helper functions and data are fine.
"""


def level_of(task) -> tuple:
    return tuple(task.TASK.get("levels", ("standard",)))


def is_asm(task) -> bool:
    return getattr(task, "LANG", "python") == "rv32"


def lang_of(task) -> str:
    return "asm" if is_asm(task) else "python"


def load_tasks(level: str | None = None):
    import llmbench.data.coding as pkg

    mods = []
    for info in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda i: i.name):
        if info.name.startswith("t") and info.name[1:3].isdigit():
            mods.append(importlib.import_module(f"{pkg.__name__}.{info.name}"))
    if level and level != "mixed":
        mods = [t for t in mods if level in level_of(t)]
    return mods


def symbols_of(task, stage=None) -> list:
    syms = getattr(task, "SYMBOLS", None) or [task.TASK["entry_point"]]
    return list(syms(stage) if callable(syms) else syms)


def system_prompt(task) -> str:
    return SYSTEM_ASM if is_asm(task) else SYSTEM


def _what(task) -> tuple[str, str]:
    return ("program", "asm") if is_asm(task) else ("solution", "python")


def budget_note(task, cfg) -> str:
    """Tell the model its token budget. Reasoning models otherwise tend to draft and re-verify the
    whole program in their reasoning and run out of tokens before writing any answer."""
    if cfg is None:
        return ""
    what, _ = _what(task)
    note = (f"\n\nOutput budget: {cfg.coding_max_tokens:,} tokens for your whole reply, reasoning included. A reply "
            f"that runs out before its code block is complete scores nothing, so plan briefly and write the {what} "
            f"once; do not draft all of it in your reasoning and then copy it out.")
    fixes = getattr(cfg, "fix_attempts", 0)
    if fixes > 0:
        note += f" If hidden tests fail you will see which ones and get {fixes} more {'try' if fixes == 1 else 'tries'}."
    return note


def build_prompt(task, cfg=None) -> str:
    entry = task.TASK["entry_point"]
    if is_asm(task):
        return (task.PROMPT.strip() + "\n\n" + ASM_ENV.format(steps=getattr(task, "STEPS", 2_000_000))
                + "\nReply with the complete program in a single ```asm code block." + budget_note(task, cfg))
    return (
        task.PROMPT.strip()
        + "\n\nRequirements:\n"
        "- Python 3.10+, standard library only.\n"
        f"- Define `{entry}` at module top level (helper functions and classes are fine).\n"
        "- Do not read input, print, or include tests or example usage at top level.\n"
        "- Reply with the complete solution in a single ```python code block."
        + budget_note(task, cfg)
    )


def extract(task, text: str, stage=None) -> str:
    if not text:
        return ""
    if is_asm(task):
        return extract_asm(text, symbols_of(task, stage))
    return extract_code(text, task.TASK["entry_point"])


def build_stage_prompt(task, stage: int, cfg=None) -> str:
    """Stage 1 is the normal prompt; later stages are follow-up change requests in the same chat."""
    if stage == 1:
        return build_prompt(task, cfg)
    budget = f" The output budget is still {cfg.coding_max_tokens:,} tokens, reasoning included." if cfg else ""
    if is_asm(task):
        return (task.STAGES[stage - 1]["prompt"].strip()
                + "\n\nThe tests of every earlier stage still run. Reply with the complete updated program "
                  "(not a diff) in a single ```asm code block." + budget)
    return (task.STAGES[stage - 1]["prompt"].strip()
            + "\n\nReply with the complete updated module (not a diff) in a single ```python code block." + budget)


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


def run_tests(task, code: str, timeout: float | None = None, stage: int | None = None) -> dict:
    total = len(stage_cases(task, stage))
    timeout = timeout or getattr(task, "RUN_TIMEOUT", 90.0)
    if not code.strip():
        return {"passed": 0, "total": total, "load_error": "no code found in response", "cases": []}
    with tempfile.TemporaryDirectory(prefix="llmbench_") as td:
        sol = Path(td) / ("solution.s" if is_asm(task) else "solution.py")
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
            res["load_error"] = res["load_error"].replace(str(sol), sol.name)
    cases = res.get("cases", [])
    return {
        "passed": sum(1 for c in cases if c["passed"]),
        "total": total,
        "load_error": res.get("load_error"),
        "build_error": bool(res.get("load_error")),   # did not assemble / import / define the labels
        "cases": cases,
    }


BUDGET_PREFIX = "Your previous reply hit the output limit"
NO_ANSWER = "[No reply text: the output limit was reached while still reasoning.]"
LOOP_RATIO = 8.0          # repetition_ratio above this = the reasoning was going round in circles
DRAFT_CHARS = 24000       # cap on a reasoning draft quoted back to the model


def reasoning_draft(task, text: str, stage=None) -> tuple[str, bool] | None:
    """The most complete program draft in fenced blocks of the model's reasoning, if any: (body, cut_off)."""
    best, best_key = None, None
    for i, (body, cut) in enumerate(fenced_blocks(text)):
        if len(body.strip()) < 200:
            continue
        if is_asm(task):
            score = asm_label_count(body, symbols_of(task, stage))
        else:
            score = int(bool(re.search(rf"^\s*(?:async\s+)?(?:def|class)\s+{re.escape(task.TASK['entry_point'])}\b",
                                       body, re.M)))
        if score and (best_key is None or (score, i) >= best_key):
            best, best_key = (body, cut), (score, i)
    return best


def _ask_and_test(client, cfg, task, messages, stage=None):
    """One request plus its test run. A reply cut off while still reasoning is reported as such
    instead of being sent to the tests as an empty program."""
    r = client.chat(messages, max_tokens=cfg.coding_max_tokens)
    code = extract(task, r.content, stage)
    m = r.metrics()
    rep = repetition_ratio(r.reasoning or r.content or "")
    info = {"cut_off": m["finish_reason"] == "length", "repetition": round(rep, 1), "reasoning_loop": rep >= LOOP_RATIO}
    info["no_answer"] = info["cut_off"] and not code.strip()
    total = len(stage_cases(task, stage))
    if r.error and not code:
        tr = {"passed": 0, "total": total, "load_error": f"request failed: {r.error}", "cases": []}
    elif info["no_answer"]:
        what, _ = _what(task)
        tr = {"passed": 0, "total": total, "cases": [],
              "load_error": f"no {what}: hit the token limit while still reasoning"
                            + (" (reasoning was repeating itself)" if info["reasoning_loop"] else "")}
    else:
        tr = run_tests(task, code, stage=stage)
    info["build_error"] = bool(tr.get("build_error")) and not info["cut_off"]
    return r, code, m, tr, info


BUILD_RETRIES = 1   # extra retries, per task or stage, for code that does not assemble/load


def _retry_budget(cfg) -> dict:
    return {"fix": cfg.fix_attempts, "build": BUILD_RETRIES if cfg.fix_attempts > 0 else 0}


def _next_retry(info: dict, budget: dict) -> str | None:
    """'build': a free retry because the code did not assemble or load (a developer would run the assembler
    before submitting; GNU as lists every error at once), 'fix': a normal fix attempt, None: out of attempts."""
    if info.get("build_error") and budget["build"] > 0:
        budget["build"] -= 1
        return "build"
    if budget["fix"] > 0:
        budget["fix"] -= 1
        return "fix"
    return None


def _log_tail(m: dict, tr: dict, info: dict) -> str:
    return (f"{m['completion_tokens']} tok, {m['decode_tps']} tok/s, {m['total_s']}s"
            + (" (truncated: hit max_tokens)" if info["cut_off"] else "")
            + (f" | {tr['load_error'][:120]}" if tr.get("load_error") else ""))


def budget_message(task, r, tr: dict, info: dict, stage=None) -> str:
    """Follow-up for a reply that hit max_tokens: hand back its own draft (or where its reasoning got to)
    and ask for the finished program, instead of letting it think from scratch and run out again."""
    what, fence = _what(task)
    n = r.metrics().get("completion_tokens") or 0
    if not info["no_answer"]:
        result = tr["load_error"] if tr.get("load_error") else f"it passed {tr['passed']}/{tr['total']} hidden tests"
        return (f"{BUDGET_PREFIX} ({n:,} tokens) before the {what} was complete, so its end is missing ({result}). "
                f"Keep your reasoning brief so the whole {what} fits, and reply with the complete {what} in a single "
                f"```{fence} code block.")
    parts = [f"{BUDGET_PREFIX} ({n:,} tokens) while you were still reasoning, before you wrote the {what}, "
             f"so there was nothing to test."]
    if info["reasoning_loop"]:
        parts.append("Your reasoning had started going round in circles.")
    draft = reasoning_draft(task, (r.reasoning or "") + "\n" + (r.content or ""), stage)
    if draft:
        body, cut = draft
        parts.append(f"The latest draft in your reasoning{' (cut off)' if cut else ''} was:\n```{fence}\n"
                     f"{body[:DRAFT_CHARS].strip()}\n```\nStart from it rather than from scratch.")
    elif not info["reasoning_loop"] and (r.reasoning or "").strip():
        parts.append(f'Your reasoning ended with:\n"""\n...{r.reasoning.strip()[-3000:]}\n"""')
    parts.append(f"Do not re-derive or re-verify everything. Keep any reasoning short and write the complete {what} "
                 f"now: a complete {what} that runs earns credit for every test it passes, an unfinished one earns "
                 f"none. Reply with the complete {what} in a single ```{fence} code block.")
    return "\n\n".join(parts)


def feedback_message(tr: dict, task=None, r=None, info=None, stage=None) -> str:
    asm = task is not None and is_asm(task)
    if r is not None and info and info["cut_off"]:
        return budget_message(task, r, tr, info, stage)
    if tr.get("build_error"):
        body = (f"Your program could not be assembled:\n{tr['load_error']}\n\nFix every error listed." if asm
                else f"Your code could not be loaded:\n{tr['load_error']}")
    elif tr.get("load_error"):
        body = f"Your {'program' if asm else 'code'} could not be run:\n{tr['load_error']}"
    else:
        fails = [c for c in tr["cases"] if not c["passed"]][:5]
        body = (f"Your solution passed {tr['passed']}/{tr['total']} hidden tests. Failing cases (up to 5):\n"
                + "\n".join(f"- {c['name']}: {c['message']}" for c in fails))
    if asm:
        return body + "\n\nFix the program. Reply with the complete corrected program in a single ```asm code block."
    return body + "\n\nFix the code. Reply with the complete corrected solution in a single ```python code block."


def _run_task(client, cfg, ctx, task) -> dict:
    if is_staged(task):
        return _run_staged_task(client, cfg, ctx, task)
    tid = task.TASK["id"]
    messages = [{"role": "system", "content": system_prompt(task)},
                {"role": "user", "content": build_prompt(task, cfg)}]
    attempts = []
    budget = _retry_budget(cfg)
    attempt = 0
    while True:
        attempt += 1
        r, code, m, tr, info = _ask_and_test(client, cfg, task, messages)
        attempts.append({
            "attempt": attempt,
            "passed": tr["passed"],
            "total": tr["total"],
            "load_error": tr.get("load_error"),
            "failures": [c for c in tr["cases"] if not c["passed"]][:10],
            **info,
            "metrics": m,
            "code": code,
        })
        ctx.transcript("coding", f"{tid}#{attempt}", messages, r)
        done = tr["passed"] == tr["total"] or bool(r.error)
        retry = None if done else _next_retry(info, budget)
        attempts[-1]["retry"] = retry
        status = "PASS" if tr["passed"] == tr["total"] else f"{tr['passed']}/{tr['total']}"
        ctx.log(f"  [{tid}] attempt {attempt}: {status} | {_log_tail(m, tr, info)}"
                + (" [free retry: did not assemble/load]" if retry == "build" else ""))
        if retry is None:
            break
        messages = messages + [
            {"role": "assistant", "content": r.content or NO_ANSWER},
            {"role": "user", "content": feedback_message(tr, task, r, info)},
        ]
    solved_at = next((a["attempt"] for a in attempts if a["passed"] == a["total"]), None)
    return {
        "id": tid,
        "title": task.TASK["title"],
        "difficulty": task.TASK["difficulty"],
        "lang": lang_of(task),
        "final_tests": f"{attempts[-1]['passed']}/{attempts[-1]['total']}",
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
    n = len(task.STAGES)
    latest_only = getattr(task, "CONTEXT", "full") == "latest"
    messages = [{"role": "system", "content": system_prompt(task)}]
    own_stage_pass: dict[str, bool] = {}
    stages = []
    t0 = time.perf_counter()
    stopped = None
    for k in range(1, n + 1):
        if latest_only:
            messages = _collapse_history(messages)
        messages = messages + [{"role": "user", "content": build_stage_prompt(task, k, cfg)}]
        names = [c[0] for c in stage_cases(task, k)]
        attempts = []
        budget = _retry_budget(cfg)
        attempt = 0
        while True:
            attempt += 1
            r, code, m, tr, info = _ask_and_test(client, cfg, task, messages, k)
            res = {c["name"]: c["passed"] for c in tr["cases"]}
            new = [nm for nm in names if nm.startswith(f"s{k}:")]
            old = [nm for nm in names if not nm.startswith(f"s{k}:")]
            attempts.append({
                "attempt": attempt, "passed": tr["passed"], "total": tr["total"],
                "new_passed": sum(1 for nm in new if res.get(nm)), "new_total": len(new),
                "old_passed": sum(1 for nm in old if res.get(nm)), "old_total": len(old),
                "load_error": tr.get("load_error"),
                "failures": [c for c in tr["cases"] if not c["passed"]][:10],
                **info, "results": res, "metrics": m, "code": code,
            })
            ctx.transcript("coding", f"{tid}#stage{k}.{attempt}", messages, r)
            messages = messages + [{"role": "assistant", "content": r.content or NO_ANSWER}]
            a = attempts[-1]
            done = tr["passed"] == tr["total"] or bool(r.error)
            retry = a["retry"] = None if done else _next_retry(info, budget)
            ctx.log(f"  [{tid}] stage {k}/{n} attempt {attempt}: "
                    f"{'PASS' if tr['passed'] == tr['total'] else str(tr['passed']) + '/' + str(tr['total'])} "
                    f"(new {a['new_passed']}/{a['new_total']}, earlier stages {a['old_passed']}/{a['old_total']}) | "
                    + _log_tail(m, tr, info) + (" [free retry: did not assemble/load]" if retry == "build" else ""))
            if retry is None:
                break
            messages = messages + [{"role": "user", "content": feedback_message(tr, task, r, info, k)}]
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
        "lang": lang_of(task),
        "context": "latest program only" if latest_only else "full conversation",
        "stages_total": n,
        "stages_completed": len(stages),
        "stages_solved": sum(1 for st in stages if st["solved"]),
        "stages_solved_first_try": sum(1 for st in stages if st["solved_at_attempt"] == 1),
        "final_tests_passed": last["passed"] if len(stages) == n else 0,
        "final_tests_total": len(all_names),
        "regression_events": sum(len(st["regressions"]) for st in stages),
        "regressed_at_end": final_regressed,
        "total_tokens": sum(a["metrics"]["completion_tokens"] or 0 for a in all_attempts),
        "no_answer_responses": sum(1 for a in all_attempts if a.get("no_answer")),
        "repetitive_reasoning": sum(1 for a in all_attempts if a.get("reasoning_loop")),
        "median_decode_tps": rnd(median([a["metrics"]["decode_tps"] for a in all_attempts]), 2),
        "wall_s": rnd(time.perf_counter() - t0, 1),
        "stopped": stopped,
        "stages": stages,
    }


_SUPERSEDED = "[Earlier version of the program omitted to save context; the latest version follows later.]"
_OLD_BUDGET = BUDGET_PREFIX + " here. [Details omitted to save context.]"


def _collapse_history(messages: list) -> list:
    """Keep every user turn but only the most recent assistant reply in full (bounded context).
    Old out-of-budget follow-ups (which can quote a long draft) are shortened too."""
    last = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=None)
    out = []
    for i, m in enumerate(messages):
        if m["role"] == "assistant" and i != last:
            m = dict(m, content=_SUPERSEDED)
        elif m["role"] == "user" and m["content"].startswith(BUDGET_PREFIX):
            m = dict(m, content=_OLD_BUDGET)
        out.append(m)
    return out


def select_tasks(cfg) -> list:
    level = getattr(cfg, "coding_level", "expert")
    if cfg.coding_tasks:
        wanted = set(cfg.coding_tasks)
        tasks = [t for t in load_tasks() if t.TASK["id"] in wanted]
        unknown = wanted - {t.TASK["id"] for t in tasks}
        if unknown:
            raise ValueError(f"unknown coding task id(s): {', '.join(sorted(unknown))}")
        return tasks
    tasks = load_tasks(level)
    if cfg.quick:
        tasks = [t for t in tasks if t.TASK["id"] in QUICK_IDS[level]]
    return tasks


def run(client, cfg, ctx) -> dict:
    tasks = select_tasks(cfg)
    if cfg.limit:
        tasks = tasks[: cfg.limit]
    t0 = time.perf_counter()
    if cfg.parallel > 1:
        with ThreadPoolExecutor(cfg.parallel) as ex:
            items = list(ex.map(lambda t: _run_task(client, cfg, ctx, t), tasks))
    else:
        items = [_run_task(client, cfg, ctx, t) for t in tasks]
    wall = time.perf_counter() - t0
    summary = summarize(items, wall)
    summary["level"] = "custom" if cfg.coding_tasks else getattr(cfg, "coding_level", "expert")
    loops = summary.get("repetitive_reasoning", 0) + sum(lh.get("repetitive_reasoning", 0)
                                                        for lh in summary.get("long_horizon", []))
    no_answer = summary.get("no_answer_responses", 0) + sum(lh.get("no_answer_responses", 0)
                                                            for lh in summary.get("long_horizon", []))
    if no_answer:
        ctx.log(f"  note: {no_answer} coding repl{'y' if no_answer == 1 else 'ies'} ran out of tokens before answering"
                + (f" ({loops} with repetitive reasoning)" if loops else "")
                + ". `bench.py diagnose <run dir>` shows what the reasoning was doing"
                + ("; thinking models often loop under greedy decoding, so try --temperature server"
                   if loops and cfg.temperature == 0 else "") + ".")
    return {"summary": summary, "items": items}


def summarize(items: list, wall: float | None = None) -> dict:
    staged = [it for it in items if it.get("kind") == "staged"]
    items = [it for it in items if it.get("kind") != "staged"]
    out = _summarize_single(items, wall)
    if staged:
        out["long_horizon"] = [{k: v for k, v in it.items() if k != "stages"} for it in staged]
    return out


def _summarize_single(items: list, wall: float | None = None) -> dict:
    n = len(items)
    by_lang: dict = {}
    for it in items:
        d = by_lang.setdefault(it.get("lang", "python"), {"tasks": 0, "solved_first_try": 0, "solved": 0,
                                                         "built_first_try": 0, "tests_first": 0, "tests_final": 0,
                                                         "tests_total": 0})
        d["tasks"] += 1
        a0 = it["attempts"][0]
        d["built_first_try"] += int(bool(a0.get("code", "").strip()) and not a0.get("no_answer")
                                    and not a0.get("build_error") and not (a0.get("load_error") or "").startswith("request failed"))
        d["solved_first_try"] += int(it["solved_first_try"])
        d["solved"] += int(it["solved"])
        d["tests_first"] += it["attempts"][0]["passed"]
        d["tests_final"] += it["attempts"][-1]["passed"]
        d["tests_total"] += it["attempts"][0]["total"]
    for d in by_lang.values():
        d["tests_first_try_pct"] = pct(d.pop("tests_first"), d["tests_total"])
        d["tests_final_pct"] = pct(d.pop("tests_final"), d.pop("tests_total"))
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
        "tests_passed_final_pct": pct(sum(it["attempts"][-1]["passed"] for it in items),
                                      sum(it["attempts"][-1]["total"] for it in items)),
        "by_difficulty": by_diff,
        "by_lang": by_lang,
        "median_decode_tps": rnd(median(tps), 2),
        "median_ttft_s": rnd(median([a["metrics"]["ttft_s"] for a in all_attempts]), 3),
        "mean_tokens_per_attempt": rnd(mean([a["metrics"]["completion_tokens"] for a in all_attempts]), 0),
        "total_generated_tokens": sum(a["metrics"]["completion_tokens"] or 0 for a in all_attempts),
        "median_time_to_solution_s": rnd(median([it["time_to_solution_s"] for it in items]), 2),
        "mean_first_attempt_s": rnd(mean([a["metrics"]["total_s"] for a in first]), 2),
        "truncated_responses": sum(1 for a in all_attempts if a["metrics"]["finish_reason"] == "length"),
        "no_answer_responses": sum(1 for a in all_attempts if a.get("no_answer")),
        "repetitive_reasoning": sum(1 for a in all_attempts if a.get("reasoning_loop")),
        "build_retries": sum(1 for a in all_attempts if a.get("retry") == "build"),
        "wall_time_s": rnd(wall, 1) if wall is not None else None,
    }


def oracle(messages: list[dict]) -> str | None:
    """Mock-server answer for selftest: return the reference solution."""
    first_user = next((m["content"] for m in messages if m["role"] == "user"), "")
    for t in load_tasks():  # staged tasks: the final reference passes every stage
        if t.PROMPT.strip() in first_user:
            fence = "asm" if is_asm(t) else "python"
            return f"Here is the solution.\n\n```{fence}\n" + t.REFERENCE.strip() + "\n```\n"
    return None
