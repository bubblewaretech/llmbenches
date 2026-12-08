"""Executed in a separate, isolated interpreter:

    python3 -I sandbox_runner.py TASK_FILE SOLUTION_FILE RESULT_FILE [STAGE]

Loads the candidate solution, runs every case in TASK.CASES against it with a
per-case timeout, and writes a JSON result file. For a multi-stage task, STAGE=k
runs only the cases of stages 1..k (case names are prefixed "s<n>:"). Uses only the standard library
and never imports llmbench (the -I flag keeps the package off sys.path).

Assembly tasks (TASK module has LANG = "rv32"): the solution file is RISC-V assembly. It is assembled
with rv32.py (loaded by path from this directory) and the resulting Program object is what each case
receives instead of a Python function.
"""
import importlib.util
import json
import os
import signal
import sys
import traceback

PER_CASE_TIMEOUT = 5.0


class _CaseTimeout(BaseException):
    pass


def _alarm(signum, frame):
    raise _CaseTimeout()


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _short(x, n=300):
    try:
        s = repr(x)
    except Exception:  # noqa: BLE001
        s = f"<unrepresentable {type(x).__name__}>"
    return s if len(s) <= n else s[:n] + "...(truncated)"


def main():
    task_path, sol_path, out_path = sys.argv[1:4]
    stage = int(sys.argv[4]) if len(sys.argv) > 4 else None
    result = {"load_error": None, "cases": []}
    try:
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_CPU, (240, 245))
        except Exception:  # noqa: BLE001
            pass
        task = _load(task_path, "_bench_task")
        entry = task.TASK["entry_point"]
        if getattr(task, "LANG", "python") == "rv32":
            rv = _load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rv32.py"), "rv32")
            try:
                with open(sol_path, encoding="utf-8") as fh:
                    f = rv.Program(fh.read(), externs=getattr(task, "EXTERNS", ()),
                                   steps=getattr(task, "STEPS", rv.DEFAULT_STEPS))
            except rv.AsmError as e:
                msg = str(e)   # "N errors\nline ...: ..." when there are several
                result["load_error"] = (f"assembler: {msg}" if msg[:1].isdigit() else f"assembler error: {msg}")[:3000]
                return
            except BaseException as e:  # noqa: BLE001
                result["load_error"] = f"assembler crashed: {type(e).__name__}: {e}"[:1500]
                return
            symbols = getattr(task, "SYMBOLS", None) or [entry]
            if callable(symbols):
                symbols = symbols(stage)
            missing = [name for name in symbols if not f.has(name)]
            if missing:
                result["load_error"] = ("missing required function label(s): " + ", ".join(missing)
                                        + " (define each as a label in .text)")
                return
        else:
            try:
                sol = _load(sol_path, "solution")
                f = getattr(sol, entry)
            except BaseException as e:  # noqa: BLE001
                tb = traceback.format_exception_only(type(e), e)
                result["load_error"] = "".join(tb).strip()[-1500:]
                return
        compare = getattr(task, "COMPARE", None) or (lambda a, b: a == b)
        signal.signal(signal.SIGALRM, _alarm)
        case_timeout = getattr(task, "CASE_TIMEOUT", PER_CASE_TIMEOUT)
        cases = task.CASES
        if stage is not None:
            cases = [c for c in cases if int(c[0].split(":", 1)[0][1:]) <= stage]
        for name, call, expected in cases:
            rec = {"name": name, "passed": False, "message": ""}
            want_exc = isinstance(expected, type) and issubclass(expected, BaseException)
            try:
                signal.setitimer(signal.ITIMER_REAL, case_timeout)
                try:
                    actual = call(f)
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                if want_exc:
                    rec["message"] = f"expected {expected.__name__} to be raised, but it returned {_short(actual)}"
                else:
                    ok = False
                    try:
                        ok = bool(compare(actual, expected))
                    except Exception:  # noqa: BLE001
                        ok = False
                    if ok:
                        rec["passed"] = True
                    else:
                        rec["message"] = f"expected {_short(expected)}, got {_short(actual)}"
            except _CaseTimeout:
                rec["message"] = f"timed out after {case_timeout}s"
            except RecursionError:
                rec["message"] = "RecursionError (maximum recursion depth exceeded)"
            except BaseException as e:  # noqa: BLE001
                if want_exc and isinstance(e, expected):
                    rec["passed"] = True
                else:
                    want = f"expected {expected.__name__}; " if want_exc else ""
                    rec["message"] = f"{want}raised {type(e).__name__}: {_short(str(e), 420)}"
            result["cases"].append(rec)
    finally:
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(result, fh)


if __name__ == "__main__":
    main()
