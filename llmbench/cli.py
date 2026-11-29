"""Command-line entry point: run | compare | selftest | list | show-doc."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import __version__, report
from .client import Client
from .util import slugify

ALL_SUITES = ["speed", "coding", "medical", "legal"]


@dataclass
class Config:
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str | None = None
    api_key: str | None = None
    timeout: float = 1800.0
    temperature: float | None = 0.0
    seed: int | None = 1234
    reasoning_effort: str | None = None
    extra_body: dict = field(default_factory=dict)
    suites: list = field(default_factory=lambda: list(ALL_SUITES))
    quick: bool = False
    limit: int | None = None
    parallel: int = 1
    out: str = "results"
    tag: str | None = None
    # speed
    decode_tokens: int = 512
    decode_repeats: int = 3
    contexts: list = field(default_factory=lambda: [1024, 4096, 16384])
    prefill_repeats: int = 2
    prefill_gen_tokens: int = 16
    concurrency: list = field(default_factory=lambda: [1, 2, 4])
    concurrency_tokens: int = 256
    # coding
    coding_tasks: list = field(default_factory=list)
    fix_attempts: int = 1
    coding_max_tokens: int = 16384
    # medical
    medical_file: str | None = None
    shuffle_options: bool = True
    medical_max_tokens: int = 8192
    # legal
    legal_docs: int | None = None
    legal_seed: int = 1
    legal_size: str = "standard"
    legal_max_tokens: int = 8192


class RunCtx:
    def __init__(self, run_dir: Path | None, verbose: bool = True):
        self.run_dir = run_dir
        self.verbose = verbose
        self._lock = threading.Lock()
        self._tf = open(run_dir / "transcripts.jsonl", "a", encoding="utf-8") if run_dir else None

    def log(self, msg: str):
        if self.verbose:
            with self._lock:
                print(msg, flush=True)

    def transcript(self, suite, item_id, messages, result):
        if not self._tf:
            return
        rec = {"suite": suite, "id": item_id, "messages": messages, "reasoning": result.reasoning,
               "content": result.content, "metrics": result.metrics()}
        with self._lock:
            self._tf.write(json.dumps(rec) + "\n")
            self._tf.flush()

    def close(self):
        if self._tf:
            self._tf.close()


def _csv_ints(s: str) -> list[int]:
    out = []
    for x in s.split(","):
        x = x.strip().lower()
        if not x:
            continue
        mult = 1024 if x.endswith("k") else 1
        out.append(int(float(x.rstrip("k")) * mult))
    return out


def run_bench(cfg: Config, ctx: RunCtx, client: Client | None = None) -> dict:
    from .suites import coding, legal, medical, speed

    client = client or Client(cfg.base_url, model=cfg.model, api_key=cfg.api_key, timeout=cfg.timeout,
                              temperature=cfg.temperature, seed=cfg.seed, reasoning_effort=cfg.reasoning_effort,
                              extra_body=cfg.extra_body, log=ctx.log)
    info = client.discover()
    ctx.log(f"Model: {client.model}   endpoint: {client.base_url}   context: {info.get('context_length') or 'unknown'}")
    probe = client.probe()
    if probe.error:
        raise ConnectionError(f"Probe request failed: {probe.error}")
    ctx.log(f"Probe OK ({probe.metrics()['token_source']} token counts"
            f"{', server timings available' if probe.server_timings else ''}).")
    results: dict = {"meta": {
        "bench_version": __version__, "model": client.model, "base_url": client.base_url,
        "started": dt.datetime.now().isoformat(timespec="seconds"), "server_models": info.get("models"),
        "context_length": info.get("context_length"), "temperature": cfg.temperature, "seed": cfg.seed,
        "reasoning_effort": cfg.reasoning_effort, "tag": cfg.tag, "config": {k: v for k, v in asdict(cfg).items() if k != "api_key"},
        "python": sys.version.split()[0],
    }}
    t0 = time.perf_counter()
    mods = {"speed": speed, "coding": coding, "medical": medical, "legal": legal}
    try:
        for name in cfg.suites:
            ctx.log(f"\n=== {name.upper()} ===")
            ts = time.perf_counter()
            results[name] = mods[name].run(client, cfg, ctx)
            results[name]["suite_wall_s"] = round(time.perf_counter() - ts, 1)
            _save(results, ctx)
    except KeyboardInterrupt:
        ctx.log("\nInterrupted - saving partial results.")
        results["meta"]["interrupted"] = True
    results["meta"]["duration_s"] = round(time.perf_counter() - t0, 1)
    _save(results, ctx)
    return results


def _save(results: dict, ctx: RunCtx):
    if not ctx.run_dir:
        return
    (ctx.run_dir / "results.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    (ctx.run_dir / "summary.md").write_text(report.summary_markdown(results), encoding="utf-8")


# ---------------------------------------------------------------- commands
def cmd_run(a) -> int:
    extra = json.loads(a.extra_body) if a.extra_body else {}
    if a.no_think:
        extra.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
    cfg = Config(
        base_url=a.base_url, model=a.model, api_key=a.api_key or os.environ.get("LLMBENCH_API_KEY") or os.environ.get("OPENAI_API_KEY"),
        timeout=a.timeout, temperature=None if a.temperature == "server" else float(a.temperature), seed=a.seed,
        reasoning_effort=a.reasoning_effort, extra_body=extra,
        suites=[s.strip() for s in a.suites.split(",")] if a.suites != "all" else list(ALL_SUITES),
        quick=a.quick, limit=a.limit, parallel=a.parallel, out=a.out, tag=a.tag,
        fix_attempts=a.fix_attempts, coding_tasks=[t for t in (a.coding_tasks or "").split(",") if t],
        medical_file=a.medical_file, shuffle_options=not a.no_shuffle,
        legal_docs=a.legal_docs, legal_seed=a.legal_seed, legal_size=a.legal_size,
    )
    for s in cfg.suites:
        if s not in ALL_SUITES:
            print(f"unknown suite {s!r}; choose from {ALL_SUITES}")
            return 2
    if a.quick:
        cfg.decode_repeats, cfg.prefill_repeats, cfg.contexts, cfg.concurrency = 1, 1, [1024, 4096], [1, 2]
    if a.contexts:
        cfg.contexts = _csv_ints(a.contexts)
    if a.concurrency:
        cfg.concurrency = _csv_ints(a.concurrency)
    if a.decode_tokens:
        cfg.decode_tokens = a.decode_tokens
    if a.max_tokens:
        cfg.coding_max_tokens = cfg.medical_max_tokens = cfg.legal_max_tokens = a.max_tokens

    probe_client = Client(cfg.base_url, model=cfg.model, api_key=cfg.api_key, timeout=cfg.timeout)
    try:
        probe_client.discover()
    except ConnectionError as e:
        print(f"ERROR: {e}")
        return 1
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(cfg.out) / f"{stamp}_{slugify(probe_client.model or 'model')}{'_' + slugify(cfg.tag) if cfg.tag else ''}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = RunCtx(run_dir)
    try:
        res = run_bench(cfg, ctx)
    except ConnectionError as e:
        print(f"ERROR: {e}")
        return 1
    finally:
        ctx.close()
    print("\n" + "\n".join(f"{k:<46} {v}" for k, v in report.headline(res)))
    print(f"\nSaved: {run_dir}/summary.md, results.json, transcripts.jsonl")
    return 0


def cmd_compare(a) -> int:
    print(report.compare(a.runs))
    return 0


def cmd_list(a) -> int:
    from .suites import coding, legal_docs, medical

    print("Coding tasks:")
    for t in coding.load_tasks():
        print(f"  {t.TASK['id']:<18} {t.TASK['difficulty']:<7} {len(t.CASES):>3} hidden tests  {t.TASK['title']}")
    qs = medical.load_questions()
    cats: dict = {}
    for q in qs:
        cats[q["category"]] = cats.get(q["category"], 0) + 1
    print(f"\nMedical questions: {len(qs)}  " + ", ".join(f"{k}={v}" for k, v in sorted(cats.items())))
    print("\nLegal documents (default seeds 1-6, odd=MSA, even=employment):")
    for s in range(1, 7):
        d = legal_docs.generate(s)
        print(f"  {d['doc_id']:<8} {len(d['text'].split()):>5} words, {len(d['questions'])} questions, "
              f"amendment={d['meta']['amendment']}, planted errors={d['meta']['errors']}")
    return 0


def cmd_show_doc(a) -> int:
    from .suites import legal, legal_docs

    d = legal_docs.generate(a.seed, a.size)
    if a.prompt:
        print(legal.build_prompt(d))
    else:
        print(d["text"])
    print("\n" + "=" * 30 + " ANSWER KEY " + "=" * 30)
    for k, v in d["answers"].items():
        print(f"{k:<42} {json.dumps(v):<40} [{d['categories'].get(k)}]")
    return 0


def cmd_selftest(a) -> int:
    from . import mock_server
    from .suites import coding, legal, legal_docs, medical

    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  PASS  " if cond else "  FAIL  ") + msg)
        ok = ok and bool(cond)

    print("1. Coding reference solutions vs hidden tests")
    for t in coding.load_tasks():
        r = coding.run_tests(t, t.REFERENCE)
        check(r["passed"] == r["total"], f"{t.TASK['id']}: {r['passed']}/{r['total']}")

    print("2. Medical question file")
    qs = medical.load_questions()
    ids = [q["id"] for q in qs]
    check(len(ids) == len(set(ids)), f"{len(qs)} questions, unique ids")
    invalid = [q["id"] for q in qs if (q["type"] == "mcq" and (q["answer"] not in medical.LETTERS[: len(q["options"])]
               or len(set(q["options"])) != len(q["options"])))
               or (q["type"] == "numeric" and not isinstance(q.get("answer"), (int, float)))]
    check(not invalid, f"answer keys valid {invalid or ''}")

    print("3. Legal generator consistency (seeds 1-40, both sizes)")
    bad = 0
    for s in range(1, 41):
        for size in ("standard", "long"):
            d = legal_docs.generate(s, size)
            keys = [k for k, _, _ in d["questions"]]
            if set(keys) != set(d["answers"]):
                bad += 1
                print(f"     key mismatch in {d['doc_id']}")
            for sec in d["answers"]["drafting_error_sections"]:
                if f"\n\n{sec} " not in d["text"]:
                    bad += 1
                    print(f"     error section {sec} not found in {d['doc_id']}")
            if len(d["meta"]["errors"]) and not d["answers"]["drafting_error_sections"]:
                bad += 1
    check(bad == 0, "answer keys match questions; planted error sections exist")

    print("4. End-to-end against mock server (oracle mode: must score 100%)")
    srv, url = mock_server.start("oracle")
    cfg = Config(base_url=url, contexts=[512, 2048], decode_tokens=128, decode_repeats=1, prefill_repeats=1,
                 concurrency=[1, 2], concurrency_tokens=64, legal_docs=6, out="")
    res = run_bench(cfg, RunCtx(None, verbose=a.verbose))
    srv.shutdown()
    check(res["speed"]["summary"]["decode_tps"] is not None, f"speed: decode {res['speed']['summary']['decode_tps']} tok/s measured")
    check(res["speed"]["cached"]["cached_tokens"], "speed: cached-prefix replay detected")
    check(res["coding"]["summary"]["pass_at_1_pct"] == 100.0, f"coding pass@1 = {res['coding']['summary']['pass_at_1_pct']}%")
    check(res["medical"]["summary"]["accuracy_pct"] == 100.0, f"medical accuracy = {res['medical']['summary']['accuracy_pct']}%")
    check(res["legal"]["summary"]["accuracy_pct"] == 100.0, f"legal accuracy = {res['legal']['summary']['accuracy_pct']}%")

    print("5. End-to-end against mock server (garbage mode: must score ~0, no crash)")
    srv, url = mock_server.start("garbage")
    cfg = Config(base_url=url, suites=["coding", "medical", "legal"], quick=True, fix_attempts=1, out="")
    res = run_bench(cfg, RunCtx(None, verbose=a.verbose))
    srv.shutdown()
    check(res["coding"]["summary"]["solved_with_fixes"] == 0, "coding solves nothing")
    check(res["medical"]["summary"]["correct"] == 0, "medical scores 0")
    check((res["legal"]["summary"]["accuracy_pct"] or 0) == 0, "legal scores 0")
    md = report.summary_markdown(res)
    check("## Headline" in md, "markdown report renders")
    print("\nSELFTEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bench.py", description="Local LLM benchmark: speed, coding, medical, legal review.")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the benchmark against an OpenAI-compatible endpoint")
    r.add_argument("--base-url", default=os.environ.get("LLMBENCH_BASE_URL", "http://127.0.0.1:8000/v1"),
                   help="OpenAI-compatible endpoint (default: Splash at http://127.0.0.1:8000/v1)")
    r.add_argument("--model", help="model id (default: first model from /v1/models)")
    r.add_argument("--api-key")
    r.add_argument("--suites", default="all", help="comma list of speed,coding,medical,legal (default all)")
    r.add_argument("--quick", action="store_true", help="smaller subset of every suite (~10-20 min)")
    r.add_argument("--limit", type=int, help="max items per accuracy suite")
    r.add_argument("--parallel", type=int, default=1, help="concurrent requests in accuracy suites (default 1 = clean per-request speed)")
    r.add_argument("--temperature", default="0", help='sampling temperature, or "server" to use the server/model default')
    r.add_argument("--seed", type=int, default=1234)
    r.add_argument("--reasoning-effort", choices=["none", "minimal", "low", "medium", "high"],
                   help="sent as reasoning_effort (Splash: none disables thinking for Qwen; Inkling still reasons briefly)")
    r.add_argument("--no-think", action="store_true", help="also send chat_template_kwargs.enable_thinking=false")
    r.add_argument("--extra-body", help="JSON merged into every request body, e.g. '{\"top_p\":0.95}'")
    r.add_argument("--max-tokens", type=int, help="max output tokens for accuracy suites (default 16384 coding / 8192 others)")
    r.add_argument("--timeout", type=float, default=1800.0)
    r.add_argument("--contexts", help="speed: prompt sizes, e.g. 1k,4k,16k,32k (default 1k,4k,16k)")
    r.add_argument("--concurrency", help="speed: parallel stream counts, e.g. 1,2,4,8 (default 1,2,4)")
    r.add_argument("--decode-tokens", type=int, help="speed: tokens generated per decode run (default 512)")
    r.add_argument("--fix-attempts", type=int, default=1, help="coding: retries with test feedback (default 1, 0 = pass@1 only)")
    r.add_argument("--coding-tasks", help="coding: comma list of task ids")
    r.add_argument("--medical-file", help="medical: your own .json/.jsonl question file")
    r.add_argument("--no-shuffle", action="store_true", help="medical: keep original option order")
    r.add_argument("--legal-docs", type=int, help="legal: number of generated documents (default 6)")
    r.add_argument("--legal-seed", type=int, default=1, help="legal: first seed; change it for fresh, never-seen documents")
    r.add_argument("--legal-size", choices=["standard", "long"], default="standard", help="legal: long adds exhibits (~+2.5K tokens)")
    r.add_argument("--out", default="results")
    r.add_argument("--tag", help="label for this run (e.g. q4-vs-q8)")
    r.set_defaults(fn=cmd_run)

    c = sub.add_parser("compare", help="side-by-side table of several runs")
    c.add_argument("runs", nargs="+", help="result directories or results.json files")
    c.set_defaults(fn=cmd_compare)

    s = sub.add_parser("selftest", help="validate the benchmark itself against a mock server")
    s.add_argument("-v", "--verbose", action="store_true")
    s.set_defaults(fn=cmd_selftest)

    l = sub.add_parser("list", help="list tasks, questions and documents")
    l.set_defaults(fn=cmd_list)

    d = sub.add_parser("show-doc", help="print a generated legal document and its answer key")
    d.add_argument("seed", type=int)
    d.add_argument("--size", choices=["standard", "long"], default="standard")
    d.add_argument("--prompt", action="store_true", help="print the full prompt sent to the model")
    d.set_defaults(fn=cmd_show_doc)

    a = p.parse_args(argv)
    return a.fn(a)
