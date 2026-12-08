"""Command-line entry point: run | compare | selftest | list | show-doc | show-case."""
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
from .client import Client, api_key_from_env
from .util import slugify

ALL_SUITES = ["speed", "coding", "medical", "legal"]


@dataclass
class Config:
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str | None = None
    api_key: str | None = None
    api_key_source: str | None = None   # where the key came from (never the key itself)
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
    coding_level: str = "expert"       # expert (mostly RV32 assembly) | standard (Python) | mixed
    fix_attempts: int = 1
    coding_max_tokens: int = 32768     # whole-program asm replies are long; reasoning models need headroom
    # medical
    medical_file: str | None = None
    shuffle_options: bool = True
    medical_max_tokens: int = 16384
    medical_cases: int | None = None   # generated cases (default 10, quick 5)
    medical_seed: int = 1
    medical_level: str = "expert"
    # legal
    legal_level: str = "expert"
    legal_docs: int | None = None
    legal_seed: int = 1
    legal_size: str = "standard"
    legal_max_tokens: int = 16384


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

    client = client or Client(cfg.base_url, model=cfg.model, api_key=cfg.api_key, api_key_source=cfg.api_key_source,
                              timeout=cfg.timeout,
                              temperature=cfg.temperature, seed=cfg.seed, reasoning_effort=cfg.reasoning_effort,
                              extra_body=cfg.extra_body, log=ctx.log)
    info = client.discover()
    server = f"   server: {info['server']}" if info.get("server") else ""
    ctx.log(f"Model: {client.model}   endpoint: {client.base_url}{server}   context: {info.get('context_length') or 'unknown'}")
    if client.api_key:
        ctx.log(f"API key: from {client.api_key_source or 'config'}")
    probe = client.probe()
    if probe.error:
        raise ConnectionError(f"Probe request failed: {probe.error}")
    ctx.log(f"Probe OK ({probe.metrics()['token_source']} token counts"
            f"{', server timings available' if probe.server_timings else ''}).")
    results: dict = {"meta": {
        "bench_version": __version__, "model": client.model, "base_url": client.base_url, "server": info.get("server"),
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
    api_key, api_key_source = api_key_from_env(a.api_key)
    cfg = Config(
        base_url=a.base_url, model=a.model, api_key=api_key, api_key_source=api_key_source,
        timeout=a.timeout, temperature=None if a.temperature == "server" else float(a.temperature), seed=a.seed,
        reasoning_effort=a.reasoning_effort, extra_body=extra,
        suites=[s.strip() for s in a.suites.split(",")] if a.suites != "all" else list(ALL_SUITES),
        quick=a.quick, limit=a.limit, parallel=a.parallel, out=a.out, tag=a.tag,
        fix_attempts=a.fix_attempts, coding_tasks=[t for t in (a.coding_tasks or "").split(",") if t],
        coding_level=a.coding_level,
        medical_file=a.medical_file, shuffle_options=not a.no_shuffle, medical_cases=a.medical_cases,
        medical_seed=a.medical_seed, medical_level=a.medical_level, legal_level=a.legal_level,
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

    probe_client = Client(cfg.base_url, model=cfg.model, api_key=cfg.api_key, api_key_source=cfg.api_key_source,
                          timeout=cfg.timeout)
    try:
        probe_client.discover()
    except ConnectionError as e:
        print(f"ERROR: {e}")
        return 1
    # discover() may have found a key (oMLX settings file) or settled on a model; reuse both.
    cfg.api_key, cfg.api_key_source, cfg.model = probe_client.api_key, probe_client.api_key_source, probe_client.model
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


def cmd_diagnose(a) -> int:
    """Per coding request: where the tokens went (reasoning vs answer), whether a reply ran out of budget,
    whether its reasoning was looping, and whether it held a program draft."""
    from .suites import coding
    from .util import fenced_blocks, repetition_ratio

    path = Path(a.run)
    path = path / "transcripts.jsonl" if path.is_dir() else path
    if not path.exists():
        print(f"no transcripts at {path}")
        return 1
    tasks = {t.TASK["id"]: t for t in coding.load_tasks()}
    print(f"{'request':26s} {'tokens':>7s} finish  {'reasoning':>10s} {'answer':>8s} {'repeat':>7s}  draft in reasoning")
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec.get("suite") != "coding" or (a.task and not rec["id"].startswith(a.task + "#")):
            continue
        tid = rec["id"].split("#")[0]
        stage = int(rec["id"].split("#stage")[1].split(".")[0]) if "#stage" in rec["id"] else None
        reasoning, content, m = rec.get("reasoning") or "", rec.get("content") or "", rec.get("metrics") or {}
        draft = "-"
        if tid in tasks:
            d = coding.reasoning_draft(tasks[tid], reasoning, stage)
            if d:
                draft = f"yes, {len(d[0]):,} chars" + (" (cut off)" if d[1] else "")
            elif fenced_blocks(reasoning):
                draft = f"{len(fenced_blocks(reasoning))} snippet(s)"
        rep = repetition_ratio(reasoning or content)
        print(f"{rec['id']:26s} {m.get('completion_tokens') or 0:>7} {str(m.get('finish_reason')):6s}  "
              f"{len(reasoning):>9,}c {len(content):>7,}c {rep:>6.1f}x{'!' if rep >= coding.LOOP_RATIO else ' '} {draft}")
        if a.tail and (reasoning or content):
            tail = (reasoning or content)[-a.tail:]
            print("      | " + tail.replace("\n", "\n      | ") + "\n")
    print(f"\nrepeat = how compressible the last 16K chars of reasoning are (normal text ~2-5x; "
          f">={coding.LOOP_RATIO:.0f}x, marked !, means it was going round in circles).")
    return 0


def cmd_list(a) -> int:
    from .suites import coding, legal, medical, medical_cases

    print("Coding tasks (levels: expert = default, standard, mixed = all):")
    for t in coding.load_tasks():
        lv = "+".join(coding.level_of(t))
        stages = f" over {len(t.STAGES)} stages" if coding.is_staged(t) else ""
        print(f"  {t.TASK['id']:<16} {coding.lang_of(t):<6} {lv:<16} {len(t.CASES):>3} hidden tests{stages:<15} "
              f"{t.TASK['title']}")
    qs = medical.load_questions()
    cats: dict = {}
    for q in qs:
        cats[q["category"]] = cats.get(q["category"], 0) + 1
    print(f"\nMedical question bank: {len(qs)}  " + ", ".join(f"{k}={v}" for k, v in sorted(cats.items())))
    print(f"Medical generated cases, expert level (default {medical.DEFAULT_CASES}, rotating families): "
          + ", ".join(medical_cases.families("expert")))
    print("  (standard level: " + ", ".join(medical_cases.families("standard")) + ")")
    for i in range(5):
        c = medical_cases.generate(i)
        print(f"  {c['case_id']:<16} {len(c['questions'])} questions")
    print("\nLegal documents, expert level (default seeds 1-6):")
    for sd in range(1, 7):
        d = legal.generate("expert", sd)
        m = d["meta"]
        print(f"  {d['doc_id']:<13} {len(d['text'].split()):>5} words, {len(d['questions'])} questions, "
              f"breach notice by {m['breach_method']}, amendment 4 {'paid' if m['a4_paid'] else 'unpaid'}, "
              f"acquirer {m['acquirer']}")
    return 0


def cmd_show_doc(a) -> int:
    from .suites import legal

    d = legal.generate(a.level, a.seed, a.size)
    print(legal.build_prompt(d) if a.prompt else d["text"])
    print("\n" + "=" * 30 + " ANSWER KEY " + "=" * 30)
    for k, v in d["answers"].items():
        print(f"{k:<42} {json.dumps(v):<40} [{d['categories'].get(k)}]")
    return 0


def cmd_show_case(a) -> int:
    from .suites import medical_cases

    c = medical_cases.generate(a.index, a.seed, a.level)
    print(medical_cases.build_prompt(c) if a.prompt else c["text"])
    print("\n" + "=" * 30 + " ANSWER KEY " + "=" * 30)
    for k, v in c["answers"].items():
        tol = c["tolerance"].get(k)
        print(f"{k:<36} {json.dumps(v):<24}" + (f" tol abs {tol[0]} / rel {tol[1]}" if tol else ""))
    return 0


def cmd_selftest(a) -> int:
    from . import mock_server
    from .suites import coding, legal, legal_bundle, legal_docs, legal_expert, medical, medical_cases, medical_expert

    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  PASS  " if cond else "  FAIL  ") + msg)
        ok = ok and bool(cond)

    print("1. Coding reference solutions vs hidden tests (and stub programs must fail)")
    for t in coding.load_tasks():
        r = coding.run_tests(t, t.REFERENCE)
        check(r["passed"] == r["total"], f"{t.TASK['id']} [{coding.lang_of(t)}]: {r['passed']}/{r['total']}")
    for t in [t for t in coding.load_tasks() if coding.is_asm(t)]:
        n = len(t.STAGES) if coding.is_staged(t) else None
        stub = "    .text\n" + "".join(f"    .globl {s}\n{s}:\n    li a0, 0\n    ret\n" for s in coding.symbols_of(t, n))
        r = coding.run_tests(t, stub, stage=n)
        # a few identity cases (empty / already sorted input) are legitimately passed by a no-op
        check(r["passed"] <= 0.25 * r["total"], f"{t.TASK['id']}: return-0 stub passes {r['passed']}/{r['total']}")

    from . import rv32
    try:
        rv32.Program("    .text\nf:\n    andi a0, a0, a1\n    addi a0, a0, 5000\n    ret\n")
        err = ""
    except rv32.AsmError as e:
        err = str(e)
    check(err.startswith("2 errors") and "use 'and' for a register" in err and "line 4:" in err,
          "assembler reports every error at once, with hints")

    print("2. Medical question bank and generated cases")
    qs = medical.load_questions()
    ids = [q["id"] for q in qs]
    check(len(ids) == len(set(ids)), f"{len(qs)} bank questions, unique ids")

    def bad_key(q):
        n = len(q.get("options") or [])
        if q["type"] == "mcq":
            return q["answer"] not in medical.LETTERS[:n] or len(set(q["options"])) != n
        if q["type"] == "sata":
            return not q["answer"] or any(x not in medical.LETTERS[:n] for x in q["answer"]) or len(set(q["options"])) != n
        return not isinstance(q.get("answer"), (int, float))
    invalid = [q["id"] for q in qs if bad_key(q)]
    check(not invalid, f"bank answer keys valid {invalid or ''}")
    for path in (medical.DATA.parent / "questions_v1.json",):
        check(len(medical.load_questions(str(path))) > 0, f"{path.name} loads")
    bad = []
    for fam, gen in {**medical_cases.GENERATORS, **medical_expert.EXPERT_GENERATORS}.items():
        for sd in range(1, 151):
            c = gen(sd)
            if set(k for k, _, _ in c["questions"]) != set(c["answers"]) or any(v is None for v in c["answers"].values()):
                bad.append(c["case_id"])
            if medical_cases.score_case(c, c["answers"]) and mean_score(medical_cases.score_case(c, c["answers"])) != 1.0:
                bad.append(c["case_id"] + " (key does not score itself)")
    check(not bad, f"generated cases: 10 families x 150 seeds consistent {bad[:5] or ''}")

    print("3. Legal generators (standard docs, hard bundles, expert deal rooms; seeds 1-40)")
    bad = 0
    for sd in range(1, 41):
        for size in ("standard", "long"):
            d = legal_docs.generate(sd, size)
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
            for b in (legal_bundle.generate_bundle(sd, size), legal_expert.generate_dealroom(sd, size)):
                if set(k for k, _, _ in b["questions"]) != set(b["answers"]):
                    bad += 1
                    print(f"     key mismatch in {b['doc_id']}")
                if mean_score([{"score": legal.score_field(k, t, b["answers"][k], b["answers"][k])} for k, t, _ in b["questions"]]) != 1.0:
                    bad += 1
                    print(f"     key does not score itself in {b['doc_id']}")
    check(bad == 0, "answer keys match questions; planted error sections exist; keys score themselves")

    print("4. End-to-end against mock server (oracle mode: must score 100%)")
    srv, url = mock_server.start("oracle")
    cfg = Config(base_url=url, contexts=[512, 2048], decode_tokens=128, decode_repeats=1, prefill_repeats=1,
                 concurrency=[1, 2], concurrency_tokens=64, legal_docs=6, legal_level="mixed", medical_cases=10,
                 medical_level="mixed", out="")
    cfg.coding_level = "mixed"
    res = run_bench(cfg, RunCtx(None, verbose=a.verbose))
    srv.shutdown()
    co, me, le = res["coding"]["summary"], res["medical"]["summary"], res["legal"]["summary"]
    check(res["speed"]["summary"]["decode_tps"] is not None, f"speed: decode {res['speed']['summary']['decode_tps']} tok/s measured")
    check(res["speed"]["cached"]["cached_tokens"], "speed: cached-prefix replay detected")
    langs = ", ".join(f"{k}: {v['tasks']}" for k, v in co["by_lang"].items())
    check(co["pass_at_1_pct"] == 100.0, f"coding pass@1 = {co['pass_at_1_pct']}% over {co['tasks']} single-shot tasks ({langs})")
    check(set(co["by_lang"]) == {"python", "asm"}, "coding covers python and RV32 assembly tasks")
    lhs = co.get("long_horizon") or []
    check(len(lhs) >= 2, f"{len(lhs)} long-horizon tasks ran ({', '.join(lh['id'] for lh in lhs)})")
    for lh in lhs:
        check(lh.get("stages_solved") == lh.get("stages_total") and lh.get("regression_events") == 0,
              f"long-horizon {lh['id']}: {lh.get('stages_solved')}/{lh.get('stages_total')} stages, "
              f"{lh.get('regression_events')} regressions")
    check(me["accuracy_pct"] == 100.0, f"medical bank accuracy = {me['accuracy_pct']}%")
    check((me.get("cases") or {}).get("accuracy_pct") == 100.0, f"medical cases accuracy = {(me.get('cases') or {}).get('accuracy_pct')}%")
    check(le["accuracy_pct"] == 100.0 and set(le["by_family"]) == {"dealroom", "bundle", "msa", "employment"},
          f"legal accuracy = {le['accuracy_pct']}% over {sorted(le['by_family'])}")

    print("5. End-to-end against mock server (garbage mode: must score ~0, no crash)")
    srv, url = mock_server.start("garbage")
    cfg = Config(base_url=url, suites=["coding", "medical", "legal"], quick=True, fix_attempts=1, out="",
                 coding_tasks=["parse_duration", "order_book", "bignum", "asm_vm", "linker"])
    res = run_bench(cfg, RunCtx(None, verbose=a.verbose))
    srv.shutdown()
    co = res["coding"]["summary"]
    check(co["solved_with_fixes"] == 0 and all(lh["stages_solved"] == 0 for lh in co["long_horizon"]),
          "coding solves nothing (python, asm, staged python, staged asm)")
    bn = next(it for it in res["coding"]["items"] if it["id"] == "bignum")
    check([x["retry"] for x in bn["attempts"]] == ["build", "fix", None],
          "code that does not assemble gets one free retry before the fix attempt")
    check(res["medical"]["summary"]["correct"] == 0 and res["medical"]["summary"]["cases"]["fields_correct"] == 0,
          "medical scores 0")
    check((res["legal"]["summary"]["accuracy_pct"] or 0) == 0, "legal scores 0")
    md = report.summary_markdown(res)
    check("## Headline" in md and "Long-horizon" in md, "markdown report renders")

    print("6. Near-miss answers (well-formatted, plausible, wrong): scoring must give 0")
    srv, url = mock_server.start("near_miss")
    for med_level, legal_level in (("expert", "expert"), ("standard", "mixed")):
        cfg = Config(base_url=url, suites=["medical", "legal"], out="", medical_cases=5, medical_level=med_level,
                     legal_docs=3, legal_level=legal_level)
        res = run_bench(cfg, RunCtx(None, verbose=a.verbose))
        me, le = res["medical"]["summary"], res["legal"]["summary"]
        check(me["correct"] == 0 and me["cases"]["fields_correct"] == 0 and le["accuracy_pct"] == 0,
              f"{med_level} medical / {legal_level} legal: bank {me['correct']}, case fields {me['cases']['fields_correct']}, "
              f"legal {le['accuracy_pct']}%")
    srv.shutdown()

    print("7. API keys and model discovery (oMLX-style mock server)")
    _selftest_auth(check, mock_server)

    print("8. Replies that spend the whole token budget reasoning (overthink mock)")
    srv, url = mock_server.start("overthink")
    cfg = Config(base_url=url, suites=["coding"], fix_attempts=1, out="", coding_max_tokens=4096,
                 coding_tasks=["parse_duration", "bignum", "asm_vm"])
    res = run_bench(cfg, RunCtx(None, verbose=a.verbose))
    srv.shutdown()
    co = res["coding"]["summary"]
    items = {it["id"]: it for it in res["coding"]["items"]}
    first = {k: it["attempts"][0] for k, it in items.items() if it.get("kind") != "staged"}
    check(all(f["no_answer"] and f["load_error"].startswith("no ") for f in first.values())
          and co["no_answer_responses"] == 2,
          "a reply cut off mid-reasoning is reported as 'no answer', not tested as an empty program")
    check(first["parse_duration"]["reasoning_loop"] and not first["bignum"]["reasoning_loop"],
          f"repetitive reasoning flagged (x{first['parse_duration']['repetition']}), a normal draft is not "
          f"(x{first['bignum']['repetition']})")
    msgs = mock_server._State.budget_msgs
    check(any("latest draft in your reasoning (cut off)" in m and "bn_mul:" in m for m in msgs)
          and any("going round in circles" in m and "draft" not in m for m in msgs),
          f"follow-up hands back the cut-off asm draft, or flags the loop ({len(msgs)} follow-ups)")
    check(all(it["solved_at_attempt"] == 2 for it in items.values() if it.get("kind") != "staged"),
          "single-shot tasks recovered on the follow-up")
    lh = items["asm_vm"]
    check(lh["stages_solved"] == lh["stages_total"] and lh["no_answer_responses"] == lh["stages_total"]
          and mock_server._State.max_full_budget_msgs == 1,
          f"staged asm_vm: {lh['stages_solved']}/{lh['stages_total']} stages recovered; old follow-ups collapsed "
          f"(max {mock_server._State.max_full_budget_msgs} in context)")
    t = next(t for t in coding.load_tasks() if t.TASK["id"] == "bignum")
    check("Output budget: 4,096 tokens" in coding.build_prompt(t, cfg) and "1 more try" in coding.build_prompt(t, cfg),
          "prompt states the token budget and the fix attempts")
    check("no answer (token budget spent reasoning)" in report.summary_markdown(res),
          "report shows replies with no answer")
    print("\nSELFTEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def _selftest_auth(check, mock_server) -> None:
    import tempfile

    from .client import ChatResult

    def discover(url, **kw):
        c = Client(url, log=lambda *_: None, **kw)
        try:
            return c, c.discover(), None
        except ConnectionError as e:
            return c, None, str(e)

    saved = {k: os.environ.get(k) for k in ("OMLX_BASE_PATH", "LLMBENCH_API_KEY", "OMLX_API_KEY", "OPENAI_API_KEY")}
    tmp = tempfile.TemporaryDirectory()
    one = [{"id": "qwen-chat", "object": "model", "owned_by": "omlx", "model_type": "llm", "max_model_len": 40960},
           {"id": "bge-embed", "object": "model", "owned_by": "omlx", "model_type": "embedding"}]
    srv, url = mock_server.start("oracle", api_key="sk-test-omlx", models=one)
    try:
        for k in saved:
            os.environ.pop(k, None)
        os.environ["OMLX_BASE_PATH"] = tmp.name          # never read the real ~/.omlx
        _, _, err = discover(url)
        check(err and "needs an API key" in err and "OMLX_API_KEY" in err, "missing key: clear error naming OMLX_API_KEY")
        _, _, err = discover(url, api_key="wrong", api_key_source="$OMLX_API_KEY")
        check(err and "rejected the API key from $OMLX_API_KEY" in err, "wrong key: says which key was rejected")
        os.environ["OMLX_API_KEY"] = "sk-test-omlx"
        key, src = api_key_from_env(None)
        check(key == "sk-test-omlx" and src == "$OMLX_API_KEY", "OMLX_API_KEY is picked up from the environment")
        c, info, err = discover(url, api_key=key, api_key_source=src)
        check(not err and c.model == "qwen-chat" and info["server"] == "oMLX" and info["context_length"] == 40960,
              f"with key: oMLX detected, embedding model skipped, context from max_model_len ({err or c.model})")
        check(not c.probe().error, "with key: chat request authorized")
        os.environ.pop("OMLX_API_KEY")
        with open(os.path.join(tmp.name, "settings.json"), "w") as f:
            json.dump({"server": {"port": 8000}, "auth": {"api_key": "sk-test-omlx"}}, f)
        c, info, err = discover(url)
        check(not err and (c.api_key_source or "").endswith("settings.json"), "no key given: falls back to oMLX settings.json")
        mock_server._State.models = one + [{"id": "llama-chat", "object": "model", "owned_by": "omlx", "model_type": "llm"}]
        _, _, err = discover(url, api_key="sk-test-omlx")
        check(err and "--model" in err and "llama-chat" in err and "bge-embed" not in err,
              "several oMLX chat models: asks for --model and lists them")
        c, _, err = discover(url, api_key="sk-test-omlx", model="llama-chat")
        check(not err and c.model == "llama-chat", "--model picks among them")
    finally:
        srv.shutdown()
        tmp.cleanup()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    _, _, err = discover("http://127.0.0.1:9/v1")
    check(err and "Could not reach" in err and "--base-url" in err, "nothing listening: clear error")
    r = ChatResult()
    Client._absorb_usage(r, {"usage": {"prompt_tokens": 10, "completion_tokens": 5,
                                       "prompt_tokens_per_second": 900.0, "generation_tokens_per_second": 42.5}})
    check(r.server_timings == {"prompt_per_second": 900.0, "predicted_per_second": 42.5},
          "oMLX usage rates recorded as server timings")


def mean_score(rows) -> float:
    return sum(r["score"] for r in rows) / len(rows) if rows else 0.0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bench.py", description="Local LLM benchmark: speed, coding, medical, legal review.")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the benchmark against an OpenAI-compatible endpoint")
    r.add_argument("--base-url", default=os.environ.get("LLMBENCH_BASE_URL", "http://127.0.0.1:8000/v1"),
                   help="OpenAI-compatible endpoint (default http://127.0.0.1:8000/v1, where Splash and oMLX listen)")
    r.add_argument("--model", help="model id (default: first model from /v1/models)")
    r.add_argument("--api-key", help="bearer token; default $LLMBENCH_API_KEY, $OMLX_API_KEY, $OPENAI_API_KEY, "
                                     "then (local servers that answer 401) oMLX's ~/.omlx/settings.json")
    r.add_argument("--suites", default="all", help="comma list of speed,coding,medical,legal (default all)")
    r.add_argument("--quick", action="store_true", help="smaller subset of every suite (~10-20 min)")
    r.add_argument("--limit", type=int, help="max items per accuracy suite")
    r.add_argument("--parallel", type=int, default=1, help="concurrent requests in accuracy suites (default 1 = clean per-request speed)")
    r.add_argument("--temperature", default="0", help='sampling temperature, or "server" to use the server/model default')
    r.add_argument("--seed", type=int, default=1234)
    r.add_argument("--reasoning-effort", choices=["none", "off", "minimal", "low", "medium", "high"],
                   help="sent as reasoning_effort (Splash: none disables thinking for Qwen, Inkling still reasons "
                        "briefly; oMLX: off)")
    r.add_argument("--no-think", action="store_true", help="also send chat_template_kwargs.enable_thinking=false")
    r.add_argument("--extra-body", help="JSON merged into every request body, e.g. '{\"top_p\":0.95}'")
    r.add_argument("--max-tokens", type=int, help="max output tokens for accuracy suites (default 32768 coding / 16384 others)")
    r.add_argument("--timeout", type=float, default=1800.0)
    r.add_argument("--contexts", help="speed: prompt sizes, e.g. 1k,4k,16k,32k (default 1k,4k,16k)")
    r.add_argument("--concurrency", help="speed: parallel stream counts, e.g. 1,2,4,8 (default 1,2,4)")
    r.add_argument("--decode-tokens", type=int, help="speed: tokens generated per decode run (default 512)")
    r.add_argument("--fix-attempts", type=int, default=1, help="coding: retries with test feedback (default 1, 0 = pass@1 only)")
    r.add_argument("--coding-tasks", help="coding: comma list of task ids (overrides --coding-level)")
    r.add_argument("--coding-level", choices=["expert", "standard", "mixed"], default="expert",
                   help="coding: expert = mostly RV32 assembly + hard Python (default); standard = the original "
                        "Python tasks; mixed = all")
    r.add_argument("--medical-file", help="medical: your own .json/.jsonl question file")
    r.add_argument("--no-shuffle", action="store_true", help="medical: keep original option order")
    r.add_argument("--medical-cases", type=int, help="medical: number of generated multi-step cases (default 10, quick 5, 0 = none)")
    r.add_argument("--medical-seed", type=int, default=1, help="medical: first case seed; change it for fresh, never-seen cases")
    r.add_argument("--medical-level", choices=["expert", "standard", "mixed"], default="expert",
                   help="medical: expert = multi-rule protocol simulations (default); standard = the earlier case "
                        "families; mixed = alternate")
    r.add_argument("--legal-level", choices=["expert", "hard", "standard", "mixed"], default="expert",
                   help="legal: expert = deal rooms with records and 21 questions (default); hard = deal bundles; "
                        "standard = single contracts (v1); mixed = rotate all three")
    r.add_argument("--legal-docs", type=int, help="legal: number of generated documents (default 6)")
    r.add_argument("--legal-seed", type=int, default=1, help="legal: first seed; change it for fresh, never-seen documents")
    r.add_argument("--legal-size", choices=["standard", "long"], default="standard", help="legal: long adds exhibits (~+2.5K tokens)")
    r.add_argument("--out", default="results")
    r.add_argument("--tag", help="label for this run (e.g. q4-vs-q8)")
    r.set_defaults(fn=cmd_run)

    c = sub.add_parser("compare", help="side-by-side table of several runs")
    c.add_argument("runs", nargs="+", help="result directories or results.json files")
    c.set_defaults(fn=cmd_compare)

    dg = sub.add_parser("diagnose", help="where a run's coding tokens went: reasoning vs answer, loops, drafts")
    dg.add_argument("run", help="result directory or transcripts.jsonl")
    dg.add_argument("--task", help="only this coding task id")
    dg.add_argument("--tail", type=int, default=0, metavar="N", help="also print the last N chars of each reasoning")
    dg.set_defaults(fn=cmd_diagnose)

    s = sub.add_parser("selftest", help="validate the benchmark itself against a mock server")
    s.add_argument("-v", "--verbose", action="store_true")
    s.set_defaults(fn=cmd_selftest)

    l = sub.add_parser("list", help="list tasks, questions and documents")
    l.set_defaults(fn=cmd_list)

    d = sub.add_parser("show-doc", help="print a generated legal document and its answer key")
    d.add_argument("seed", type=int)
    d.add_argument("--level", choices=["expert", "hard", "standard"], default="expert")
    d.add_argument("--size", choices=["standard", "long"], default="standard")
    d.add_argument("--prompt", action="store_true", help="print the full prompt sent to the model")
    d.set_defaults(fn=cmd_show_doc)

    sc = sub.add_parser("show-case", help="print a generated medical case and its answer key")
    sc.add_argument("index", type=int, help="case number in a run (0-based; families rotate)")
    sc.add_argument("--seed", type=int, default=1, help="the run's --medical-seed")
    sc.add_argument("--level", choices=["expert", "standard", "mixed"], default="expert", help="the run's --medical-level")
    sc.add_argument("--prompt", action="store_true", help="print the full prompt sent to the model")
    sc.set_defaults(fn=cmd_show_case)

    a = p.parse_args(argv)
    return a.fn(a)
