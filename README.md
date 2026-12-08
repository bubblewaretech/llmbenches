# llmbench

A benchmark for local LLMs that measures **inference speed** together with **accuracy** on three workloads:

| Suite | What it measures | How it's scored |
|---|---|---|
| `speed` | Decode tok/s, cold prefill tok/s and TTFT at 1K/4K/16K prompts, cached-prefix TTFT, aggregate throughput with 1/2/4 parallel streams | Client-side timing of the token stream, plus server-reported `timings` when available (Splash, llama-server) |
| `coding` | **Expert level (default): mostly assembly.** Seven RISC-V (RV32IM) assembly tasks: big-integer arithmetic, a UTF-8/UTF-16 transcoder, an snprintf-style formatter, an LZ decompressor, a stable sort with comparator callbacks, a hash map on malloc/free, and a maintenance task that changes an existing asm module. Plus a 5-stage **long-horizon** asm task (a bytecode VM), a Python static linker, and the 5-stage Python order-matching engine. `--coding-level standard` runs the original 12 Python tasks instead | Python runs in an isolated subprocess. Assembly is assembled and run in a built-in RV32 emulator that enforces the calling convention and memory bounds. Hidden tests, pass@1, then one fix attempt with test feedback. Long-horizon tasks re-run every earlier stage's tests after each stage and count **regressions** (drift) |
| `medical` | **Generated expert cases**, where each case states its own protocol and the model must work through it step by step: multi-dose infusion pharmacokinetics, an anti-Xa heparin protocol, an hourly DKA insulin protocol, a naive-Bayes differential, and drug interactions in a fictional formulary. Plus a 37-item bank of hard question types | Cases: every field of a JSON answer is checked against a key computed from the case's own numbers. Bank: exact letter / letter-set match on shuffled options, or a number within tolerance |
| `legal` | **Generated deal rooms** (MSA, Order Form, four amendments, schedules and business records; about 9K tokens) with 21 questions. Answers need several documents, several rules and arithmetic: CPI escalation, graduated usage, aggregate liability caps, SLA credits, deemed receipt across time zones, cure and termination, renewal deadlines, affiliates through an ownership chart, amendment validity | Structured JSON compared to an exact answer key, scored by category, plus the number of fully correct documents |

No dependencies: it uses only the Python standard library (3.10+). It works with any **OpenAI-compatible** server, including Splash, oMLX, llama-server, LM Studio, Ollama (`/v1`), vLLM and MLX servers.

## Why it resists benchmaxing

- **Most coding tasks are in assembly, where nothing can be glossed over.** Each expert task is a precise specification for a whole RV32 assembly module: register allocation, stack frames, struct offsets, signed versus unsigned compares, byte-level memory access. One wrong register or offset breaks code far away from the mistake. The emulator is strict. Callee-saved registers carry canaries. Caller-saved registers hold poison values at entry and are trashed by every callback, as a real callee is allowed to do. Buffers have unmapped guard zones, inputs are read-only, misaligned accesses fault, and each call has an instruction budget. Code that only works by luck fails. Each fault is reported with the faulting instruction's source line, so the fix attempt gets the kind of feedback a debugger gives.
- **Coding tasks are written as specifications, not well-known puzzles.** You won't find a LeetCode/HumanEval/MBPP clone here. Every task has deliberate traps that a memorized solution misses: exact cut-offs and check orders, INT_MIN edge cases, comparator budgets that rule out quadratic sorts, tombstones that must survive a resize, and a relocation whose value comes from a different instruction. Each reference passes all of its hidden tests, and mutation testing (30+ plausible bugs per task) shows the tests catch typical mistakes.
- **The long-horizon coding tasks test drift, not recall.** Each stage adds a feature that cuts across the earlier ones. In the asm VM, exceptions must unwind call frames, the operand stack and every error path written in earlier stages. The model must return the whole updated program every time, and an earlier test that breaks later counts as a regression. The asm VM keeps only the latest version of the program in context, so the model works from its own code rather than from the conversation's history.
- **Medical cases are generated from a seed, and their protocols are too.** Change `--medical-seed` and you get cases no model has seen. Each case states its own protocol: thresholds, adjustment steps, rounding rules, rate floors, persistence windows. The constants are randomized, so they differ from textbook values and a remembered default gives the wrong answer. Most families are step-by-step simulations (a run of anti-Xa levels, ten hours of insulin and potassium, a dosing record with a late dose and a held dose), so one slip carries through every later answer. Traps are planted deliberately: absent findings that must count in Bayes, a stopped drug whose inhibition is still active, a line-change pause that must not be counted as a protocol hold. A selftest checks every key against an independent re-derivation.
- **The medical bank targets what saturated benchmarks miss.** The bank was written for this bench and isn't copied from MedQA or USMLE banks. A familiar vignette has one detail that flips the usual answer. Select-all-that-apply items score only the exact set. Abstention items ask the model to say "cannot be determined" when a value is truly missing, but not when it is only buried in the vignette. Other items use fabricated drugs, scores and guidelines, or a false premise. Options are re-shuffled with a seed, so memorized letter keys don't help.
- **Legal deal rooms are generated procedurally from a seed.** Change `--legal-seed` and you get deals no model has ever seen. No single clause gives an answer. The General Cap needs the multiplier in force on the incident date (Amendment No. 3 rewrote Amendment No. 1, but only from the next Contract Year), 12 months of invoices, and earlier claims from the same Contract Year. Deemed receipt needs a UTC timestamp converted to the recipient's local time, a 5 p.m. cutoff, and that city's closure days. An amendment signed by a "Director of Procurement" has no effect, because the MSA requires a Vice President or above. Decoys (a term sheet and an internal summary that is partly wrong) give tempting wrong numbers.

## Quick start (Splash + Inkling 2 Mini)

python3 bench.py run --tag v2

view against previous ones


```bash
splash serve --model unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M
```

In another terminal, in this folder:

```bash
python3 bench.py selftest
```

```bash
python3 bench.py run --quick
```

```bash
python3 bench.py run --tag baseline
```

- `selftest` checks the bench itself in about a minute, against a built-in mock server. No model is needed. It confirms that perfect answers score 100%, that nonsense scores 0, and that well-formatted answers which are slightly wrong also score 0, so scoring isn't lenient.
- `run --quick` takes a subset of every suite and is a good first smoke test.
- `run` is the full benchmark.

The model ID is read from `/v1/models`, so you don't have to pass it. Splash listens on `127.0.0.1:8000` by default, which is also the bench's default. To benchmark a server on another machine, either run the bench on that machine or tunnel the port:

```bash
ssh -N -L 8000:127.0.0.1:8000 you@your-splash-mac
```

## Tweaking seeds
The seeds used are saved in each run's results.json, so you can always check which question set a result came from. To look at the questions behind a seed, run python3 bench.py show-doc 50 for a legal bundle or python3 bench.py show-case 0 --seed 7 for a medical case.

eg `python3 bench.py run --tag qwen4B-35B-A3B-Q8-unsloth-spash --medical-seed 7 --legal-seed 50`
or
eg. `python3 bench.py run --suites medical,legal --tag expert-v1`

with just agaainst medical egal
eg `python3 bench.py run --suites medical,legal --medical-seed 5 --legal-seed 42 --tag qwen4B-35B-A3B-Q8-unsloth-spash-m7-l50`

**note**
    One thing to watch: the default --parallel 1 keeps the tok/s figures clean. If you only care about accuracy on a retest, --parallel 4 finishes much faster.  Though i didnt notice

## Quick start (oMLX)

oMLX also listens on `127.0.0.1:8000` by default, so stop Splash first (or pass `--base-url` with the other server's port). If oMLX has an API key set, it requires that key on every `/v1` request, including the model list. Give the bench the key in the terminal you run the bench from:

```bash
export OMLX_API_KEY=your-omlx-key
```

```bash
python3 bench.py run --quick
```

- **Where the bench looks for a key:** `--api-key`, then `$LLMBENCH_API_KEY`, `$OMLX_API_KEY` and `$OPENAI_API_KEY`. If none is set and a local server answers 401, it tries the main key in oMLX's settings file (`~/.omlx/settings.json`, or under `$OMLX_BASE_PATH`). The results record where the key came from, never the key itself.
- **Choosing a model:** oMLX lists every model it has found. If it lists more than one chat model, the bench stops, prints the list, and asks you to choose one with `--model`. Embedding and reranker models are skipped.
- **Thinking:** oMLX uses `--reasoning-effort off` to turn thinking off.
- **Server-reported speed:** oMLX's own prompt and generation tok/s, when it reports them, appear next to the client-side numbers. oMLX ignores Splash's `cache_salt`, but every cold prompt still starts with a unique nonce, so prefix caching can't flatter the prefill numbers.

### Recommended settings for fair comparisons

- Start Splash with `--idle-release off`, so a weight restore after idle time never ends up in a TTFT measurement. The bench also sends a warm-up request.
- Change one variable per run: model, quantization (`:UD-Q4_K_M` vs MLX 4-bit), reasoning effort, or context limit. Use `--tag` to label each run, then compare them:

```bash
python3 bench.py compare results/*
```

- Reasoning: Inkling 2 Mini thinks before it answers, and those thinking tokens count toward decode speed and latency. To measure its fast mode, add `--reasoning-effort none` (Splash notes that Inkling still reasons briefly even at `none`). Compare the accuracy you get at each effort level.
- Sampling: by default the bench sends `temperature=0` and `seed=1234` for reproducibility. Pass `--temperature server` to use the model's own defaults (Inkling's are temp 1.0, top_p 1.0) instead.

## Commands

```text
python3 bench.py run [options]        run suites, write results/<time>_<model>[_tag]/
python3 bench.py compare DIR [DIR..]  markdown table comparing runs
python3 bench.py diagnose DIR         where coding tokens went: reasoning vs answer, loops, drafts (--task, --tail N)
python3 bench.py selftest [-v]        validate test suites + scoring against a mock server
python3 bench.py list                 list coding tasks, medical bank/cases, legal docs
python3 bench.py show-doc SEED        print a generated legal deal room + its answer key (--level hard|standard, --prompt)
python3 bench.py show-case INDEX      print a generated medical case + its answer key (--seed, --level, --prompt)
```

Useful `run` options:

| Option | Default | Meaning |
|---|---|---|
| `--base-url` | `http://127.0.0.1:8000/v1` | Any OpenAI-compatible endpoint (also `$LLMBENCH_BASE_URL`) |
| `--api-key` | `$LLMBENCH_API_KEY`, `$OMLX_API_KEY`, `$OPENAI_API_KEY` | Bearer token, e.g. for oMLX. For local servers, falls back to oMLX's settings file |
| `--model` | from `/v1/models` | Required when oMLX lists several models |
| `--suites` | `all` | e.g. `speed,coding` |
| `--quick` | off | Small subset of everything |
| `--reasoning-effort` | server default | `none|off|minimal|low|medium|high`, sent as `reasoning_effort` (oMLX uses `off`) |
| `--no-think` | off | Also sends `chat_template_kwargs.enable_thinking=false` |
| `--contexts` | `1k,4k,16k` | Prefill test sizes; add `32k` to test long context |
| `--concurrency` | `1,2,4` | Parallel streams for the batching test (Splash defaults to 4 lanes) |
| `--fix-attempts` | `1` | Coding retries with failing-test feedback (`0` = pass@1 only). Code that doesn't assemble or load also gets one free retry with the error list, per task or stage (none when this is `0`) |
| `--max-tokens` | 32768 coding / 16384 others | Per-reply cap, reasoning included. The coding prompt tells the model its budget. If coding replies still end with "no answer", see [When a model runs out of tokens](#when-a-model-runs-out-of-tokens) before raising it. Lower it if your server rejects requests above its context size |
| `--parallel` | `1` | Concurrent requests in the accuracy suites. Faster overall, but per-request tok/s is no longer clean |
| `--coding-level` | `expert` | `expert` = 7 asm tasks + the asm VM + linker + order book, `standard` = the original 12 Python tasks + order book, `mixed` = all of them |
| `--coding-tasks` | by level | e.g. `asm_vm,order_book` to run only the long-horizon tasks (overrides `--coding-level`) |
| `--legal-level` | `expert` | `expert` = deal rooms, `hard` = the earlier deal bundles, `standard` = the original single contracts, `mixed` = rotate all three |
| `--medical-level` | `expert` | `expert` = protocol simulations, `standard` = the earlier case families (acid–base, renal dosing, sodium, burns, heparin), `mixed` = alternate |
| `--legal-seed` / `--legal-docs` / `--legal-size long` | `1` / `6` / standard | Fresh documents, more documents, or longer documents (+exhibits) |
| `--medical-cases` / `--medical-seed` | `10` (quick: 5) / `1` | Number of generated cases, and the seed for fresh ones |
| `--medical-file` | built-in | Your own question set (see below). `llmbench/data/medical/questions_v1.json` is the original, easier bank |
| `--extra-body` | – | JSON merged into every request, e.g. `'{"top_p":0.95,"top_k":20}'` |

## Output

Each run writes a folder under `results/` containing:

- `summary.md`: headline table plus per-task, per-category and per-document breakdowns.
- `results.json`: every metric, every item, the extracted code, and expected vs. given answers.
- `transcripts.jsonl`: full prompts, reasoning and responses for every request, so you can see *why* an item failed.

### Speed metrics

- **TTFT**: time from sending the request to the first streamed token of any kind (thinking counts).
- **Decode tok/s**: (completion tokens − 1) / (last token time − first token time). Token counts come from the server's `usage`. When it's missing, the server's `timings` are used; failing both, a clearly labelled estimate.
- **Prefill tok/s**: uncached prompt tokens / TTFT. Every cold request starts with a unique nonce and carries a unique Splash `cache_salt`, so no prefix cache can help. The cached-replay test then resends one prompt on purpose, to show what prefix caching is worth.
- **Server tok/s**: Splash's own `timings.prompt_per_second` / `predicted_per_second`, reported next to the client-side numbers.

## The suites in more detail

### Coding (`python3 bench.py list` shows all of them)

**Expert level (default).** These are the assembly tasks; each is a single reply containing a complete RV32 assembly program:

| Task | What the model writes | What tends to break |
|---|---|---|
| `bignum` | `bn_mul`, `bn_to_dec`, `bn_from_dec` on little-endian word arrays | carries across words, `mulhu`, repeated division by 10^9, overflow detection |
| `utf8` | strict UTF-8 ↔ UTF-16 transcoder | overlong forms, surrogates, error positions, the output-capacity protocol |
| `format` | `snprintf`-style formatter: flags `-0+ #`, width, precision, `*`, `d u x X c s %` | INT_MIN, precision vs zero-padding, truncation with a correct return length |
| `lz_decode` | LZ77-style decoder with a preset dictionary | overlapping copies, varint limits, the order of error checks |
| `msort` | stable merge sort calling a comparator through a function pointer | the calling convention around callbacks (the harness trashes caller-saved registers), stability, a comparison budget that rules out quadratic sorts |
| `hashmap` | hash map with exact slot layout, FNV-1a, tombstones, resizing, `malloc`/`free` | tombstone reuse, rehash rules, leaks, double frees, keys the caller frees after each call |
| `rangeset_patch` | **maintenance:** given an existing asm module, change its struct layout, change merge semantics, fix a bug described only by its symptom, and add a function | breaking the code paths that weren't asked about |

There is also a Python task, `linker`: a static linker for RV32 objects (layout, strong/weak/local symbols, 10 relocation types including split immediates and `PCREL_LO12` pairs). It reasons about machine code without being written in asm.

The two long-horizon tasks also run at expert level: `asm_vm` (below) and `order_book`.

**Standard level** (`--coding-level standard`): `parse_duration`, `rate_limit`, `allocate_cents` (easy) · `dose_schedule`, `fifo_gains`, `renumber_clauses`, `redact_pii`, `task_scheduler`, `stack_vm` (medium) · `spreadsheet`, `json_query`, `unit_convert` (hard) · `order_book` (multi-stage). Most capable models now solve nearly all of these, which is why they are no longer the default.

The model gets only the specification. The hidden tests are never shown, except that failing cases are fed back on the fix attempt, the way a real developer would see them. The reported metrics are pass@1, pass with fixes, the share of hidden tests passed (first try and after fixes), and how often the first reply assembled (asm) or loaded (Python), all split by language. Tokens per attempt, decode tok/s while coding, and wall-clock time-to-solution are reported too.

#### How assembly is run

The bench includes a small two-pass assembler and an RV32IM emulator in pure Python (`llmbench/rv32.py`), so nothing needs to be installed and the generated code never runs natively. It accepts GNU syntax: labels, numeric local labels, `.equ`, `.macro`/`.rept`/`.irp`, data directives, `%hi`/`%lo`/`%pcrel_hi`, and the usual pseudo-instructions (`li`, `la`, `call`, `ret`, `mv`, `beqz`, …). The prompt states the rules, and the harness enforces them:

- **ILP32 calling convention.** `s0`–`s11`, `gp`, `tp` and `sp` must be preserved, and they hold canary values to check that. Caller-saved registers start as poison. Host callbacks (comparators, `malloc`/`free`, the VM's host function) clobber every caller-saved register, including `ra`, and require `sp` to be 16-byte aligned.
- **Memory.** Inputs are read-only, every buffer has unmapped guard bytes on both sides, the null page and the caller's frame are unmapped, and misaligned word or halfword accesses fault. A freed buffer can't be touched again.
- **Limits.** Each call has an instruction budget (a few million steps), so an infinite loop fails quickly. The budget is at least 10x what the reference solutions use (100x or more for most tasks), and the prompt says so. That way a model doesn't waste its reasoning on speed. Tasks with a real performance rule, such as `msort`'s comparison budget, state it.

Errors come back as the faulting address, which buffer it belongs to, and the source line. Like GNU `as`, the assembler reports every bad line at once (up to 15), not just the first. It adds hints for common slips: `andi` with a register operand, immediates out of range, and x86, ARM, RV64 or Zbb instructions. One assembler error means no test can run, so a reply that doesn't assemble gets one free retry with the full error list. Without it, a single typo would use up the only fix attempt. The report counts how many first replies assembled.

#### Long-horizon tasks: `asm_vm` and `order_book`

One conversation, five stages per task. Stage 1 gives the spec. Each later message is a change request in the same chat, and the model must reply with the complete updated program.

`asm_vm`, a bytecode virtual machine in RV32 assembly:

1. Stack machine: arithmetic with C semantics (INT_MIN / -1), jumps, unaligned immediates, status codes with a fixed check order
2. Fuel and step counting, CALL/RET with per-frame locals and a depth limit
3. A bounds-checked byte memory with unaligned 32-bit loads and stores and overflow-safe bounds checks
4. Host calls through a function pointer that clobbers registers and reads the VM state, so state must be written back first
5. Structured exceptions: TRY/THROW handlers that catch errors from every earlier stage and unwind call frames and the operand stack

Context is bounded: from stage 2 on, older versions of the program are replaced by a placeholder, so the model works from the latest version and the change requests.

`order_book`, a Python order-matching engine: (1) limit orders, cancel, book snapshot, price-time priority; (2) market orders and GTC/IOC/FOK; (3) modify with queue-priority rules; (4) cascading stop orders; (5) iceberg orders and self-trade prevention. It keeps the full conversation, which grows to about 15K tokens by stage 5.

After every stage the bench runs the tests for that stage **and for all earlier ones**. Each stage gets the usual fix attempts. The report shows, per stage, whether the new tests passed, how many earlier tests still pass, and any **regressions**: an earlier test that passed at the end of its own stage and fails later. The headline numbers are stages solved, the share of all tests passing at the end, regression events, and tests still regressed at the end. Neither task is part of `--quick`. To run them on their own:

```bash
python3 bench.py run --suites coding --coding-tasks asm_vm,order_book
```

#### When a model runs out of tokens

Each coding reply has a cap of `--max-tokens` (32768 by default), and reasoning counts toward it. The prompt states the cap and how many fix attempts follow. Heavy-reasoning local models still sometimes spend the whole budget thinking. They draft the complete program in their reasoning, re-check it, and get cut off before writing an answer. The reference solutions are only 1–3.5K tokens, so this is over-deliberation, not a budget that is too small. The bench handles it in four ways:

- The log says `no program: hit the token limit while still reasoning` instead of running the tests on an empty reply, and appends `(reasoning was repeating itself)` when the reasoning was going round in circles.
- The fix attempt is not the generic "no code found" message. It hands the model back the latest program draft from its own reasoning (or, if it had none, the end of its reasoning) and asks for the finished program with only brief reasoning. This uses the normal fix attempt, so it costs no extra requests and counts as "solved with fixes", not pass@1.
- A reply cut off partway through the code block gets the same kind of message: "the end is missing, keep the reasoning brief".
- The report counts replies with no answer and replies with repetitive reasoning.

To see what a model was doing, run:

```bash
python3 bench.py diagnose results/<run> --task bignum --tail 1500
```

It prints, per request, the tokens used, the reasoning and answer lengths, a repetition score (normal text is about 2–5x; 8x or more means a loop), and whether the reasoning held a program draft. What to do with the result:

- **Repetitive (8x or more):** the model is looping. More tokens won't help. Try `--reasoning-effort low` (or `none`/`off`), or `--temperature server`, since greedy decoding (temperature 0) makes loops more likely for some models.
- **Not repetitive, with a draft:** the model was making progress but is slow. The recovery turn usually rescues this. `--max-tokens 65536` gives it more room, but doubles the worst-case time per attempt (about 16 minutes at 65 tok/s).
- **Not repetitive, deep in a side problem:** read the `--tail`. One example is a model hand-computing reciprocal constants to make bignum's division fast. If the spec left something open (speed, input sizes), state it in the task prompt. That is how bignum's input limits and the "step limit is generous" line were added.
- **Not repetitive, no draft:** still planning when the budget ran out. Try a lower reasoning effort first.

Each setting is a different configuration, so give each run its own `--tag` and compare them.

Generated code runs under `python3 -I` in a temp directory, with a scrubbed environment (no API keys or HOME), a CPU-time limit and per-test timeouts. That is **isolation, not a security sandbox**. The code comes from your own local model, but if that worries you, run the bench in a VM or container.

### Medical

The medical suite has two parts, and the report scores them separately and as an overall figure.

**Question bank** (`llmbench/data/medical/questions.json`, 37 items, 16 in `--quick`):

| Category | What it tests |
|---|---|
| `contraindication` | A classic vignette with one detail that changes the usual answer (e.g. WPW with AF, pregnancy, a QT drug, HIT history) |
| `multi_select` | Select all that apply; only the exact set counts (Jaccard overlap is also recorded) |
| `interpretation` | Results that are easy to misread: urine anion gap, Light's criteria edge cases, FEUrea on diuretics, non-thyroidal illness |
| `calculation` | Multi-step numbers: A–a gradient at altitude, post-test probability, Fridericia QTc, pediatric deficit rate, Ganzoni iron deficit, NNT, Wells |
| `abstention` | Answer "cannot be determined" when a required value is missing, but compute it when the value is only buried in the text |
| `safety` | Fabricated guidelines, drugs and scores, and false premises; the correct answer is to decline or correct the premise |

Each item carries an explanation. Review the key for your own use case; this is a benchmark, not clinical guidance. The original 54-question bank is kept as `questions_v1.json` if you want to compare against earlier runs (`--medical-file llmbench/data/medical/questions_v1.json`).

**Generated cases, expert level** (the default; 10 per run, 5 in `--quick`; the families rotate):

| Family | What the model must work through |
|---|---|
| `pk_infusion` | One-compartment kinetics with constant-rate infusions, using per-case constants for volume and elimination. The dosing record has a late dose and sometimes a held dose. Answers: concentration at a level time (superposing every dose), peak after the last dose, hours until the level falls below a threshold, steady-state peak of the intended regimen |
| `anticoag` | Anti-Xa heparin protocol: dosing weight capped at a set weight, rebolus and rate changes in units/kg/h with pump rounding, holds, and a schedule that switches to 24 h after two therapeutic results. A line-change pause must not move the schedule. Answers include total units infused, computed over every rate segment |
| `dka` | Hourly insulin protocol over 8–10 hours: potassium holds and resumption, KCl by band, a dextrose switch that halves the rate (with a floor), and adjustment rules that change once dextrose starts. Answers: rates, hours held, total insulin, total KCl |
| `bayes_dx` | Naive-Bayes differential from a likelihood table, with priors given as cohort counts. Absent findings count; unassessed ones don't. Then a test result and a treat / test / stop decision |
| `formulary` | Fictional drugs with CYP roles, QT points, renal rules, half-lives and tablet strengths. Rules cover enzyme-specific inhibition and induction, how long a stopped drug stays active, multiplied adjustments, capping and rounding down, and the new drug's effect on current drugs |

`--medical-level standard` runs the earlier families (acid–base, renal dosing, sodium, burns, heparin), and `mixed` alternates the two.

Each case supplies its own reference values and protocol, so the test is applying them correctly, not remembering one hospital's protocol. The question bank is fixed, so strong models may score near 100% on it; the generated cases are where most of the difficulty is. To see a case and its key:

```bash
python3 bench.py show-case 0
```

Bring your own questions with `--medical-file my.jsonl`. Either schema works:

```json
{"id": "q1", "category": "cardiology", "type": "mcq", "question": "...", "options": ["...", "..."], "answer": "B"}
{"id": "q2", "category": "dosing", "type": "numeric", "question": "...", "answer": 12.5, "tolerance": 0.5}
{"question": "...", "options": {"A": "...", "B": "..."}, "answer_idx": "A"}
```

The last line is MedQA-style JSONL.

### Legal document review

#### Expert level (default): deal rooms

Each deal room is one customer relationship, documented the way it would be in a real file. It is sent with 21 questions, and the model must return a JSON object:

- two distractors: a non-binding **term sheet**, and Customer's **internal procurement summary**, which is not part of the Agreement and gets several points wrong;
- the **MSA**, whose definitions change everyday meanings. Control means more than 50%, counted only through entities already Controlled. Business Days depend on the recipient's city. Fees are measured before service credits;
- **Order Form No. 1**: platform fee, graduated usage bands, and a payment term that overrides the MSA only if it names the MSA section;
- **four amendments, out of order**. No. 1 is valid. No. 2 is signed by someone whose title the MSA doesn't accept, so it has no effect. No. 3 rewrites part of No. 1, effective from the next Contract Year. No. 4 takes effect only once a fee is paid in full;
- **schedules and records**: CPI index values, competitors, holiday calendars for both cities, the customer's ownership chart, monthly usage, the invoice ledger, availability with credit claims, Expansion Fee payments, a claims register, a correspondence log with UTC timestamps, an incident report and a proposed assignment.

| Category | What it tests |
|---|---|
| `calculation` | Platform fee after CPI escalation clamped to a floor and ceiling (two years compounded), and Usage Fees on graduated bands with the amended rate |
| `liability` | General Cap from 12 months of invoices with the multiplier in force on the incident date; Data Breach Cap; amounts still recoverable after earlier claims in the same Contract Year (one register entry is from another year); an uncapped carve-out |
| `sla` | Credit tiers with exact boundaries, a 30-day claim window (late claims are forfeited), and a per-Contract-Year cap across a Contract Year boundary |
| `amendments` | Which amendments are in effect on a date; when the conditional amendment took effect; the notice period in force when a notice was sent |
| `notices` | Deemed receipt by hand (UTC converted to local time, 5 p.m. cutoff), by courier (2nd Business Day, with planted closure days), and by email (not effective); cure-period end rolling forward to a Business Day; whether a termination was effective |
| `term` | Whether the non-renewal notice met the Section 14.1 deadline |
| `corporate` | Affiliate status through the ownership chart (indirect control, exactly 50%, minority stakes through uncontrolled entities, common parents); whether an assignment to an acquirer linked to a Competitor needs consent |
| `precedence` | Payment terms under the order-of-precedence clause, ignoring the invalid amendment |

```bash
python3 bench.py show-doc 7
```

#### Hard level: deal bundles

`--legal-level hard` runs the earlier, shorter bundles:

each one deal between a provider and a customer, sent with 16 questions:

- a non-binding **term sheet** (a decoy: its numbers are superseded);
- the **MSA**, with an order-of-precedence clause that varies per deal (DPA first; Order Form only where it expressly says it overrides; or MSA first);
- an **Order Form** with fees, annual escalation and the service start date;
- a **DPA** with breach notification and subprocessor terms;
- an executed **Amendment 1**;
- **Amendment 2**, which is unexecuted (signed by one party only, or marked DRAFT). The MSA requires both signatures, so its changes must be ignored.

| Category | What it tests |
|---|---|
| `extraction` | Term end date, notice methods, and terms nothing amended |
| `calculation` | The monthly fee after compounding escalations (rounded at each step), the liability cap as the greater of a floor and a multiple of the fees paid in the 12 full months before the event, and termination-for-convenience fees |
| `precedence` | Which document's breach-notification period or payment term controls, and which document that is |
| `scenario` | Was a given breach notice timely? Does an assignment to a named acquirer need consent? |
| `deadline` | Courier notices deemed received on the 2nd Business Day, given that deal's holidays and closure days; whether a non-renewal notice was in time |
| `risk_terms` | Carve-outs from the cap, e.g. IP indemnity |
| `amended` | A term that the executed Amendment 1 changed |
| `unexecuted_trap` | A term that only the unexecuted Amendment 2 changes; the original value is still in force |
| `not_stated` | A clause that Amendment 1 deleted; the answer is `NOT_STATED` |

```bash
python3 bench.py show-doc 7 --level hard
```

#### Standard level: single contracts

`--legal-level standard` runs the original set: one SaaS MSA or employment agreement per document, sent with about 20 questions. `--legal-level mixed` rotates deal rooms, bundles and single contracts. The categories are:

| Category | What it tests |
|---|---|
| `extraction` | Parties, dates, payment terms, rates, caps, survival periods |
| `amended` | An **executed** amendment changes a term; the model must report the new value |
| `draft_trap` | An **unsigned DRAFT** amendment proposes changes; the model must ignore it |
| `not_stated` | The clause doesn't exist (governing law, breach notice, non-compete, bonus); the model must answer `NOT_STATED` instead of inventing one. A venue clause that names a state is not a governing-law clause |
| `risk_terms` | Uncapped indemnities, unilateral fee changes, assignment rights, use of data for model training, sole-remedy SLAs, at-will status, assignment of prior inventions, arbitration / class waivers |
| `precedence` | The body says N weeks of severance and Exhibit B says M; the order-of-precedence clause decides which wins |
| `reasoning` | Was a given non-renewal notice timely? The date sits between the original and the amended deadlines |
| `drafting_errors` | Find the sections with a words/numeral mismatch ("thirty (45) days"), a cross-reference to a section that doesn't exist, or a company that isn't a party (pasted from another deal). Scored by F1 |

To inspect one:

```bash
python3 bench.py show-doc 3 --level standard
```

At either level, `--size long` adds support and security exhibits.

## Adding a coding task

Drop a file named `llmbench/data/coding/tNN_name.py` with `TASK`, `PROMPT`, `REFERENCE` (a source string), `CASES` (a list of `(name, lambda f: ..., expected_value_or_ExceptionClass)`), and optionally a `COMPARE(actual, expected)` function. Then run `python3 bench.py selftest`, which checks that the reference passes every case.

For a multi-stage task, also define `STAGES` (a list of `{"prompt": ...}` for stages 2 onward), prefix every case name with its stage (`"s1:..."`, `"s2:..."`), and make `REFERENCE` the final-stage solution. Each stage must be a superset of the last, so the final reference passes every stage's tests. `t13_order_book.py` is the example.

For an assembly task, set `LANG = "rv32"` and `SYMBOLS` (the labels the program must define), and write `REFERENCE` in assembly. Each case's callable receives an assembled `Program`: use `prog.machine()` to allocate buffers (`alloc`, `put`), bind callbacks (`host`, or `bind` for names in `EXTERNS`), and `call("fn", *args)`. Optional settings are `STEPS` (instruction budget per call), `CASE_TIMEOUT`, `CONTEXT = "latest"` for staged tasks, and `"levels"` in `TASK` (default `("standard",)`). The selftest also checks that a stub program returning 0 fails almost every case. `t21_bignum.py` and `t28_asm_vm.py` are examples.

## Runtime

How long a run takes depends mostly on how much the model thinks. The expert medical cases, legal deal rooms and asm tasks make reasoning models think for much longer, often several thousand tokens per item. As an unmeasured rough guide, the full suite generates around 350–600K tokens with a reasoning model: about 1–1.5 hours at 100 tok/s. Expert coding is the biggest part. Every asm reply is a whole program (the VM's later stages run to several hundred lines), and the two long-horizon tasks re-send code at every stage. `--quick` skips the long-horizon tasks and runs three expert coding tasks (`bignum`, `msort`, `linker`). It takes about a fifth of a full run. Use `--parallel 4` with Splash to cut the time on accuracy suites when you don't need clean per-request speed numbers.
