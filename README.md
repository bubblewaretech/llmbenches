# llmbench

A benchmark for local LLMs that measures **inference speed** together with **accuracy** on three workloads:

| Suite | What it measures | How it's scored |
|---|---|---|
| `speed` | Decode tok/s, cold prefill tok/s and TTFT at 1K/4K/16K prompts, cached-prefix TTFT, aggregate throughput with 1/2/4 parallel streams | Client-side timing of the token stream, plus server-reported `timings` when available (Splash, llama-server) |
| `coding` | 12 original Python tasks (easy → hard) with 237 hidden tests, plus generation speed and time-to-solution | Code runs in an isolated subprocess against hidden tests. pass@1, then one fix attempt using test feedback |
| `medical` | 54 original clinical questions: calculations, lab/ECG interpretation, emergency management, pharmacology, diagnosis, infectious disease, hallucination traps | Exact letter match on shuffled options, or a numeric answer within a tolerance |
| `legal` | Review of generated contracts (SaaS MSAs and employment agreements, about 3.5–6K tokens each): extraction, amendments, risk terms, missing clauses, order of precedence, deadline arithmetic, spotting drafting errors | Structured JSON compared to an exact answer key. F1 for drafting errors |

No dependencies: it uses only the Python standard library (3.10+). It works with any **OpenAI-compatible** server, including Splash, llama-server, LM Studio, Ollama (`/v1`), vLLM and MLX servers.

## Why it resists benchmaxing

- **Coding tasks are written as specifications, not well-known puzzles.** You won't find a LeetCode/HumanEval/MBPP clone here. Every task has deliberate traps that a memorized solution misses: exact integer or Decimal arithmetic where floats fail, C-style vs Python integer division, banker's rounding applied once per sale, pre-order vs BFS traversal, simultaneous vs chained replacements, `true != 1`, and validating before executing. A self-check confirms that naive solutions fail the trap tests.
- **The medical questions were written for this bench** and aren't copied from MedQA or USMLE banks. Options are re-shuffled with a seed, so memorized letter keys don't help. Seventeen items are calculations that are graded numerically. Five items are *hallucination traps*: a nonexistent drug, syndrome or trial, or a false premise. The correct answer is to decline.
- **Legal documents are generated procedurally from a seed.** Change `--legal-seed` and you get contracts no model has ever seen, each with its own exact answer key.

## Quick start (Splash + Inkling 2 Mini)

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

- `selftest` checks the bench itself in about 10 seconds, against a built-in mock server. No model is needed.
- `run --quick` takes a subset of every suite and is a good first smoke test.
- `run` is the full benchmark.

The model ID is read from `/v1/models`, so you don't have to pass it. Splash listens on `127.0.0.1:8000` by default, which is also the bench's default. To benchmark a server on another machine, either run the bench on that machine or tunnel the port:

```bash
ssh -N -L 8000:127.0.0.1:8000 you@your-splash-mac
```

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
python3 bench.py selftest [-v]        validate test suites + scoring against a mock server
python3 bench.py list                 list coding tasks, medical categories, legal docs
python3 bench.py show-doc SEED        print a generated contract + its answer key (--prompt for the full prompt)
```

Useful `run` options:

| Option | Default | Meaning |
|---|---|---|
| `--base-url` | `http://127.0.0.1:8000/v1` | Any OpenAI-compatible endpoint (also `$LLMBENCH_BASE_URL`) |
| `--suites` | `all` | e.g. `speed,coding` |
| `--quick` | off | Small subset of everything |
| `--reasoning-effort` | server default | `none|minimal|low|medium|high`, sent as `reasoning_effort` |
| `--no-think` | off | Also sends `chat_template_kwargs.enable_thinking=false` |
| `--contexts` | `1k,4k,16k` | Prefill test sizes; add `32k` to test long context |
| `--concurrency` | `1,2,4` | Parallel streams for the batching test (Splash defaults to 4 lanes) |
| `--fix-attempts` | `1` | Coding retries with failing-test feedback (`0` = pass@1 only) |
| `--max-tokens` | 16384 coding / 8192 others | Raise this if `truncated_responses` > 0 for a heavy-reasoning model |
| `--parallel` | `1` | Concurrent requests in the accuracy suites. Faster overall, but per-request tok/s is no longer clean |
| `--legal-seed` / `--legal-docs` / `--legal-size long` | `1` / `6` / standard | Fresh documents, more documents, or longer documents (+exhibits) |
| `--medical-file` | built-in | Your own question set (see below) |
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

`parse_duration`, `rate_limit`, `allocate_cents` (easy) · `dose_schedule`, `fifo_gains`, `renumber_clauses`, `redact_pii`, `task_scheduler`, `stack_vm` (medium) · `spreadsheet`, `json_query`, `unit_convert` (hard).

The model gets only the specification. The hidden tests are never shown, except that failing cases are fed back on the fix attempt, the way a real developer would see them. The reported metrics are pass@1, pass with fixes, the share of hidden tests passed, tokens per attempt, decode tok/s while coding, and wall-clock time-to-solution.

Generated code runs under `python3 -I` in a temp directory, with a scrubbed environment (no API keys or HOME), a CPU-time limit and per-test timeouts. That is **isolation, not a security sandbox**. The code comes from your own local model, but if that worries you, run the bench in a VM or container.

### Medical

The categories are calculation, interpretation, management, pharmacology, diagnosis, infectious and safety. They test stable, guideline-level knowledge (ADA DKA potassium threshold, AHA thrombolysis BP limits, IDSA C. difficile, FDA metformin labeling, and so on). Each item carries an explanation in `llmbench/data/medical/questions.json`. Review the key for your own use case; this is a benchmark, not clinical guidance.

Bring your own questions with `--medical-file my.jsonl`. Either schema works:

```json
{"id": "q1", "category": "cardiology", "type": "mcq", "question": "...", "options": ["...", "..."], "answer": "B"}
{"id": "q2", "category": "dosing", "type": "numeric", "question": "...", "answer": 12.5, "tolerance": 0.5}
{"question": "...", "options": {"A": "...", "B": "..."}, "answer_idx": "A"}
```

The last line is MedQA-style JSONL.

### Legal document review

Each document is sent once with about 20 questions, and the model must return a JSON object. The answer key comes from the generator, and scores are reported by category:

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

To inspect what the model sees:

```bash
python3 bench.py show-doc 3
```

`--size long` adds support and security exhibits.

## Adding a coding task

Drop a file named `llmbench/data/coding/tNN_name.py` with `TASK`, `PROMPT`, `REFERENCE` (a source string), `CASES` (a list of `(name, lambda f: ..., expected_value_or_ExceptionClass)`), and optionally a `COMPARE(actual, expected)` function. Then run `python3 bench.py selftest`, which checks that the reference passes every case.

## Runtime

How long a run takes depends mostly on how much the model thinks. As a rough guide, the full suite generates around 100–200K tokens with a reasoning model: about 20–40 minutes at 100 tok/s. `--quick` is about a quarter of that. Use `--parallel 4` with Splash to cut the time on accuracy suites when you don't need clean per-request speed numbers.
