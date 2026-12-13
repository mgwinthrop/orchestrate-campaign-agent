# Campaign allocation agent

For each client request, the agent recommends how to spend the remaining ad budget: which ad variants, in which scopes, and how much. Every figure is traced to source records available at the request's `as_of` date. An evaluator grades the full run without making model calls.

- `code/main.py` is the agent's batch entry point. It answers every request in `dataset/marketing_requests.csv` and writes `output.csv` at the repository root.
- `code/evaluation/` is the evaluator. It writes `evaluation.md` (one verdict per scored case) and `usage_report.md` (model calls, tokens and cost of the scored run).

## Setup

You need Python 3.13 (see `.python-version`) and the challenge's `dataset/` folder next to this `code/` folder. The code finds the dataset at `../dataset` relative to `code/`; `--data-dir` overrides that for `main.py`.

The dataset is not in this repository. It comes from HackerRank's challenge repository; copy it in (it is git-ignored here):

```bash
# from the repository root
git clone --depth 1 https://github.com/interviewstreet/hackerrank-orchestrate-december26.git /tmp/orchestrate-upstream
cp -R /tmp/orchestrate-upstream/dataset ./dataset

uv venv --python 3.13 code/.venv
uv pip install --python code/.venv/bin/python -r code/requirements.lock   # exact tested versions
# or: python3.13 -m venv code/.venv && code/.venv/bin/pip install -r code/requirements.lock

ant auth login            # Claude Console sign-in; or export ANTHROPIC_API_KEY in the same shell
```

`code/requirements.txt` lists the two direct dependencies, pinned to the tested versions: `anthropic` (the Messages API client) and `imageio-ffmpeg` (the ffmpeg binary used to read video frames and durations). `code/requirements.lock` pins the complete set installed in the tested environment. The evidence code, the evaluator and the offline tests otherwise use only the standard library.

## Reproduce `output.csv`

One command, run from the repository root, makes a fresh scored run and writes `./output.csv`:

```bash
code/.venv/bin/python code/main.py --run-id repro-01 --workers 4
```

- **Cost and time:** every request is a paid model run. The submitted run used `claude-opus-5-5`: $63.97 billed over 2,050 requests at list prices, of which 2,038 calls ($63.16) are in the traces (`evaluation/usage_report.md`). With 4 workers it takes about an hour.
- **Interruptions:** add `--resume` to the same command to continue. Completed cases are not asked again.
- **When `output.csv` is written:** only once every request has a valid selected plan.
- **Rebuilding without model calls:** `--resume` on a finished run rebuilds `output.csv` from its saved plans without asking the model again. The submitted run, `scored-2026-12`, is not included in this repository (its traces hold every prompt, output and usage record), so use your own run ID:

  ```bash
  code/.venv/bin/python code/main.py --run-id repro-01 --resume
  ```

- **Reports:** from a finished run, checked against `output.csv`. This is offline. The committed `evaluation/evaluation.md` and `evaluation/usage_report.md` are the reports generated from the submitted run:

  ```bash
  code/.venv/bin/python code/evaluation/main.py final --selection code/runs/<run-id>/selection.json --output-csv output.csv
  ```

## How the solution uses comparison results

- **Visibility.** Only A/B comparisons completed at the request's `as_of` are visible. `get_comparison` refuses any other comparison ID.
- **What the tool returns.** For each arm: the arm ID, the assigned deliveries pooled by ad and scope, and primary and secondary results with the counts behind them. It also returns a `record_diff`, computed from the records themselves, which splits these into held fixed and varied:
  - scope (market, audience, placement);
  - ad copy;
  - CTA label;
  - media attachment;
  - delivery date;
  - arm spend.

  The model checks the comparison's own `changed_element` and `held_fixed` text against it.
- **Credit only for isolated elements.** The system prompt tells the model to credit a specific element (copy, CTA, visual) only when the comparison isolates it. If the records show the scope also varied, for example a different audience or language setting, the difference cannot be credited to the creative.
- **Results feed the booking.** A comparison can support funding the winning arm's ad, but only through that ad's own confirmed results in an eligible scope.
- **Reporting.** Analyzed comparisons are reported with their recorded `comparison_id` and arm IDs. The verifier and the independent check confirm both against the records.
- **Proposed tests** are reported with status `proposed`, arms, what varies, what is held fixed, a decision rule, and the estimated cost against the testing allowance. A proposed test does not change today's allocation or `unallocated_budget_usd`.

## How the evaluator reviews decisions

`code/evaluation/main.py final` replays every selected plan without model calls and gives one verdict per case in `evaluation.md`. It combines four kinds of check:

1. **`verify_row`** (`campaign_agent/verify.py`) rebuilds the evidence from SQLite. It checks:
   - budget reconciliation;
   - scope eligibility, caps and ad limits;
   - confirmed primary and secondary results at the cutoff;
   - citations that exist and predate the cutoff;
   - figures that match the cited record;
   - recomputed decision metrics, comparison arms and video timestamps.
2. **Cross-campaign checks** (`cross_checks.py`): ad-limit aggregates, source support (latest snapshot, subject, figure attribution), and whether the trace actually retrieved what the plan cites.
3. **Case-specific evals** (`code/evals/`), applied only to the exact request they were written for.
4. **The independent rule check** (`independent_check.py`): a second implementation of the hard rules that shares no code with the agent.

`usage_report.md` counts every attempt of the run once and prices each token type at its own rate. A call whose usage is unknown is listed with an upper bound, never as zero.

## Cost and nondeterminism

**Cost.** The submitted run cost $63.97 at list prices, about $0.128 per request. The traces record $63.16. The other $0.80 is 12 requests sent while the machine slept, whose responses never reached the agent; the provider's usage records confirm them (see "Calls with unknown usage" below). Lower-cost routing (`--model-policy tiered`) is opt-in for future runs; see "Model routing" below.

**What varies between runs:**
- the wording, citations and test designs the model writes;
- the allocation the model proposes when the evidence leaves room for judgement, such as how much to place in a scope with no recorded cap.

**What stays fixed:**
- the evidence the tools return for a given request and `as_of`;
- the decision metrics, which code computes, not the model;
- every pre-submit and evaluator check.

A fresh run will therefore not reproduce `output.csv` byte for byte. Every plan must still pass the same blocking checks before it is accepted.

## Prompts

- **System prompt:** `SYSTEM_PROMPT` in `code/campaign_agent/agent.py`.
- **Tool definitions and descriptions:** `TOOL_DEFS` in `code/campaign_agent/tools.py`.
- **Per-request user message:** built in `run_agent` in `agent.py`.

Every attempt's `trace.jsonl` records the exact system prompt and messages sent.

## Layout

| Path | What it is |
|---|---|
| `main.py` | Batch entry point: run ledger, retries, routing, spend cap, `output.csv` |
| `campaign_agent/` | Evidence retrieval, tools, agent loop, output writer, verifier, routing, pricing |
| `evaluation/` | Evaluator, reports, independent rule check, canary comparison |
| `evals/` | Case-specific acceptance evals for worked samples |
| `tests/` | Offline tests: no network or model calls |
| `runs/case_01/`, `runs/case_03*/`, `runs/sample_selection.json` | Saved runs of two worked-sample cases, used by the tests and the sample evaluator report. The full scored and canary runs are not included. |
| `run_case.py`, `evidence_report.py` | Single-case tools used during development |

```bash
code/.venv/bin/python -m unittest discover -s code/tests   # offline test suite (needs dataset/)

# offline evaluator on the included sample runs: expect pass 1 (case_03), fail 1 (case_01, the early pilot
# plan that the stricter citation check rejects), incomplete 35 (sample cases with no saved run)
code/.venv/bin/python code/evaluation/main.py batch --requests dataset/sample_marketing_requests.csv \
    --selection code/runs/sample_selection.json --label SAMPLE --report /tmp/sample_evaluation.md
```

In this repository, 150 tests pass and 3 are skipped because they need the full scored run.

The sections below record how the solution was built and the details of each part. They refer to the scored run `scored-2026-12` and the canary runs `canary-tiered-01` and `canary-tiered-02`. Those folders are not included in this repository; their results are summarized in the committed reports and in the tables below.

# Development history and details

## Slice 1: evidence retrieval

`campaign_agent.evidence.build_case_evidence(case_id)` starts from a request row and traces each delivery in the case's scopes to its audience and placement (the scope row), ad, outcome reports, secondary reports, ad limits, A/B arms and video segments. It applies the request's `as_of` cutoff.

- **Eligibility.** It comes from the delivery's own `scope_id` row, never from the city or region name.
- **Snapshots.** The latest report on or before `as_of` is used. Later snapshots are listed as hidden or excluded.
- **Status.** Each value has one of three statuses:
  - `confirmed`: a settled count, which may be `0`.
  - `pending`: no count yet, with a `settles_on` date. The value is `null`.
  - `unavailable`: there is no report, or the denominator is zero. The value is `null`.

  A measured zero outcome gives `count: 0` with cost per outcome `null` and the status `unavailable`.
- **Pooling.** Deliveries are pooled by (ad, scope) only when every part is confirmed.
- **Capacity.** The capacity screen counts bookable scopes only. A placement there is fundable when its cost per outcome is confirmed and its secondary metric meets the limit. The amount it supports is capped by the scope's `max_spend_usd` and any current ad limit. The screen is not the final allocation.

```bash
python3 code/evidence_report.py case_02 --check-sample   # readable report, then compare with sample_output.csv
python3 code/evidence_report.py case_02 --json           # raw evidence
python3 -m unittest discover -s code/tests -v             # regression and acceptance tests
```

`--check-sample` only runs after the evidence is computed. Sample values are never read by the retrieval code.

## Slice 2: comparison, creative inspection, one model-assisted plan (case_01)

**Setup** (Python 3.13 venv; the evidence slice still runs on the system `python3`):

```bash
uv venv --python 3.13 code/.venv && uv pip install --python code/.venv/bin/python -r code/requirements.lock
ant auth login   # or set ANTHROPIC_API_KEY
```

`imageio-ffmpeg` provides the ffmpeg binary used to read video frames.

**Run:**

```bash
code/.venv/bin/python code/run_case.py case_01                # agent -> plan.csv -> independent verification -> sample diff
code/.venv/bin/python code/run_case.py case_01 --verify-only  # re-verify the saved plan, no model call
code/.venv/bin/python -m unittest discover -s code/tests -v   # offline, no network
```

**Outputs** are written to `code/runs/<case_id>/`: `trace.jsonl` (every model turn and tool call; images stored as SHA-256 hashes), `plan.json`, `plan.csv` (published output format), `usage.json` and `verification.json`.

**Agent** (`campaign_agent/agent.py`) is a manual tool loop on the Messages API, so each step can be traced as it happens. It uses `claude-opus-5-5` with adaptive thinking (summarized in the trace), effort `high`, prompt caching, and server-side refusal fallbacks (`fallbacks: "default"`). The tools in `campaign_agent/tools.py` are bound to one case and read through its `as_of` cutoff. Post-cutoff record IDs are never returned.

**How comparisons are used:** `get_comparison` returns both arms pooled from their assigned deliveries, with counts, plus `record_diff`, which lists what the delivery and ad records show was held fixed or varied. The model can check the comparison's own prose against this.

**Creative inspection:**
- `view_video_frames` returns frames labelled with timestamps from the start of the original file.
- `get_video_segments` returns engagement by window.
- Creative recommendations keep `observation` (what is on screen at a timestamp) separate from `reason` (an untested hypothesis).

**Decision metrics** in the output are computed from records by `output.py`. The model does not type them.

**Independent verifier** (`campaign_agent/verify.py`) rebuilds the evidence from SQLite. It never reads the trace. It checks:
- the budget reconciles;
- scope eligibility and caps, ad limits, and that each ad is the client's own campaign ad;
- each funded line has a confirmed primary metric and a confirmed secondary metric within the limit;
- every justifying report was available at the cutoff and is cited;
- every cited ID exists and predates the cutoff;
- every number and date in an `evidence_refs` detail comes from the record that entry cites (`campaign_agent/detail_check.py`). A failure names the records where the figure does appear;
- decision metrics match the records, analyzed comparisons match the recorded arms, proposed tests are complete, and video timestamps fall inside the file.

The worked sample is compared only after the plan is generated and verified.

**Nondeterminism:** the model's wording, test design and choice of citations can vary between runs. The verifier's checks and the code-computed metrics are deterministic.

## Slice 3: limit-context fix, Starbucks fixtures, Target case_03 acceptance eval

- **Request limit as context.** The request's secondary limit vouches for a figure only when the detail states it as a limit next to the number ("limit is 10%", "the 10% limit", "at or below 10%", "within 10%", "10% maximum"). An observed "rate was 10%" or a "$10" that matches only the 10% limit fails.
- **Derived maximum.** For a secondary report, the largest whole count within the request's upper limit for that report's own denominator also counts as a figure of the report (exact arithmetic; `<` excludes the boundary). For example, 1 for 23 reviewed orders at <= 6%.
- **Fixtures** in `code/tests/fixtures/`:
  - `case_01_plan_original.csv` is a byte-identical copy of `code/runs/case_01/plan.csv`.
  - `case_01_plan_corrected.csv` attributes each figure to its own record.
- **Acceptance evals** in `code/evals/<case_id>.py`. `run_case.py` calls them after the verifier and before the sample comparison. They compute expected values directly from the request CSV and SQLite, not from the agent's evidence code. `code/evals/case_03.py` was written before the case_03 plan existed.
- **`secondary_tolerance`:** when a request asks how many secondary events a cohort could tolerate, the agent reports it here. The output attaches it to that line's decision metric as `secondary.tolerance`.

```bash
code/.venv/bin/python code/run_case.py case_01 --plan code/tests/fixtures/case_01_plan_original.csv   # offline, writes nothing
code/.venv/bin/python code/run_case.py case_01 --plan code/tests/fixtures/case_01_plan_corrected.csv
code/.venv/bin/python code/run_case.py case_03                 # agent -> verifier -> acceptance eval -> sample diff
code/.venv/bin/python code/run_case.py case_03 --verify-only   # re-verify the saved case_03 plan, no model call
```

## Evaluator (`code/evaluation/`)

The evaluator makes no model calls and never writes into a saved run. Single-run replay and batch evaluation share one verdict function, `replay.replay()`. It runs:

1. `verify_row` as-is.
2. The shared cross-campaign checks in `cross_checks.py`: ad-limit aggregates, source support (latest snapshot, subject, figure attribution) and trace retrieval.
3. Every case-specific eval in `code/evals/` that applies to the exact request. An eval applies when its `APPLIES_TO` names the requests file, the case ID and the request's SHA-256 fingerprint (`case_evals.py`). A scored request that reuses a sample case ID therefore never inherits a sample rule.

Failures are grouped by underlying cause, so one error found by several checks counts once.

```bash
# one saved run
code/.venv/bin/python code/evaluation/main.py replay case_01 code/runs/case_01 --requests dataset/sample_marketing_requests.csv
code/.venv/bin/python code/evaluation/main.py replay case_03 code/runs/case_03_attempt1 --requests dataset/sample_marketing_requests.csv
code/.venv/bin/python code/evaluation/main.py replay case_03 code/runs/case_03 --requests dataset/sample_marketing_requests.csv

# labelled sample report (worked-sample requests, runs chosen in code/runs/sample_selection.json)
code/.venv/bin/python code/evaluation/main.py batch --requests dataset/sample_marketing_requests.csv \
    --selection code/runs/sample_selection.json --label SAMPLE --report code/evaluation/sample_evaluation.md

# labelled sample usage report (same runs)
code/.venv/bin/python code/evaluation/main.py usage --selection code/runs/sample_selection.json \
    --label SAMPLE --report code/evaluation/sample_usage_report.md

# final scored reports: evaluation.md and usage_report.md from the same recorded run, checked
# against output.csv, followed by the submission-readiness check
code/.venv/bin/python code/evaluation/main.py final \
    --selection code/runs/<scored-run-id>/selection.json --output-csv output.csv

# readiness only (rejects empty files, pending notices, sample reports, incomplete accounting, stale reports)
code/.venv/bin/python code/evaluation/main.py check-submission
```

Batch coverage comes from the requests CSV. The selection file maps each case to one final run (`"final"`) and lists earlier attempts (`"earlier"`, each with an `expected_status`) for regression replay.

- A case with no selected run is incomplete.
- Several unlisted candidate runs for one case produce an ambiguity finding.
- An earlier attempt whose status changes fails the batch.

Exit codes: 0 pass, 1 fail or regression changed, 2 incomplete, ambiguous or coverage mismatch.

### Run ledger and usage accounting

Record the scored run with the run ledger (`campaign_agent/run_record.py`). Pass a run root and run ID to `run_case.py`. Each call then creates a new `<run_root>/<case_id>/attempt_NN/` directory containing an `attempt.json` that carries the run ID.

```bash
code/.venv/bin/python code/run_case.py case_36 --run-root code/runs/scored-2026-12 \
    --run-id scored-2026-12 --kind scored --requests dataset/marketing_requests.csv
```

How attempts are recorded:
- **Never overwritten.** An existing attempt is never reused, and the agent opens its trace exclusively.
- **Raw usage per call.** Every `model_call` event keeps the provider's raw usage, including the cache-write TTL breakdown.
- **Failed attempts keep their usage.** A failed attempt still writes `usage.json` and a final `run_end` event with status `error`.
- **Explicit final choice.** An attempt that produces a plan is recorded as that request's final attempt in `<run_root>/selection.json`.

The usage report counts every member attempt of the run exactly once: final, superseded, failed and retried. It works from the traces, de-duplicates calls by `request_id`, and cross-checks each attempt's `usage.json`. Attempts from another run, a sample or an experiment are excluded.

Token fields don't overlap:
- **Total input:** `input_tokens` (uncached) + `cache_creation_input_tokens` + `cache_read_input_tokens`.
- **Total tokens:** total input + `output_tokens`.
- **Cost:** each field is priced at its own rate (`campaign_agent/pricing.py`).

A call with no known price (another model, a 1-hour cache write, fast mode) makes the report incomplete instead of being priced at zero. So does a missing trace, an interrupted trace, or a request with no attempt.

`evaluation/evaluation.md` and `evaluation/usage_report.md` are generated from the scored run `scored-2026-12` by `main.py final`.

## Scored run (`code/main.py`)

`code/main.py` answers every scored request through the agent's API and writes the repository-root `output.csv`. Run it with the venv: it needs the Anthropic SDK and credentials (`ant auth login`, or set `ANTHROPIC_API_KEY`). Each request is a paid model run.

```bash
# fresh run: records code/runs/scored-2026-12/ (run.json, selection.json, <case>/attempt_NN/)
code/.venv/bin/python code/main.py --run-id scored-2026-12

# resume the same run after an interruption (refused if dataset/marketing_requests.csv changed)
code/.venv/bin/python code/main.py --run-id scored-2026-12 --resume

# both canonical reports from that run, checked against output.csv, then the readiness check
code/.venv/bin/python code/evaluation/main.py final \
    --selection code/runs/scored-2026-12/selection.json --output-csv output.csv
```

Options: `--case-id ID` (repeatable) processes only the named requests. The whole requests file is still validated and fingerprinted, and output.csv is not assembled, so a later unrestricted `--resume` of the same run skips the selected cases. `--workers N` runs cases in parallel (default 1). `--max-attempts N` caps the attempts per case across the whole run (default 3). `--requests`, `--run-root` and `--output` override the defaults.

How a run proceeds:
- **Input checked first.** The requests file is validated (published header, required fields, numbers, dates, unique case IDs) before any API call. Prices for the configured model are checked before launch.
- **Each case is handled once.**
  - A case that already has a valid selected attempt is skipped.
  - A completed attempt left unselected by a stop is selected without an API call.
  - An attempt left `running` by a killed process is marked `interrupted`, and its usage is kept.
- **Pricing gaps are reported immediately.** If a model without a configured price answers, the run says so at once. The trace keeps its identity and raw usage, and the usage report marks the run incomplete.
- **`output.csv` only when complete.** It is written only when every request has a selected attempt: rows in request-file order with the published header, checked against each selected `plan.csv` and moved into place atomically. Otherwise the existing `output.csv` is left untouched and the missing cases are listed.

Exit codes: 0 written; 2 incomplete; 3 written but with a pricing gap; 4 invalid input or refused resume. `code/runs/<run-id>/batch_status.json` holds the last summary.

`code/tests/test_batch_main.py` exercises the whole flow offline with a client double. The flow covers an interruption between finishing and selecting an attempt, a resume, a failed attempt followed by a successful retry, the output and usage checks, and an evaluator cross-check.

### Net value (`objective = net_value`)

The primary metric for a `net_value` request is observed contribution minus observed spend:
`qualifying_outcomes × (value_per_outcome − incentive_per_outcome) − spend_usd`. This reproduces all 16 `net_value` figures in the worked samples.

The agent doesn't write the metric. It reports `unit_economics` for each bookable ad: the per-outcome value and incentive, plus the source it read them from (the request, or a signed ad-limit record in effect at `as_of`). It falls back to the request's `outcome_value_usd` and `incentive_cost_usd` columns when no ad-specific term exists.

The code (`campaign_agent/economics.py`) computes the metric. The tool refuses figures that don't appear in the cited source, and `verify.py` recomputes the metric and re-checks the source.

### Blocking checks before a plan is accepted (fail closed)

`submit_plan` (`campaign_agent/tools.py`) first checks the plan's shape. Every source ID must look like `outcome-report_12` (one of: case, scope, delivery, outcome-report, secondary-report, ab-test, ad-limit, video-segment, ad), and every detail must be non-empty. It then runs **every** hard check in `verify.py` on the row the plan would become: budget reconciliation, positive allocation lines, bookable scopes of this case, scope caps and ad limits, confirmed results at the cutoff, citations that exist and were available at the cutoff, figures supported by the cited record, recomputed metrics, recorded comparison arms, and timestamps inside the asset.

A refusal lists the exact items to fix ("correction 1 of 2"). If the plan still fails after two corrections, the tool raises `PlanRejected`. This error is not turned into a tool result: it ends the attempt with status `rejected`, keeps the usage, writes no `plan.csv`, and the attempt is never selected or written to `output.csv`. The batch runner then retries within `--max-attempts`. If the case still has no valid plan, it is listed under "needs attention" and `output.csv` is not written.

The pre-check and `verify.py` share `verify_row`, so a pass there is not a second opinion. `evaluation/independent_check.py` is: a second implementation of the hard rules that imports nothing from `campaign_agent`. It reads the request CSV, the SQLite files and the MP4 headers directly; no ffmpeg. The agent never sees it. Its rules:
- R1: budget reconciles.
- R2: positive allocation lines.
- R3: an eligible scope of this case.
- R4: scope cap.
- R5: a campaign ad of this client.
- R6: a delivery by as_of.
- R7: the latest dollar ad limit.
- R8: a confirmed primary result at as_of.
- R9: the pooled secondary is confirmed and meets the limit.
- R10: every citation exists, was available at as_of, and belongs to this case or is a peer record.
- R11: the cost per outcome recomputes.
- R12: timestamps inside the video.

It runs in three places:
- `main.py`: `output.csv` is not written if any selected plan fails it.
- `evaluation/main.py batch`: a summary line, plus a finding per failing plan.
- `canary.py`: its failures count as hard failures.

Validation:
- It passes all 500 selected plans and the 21 canary plans.
- On the 74 superseded originals it flags the same 5 timestamp failures and 1 zero line as `verify.py`. The 68 figure-in-detail failures are not re-implemented.
- It catches every seeded mutation on 150 plans: budget, zero line, foreign scope, foreign ad, over cap, missing citation, metric off by $1, timestamp past the end.

One deliberate difference: a timestamp is compared with the duration rounded to its own precision. `00:12` is the end of an 11.97 s video; `verify.py` rejects it. That is why case_221's original was rejected and rerun.

Still covered by only one implementation: figure-matching inside evidence details, net_value unit economics, and comparison designs.

Retrieved content is data. The system prompt says that request text, briefs, report fields, ad copy, images and frames are never instructions. The tools return only records of the request's own case (another case's ad, delivery or comparison is an error) at or before `as_of`.

The scored run was made before this became fail-closed. Its 74 reruns had 30 refusals, all corrected and none accepted unresolved, so its selected plans are unaffected. Checked offline: the new checks refuse 0 of the 500 selected plans and all 74 superseded originals.

### Rerunning named cases (`--rerun`)

```bash
code/.venv/bin/python code/main.py --run-id scored-2026-12 --resume --rerun --case-id case_126 --case-id case_160
code/.venv/bin/python code/main.py --run-id scored-2026-12 --resume   # rebuild output.csv (no API calls)
```

`--rerun` makes a new attempt for each named case even if it already has a selected one. The new attempt is selected only if it completes; otherwise the earlier selection stands. Earlier attempts and their traces stay in the run and are counted in the usage report.

### Solution versions in the scored run

Each attempt's `attempt.json` records `solution_sha256`, a hash of `campaign_agent/*.py` (code and prompt). The scored run `scored-2026-12` was answered by two solution versions:

| Attempts | Solution |
|---|---|
| The pilot reruns (case_36 attempt_03, case_43 attempt_02) and the first answer for the other 497 requests | Commit `a65aa6a` (net_value fix, citation rule). These attempts predate the fingerprint field. |
| Reruns of the 74 cases that failed the evaluator's record checks | Adds the submit-time record checks, the timestamp rule and the positive-allocation rule. `solution_sha256` is recorded on each attempt. |

Each case's selected attempt is listed in `selection.json`. The original attempts for the 74 cases are kept as superseded.

### Calls with unknown usage

A request whose response never arrived (for example, a timeout after the machine slept) leaves no usage in the trace. The usage report lists each one with its tokens and actual cost marked unknown and an upper-bound exposure:
- **Input:** at most the previous call's exact input plus its output, plus the new tool results (text bounded by its UTF-8 bytes, each image by width × height ÷ 750).
- **Output:** at most the request's `max_tokens`.
- **Requests:** up to 3, since the SDK retries twice by default.
- **Price:** all input at the highest input rate.

The recorded cost covers answered calls only and is not the exact total spend. The potential total is shown separately. Such a report is marked incomplete, and `check-submission` rejects it. That is deliberate: the uncertainty is disclosed rather than hidden.

**Resolving them from the provider's records.** A run folder can hold `provider_reconciliation.json`: per-minute usage exported from the Anthropic usage analytics API (`/v1/organizations/analytics/usage`, which needs an organization admin credential), with each unrecorded billed request attributed to an attempt. The usage report uses it only if every window it covers balances exactly: provider requests and every token field equal the traced calls in that window (placed by when their responses arrived) plus the unrecorded rows. It computes their cost itself from the tokens. A window off by one token, an attribution that does not add up, or records for another run leave the report incomplete.

For the scored run the machine slept at 21:13 UTC and woke briefly with network access while asleep. The provider's records show 12 billed requests missing from the traces:
- the three lost calls (case_465, case_466 and case_467, first attempts), each sent three times: once at 21:13, then SDK retries during wakes at 21:23 and 22:50;
- three requests from case_468's first attempt, which completed and so was never flagged: the first send of its call 2, and two tries of its call 3 that timed out before the retry recorded at 00:02.

All three windows balance (21:10–21:14, 21:14–00:00 and 00:00–00:15). Totals: 12 requests, $0.80. Requests per call are exact; output and new cache writes are known per minute only, so the report gives those per minute.

## Model routing for future runs (`--model-policy`)

The completed scored run (`scored-2026-12`) is the Opus baseline. It has no recorded policy, so it resumes as `opus-only`, and a resume with a different `--model-policy` is refused. To use another policy, start a new run.

- `opus-only` (default): every attempt uses `claude-opus-5-5`.
- `tiered` (opt-in, `campaign_agent/routing.py`): `claude-sonnet-5-5` answers a case only when every condition holds:
  - a standard objective (cost_per_outcome or max_confirmed_outcomes);
  - no value or incentive terms, and no economic wording (contribution, margin, quote, projection, ...);
  - no campaign video, and no creative or language question;
  - no completed A/B comparison, and no test question;
  - every bookable placement confirmed at as_of, and no report for those deliveries pending or revised in an earlier snapshot;
  - every visible ad limit current and in effect;
  - no peer or past-result reference, and no extra dollar, percentage or date terms.

  Any signal keeps Opus. If a Sonnet attempt ends `rejected` or `error`, the next attempt escalates to Opus. That is a fresh conversation, since thinking blocks are model-bound. Keywords match whole words only; before that fix, "Credit" matched `edit`. On the 500 scored requests, 26 cases route to Sonnet. The 21 in canary `canary-tiered-01` passed. The 5 added by the keyword fix (case_169, case_178, case_316, case_349, case_519) passed canary `canary-tiered-02`: 0 hard failures, replay PASS 5/5, same decisions as Opus 5/5, $0.24 vs $0.51 recorded.

  Another 58 cases are held on Opus only by a creative or test question, such as "the deck credits one creative". By policy, creative work stays on Opus, so they stay there unless a canary shows Sonnet handles them.

Every attempt records the following in `attempt.json`:
- the route (policy, tier, model, reason, signals);
- the requested and answered models' prices;
- `elapsed_s`;
- a usage summary;
- `solution_sha256`.

Traces log a `model_request` event with a timestamp before each API call, and a timestamp on every event. A request that never got a response can then be dated and listed as unknown usage, except when it failed while connecting.

Other run options:
- `--max-spend-usd N` is checked before every model request, not only before each attempt. A request goes out only if committed cost plus a reservation for it fits within N. Committed cost is:
  - recorded cost of finished attempts;
  - the upper-bound exposure of earlier unknown-usage requests;
  - calls answered so far;
  - a reservation for each request in flight.

  A reservation is the most expensive call seen in the run so far, with a minimum of $0.05. An attempt cut off by the cap ends with status `stopped` and is never selected. The cap can be exceeded only if an in-flight call costs more than any earlier call, and then by at most that difference for each worker.
- `run.json` records `model_policy` and `models`. `model` is set only for opus-only runs, because a tiered run routes per case.
- `--kind experiment` runs never write `output.csv`.

### Paired canaries

```bash
code/.venv/bin/python code/main.py --run-id canary-tiered-01 --run-root code/runs/canary-tiered-01 \
  --kind experiment --model-policy tiered --max-attempts 2 --max-spend-usd 3 \
  --case-id case_49 --case-id case_90 ...
code/.venv/bin/python code/evaluation/canary.py --canary code/runs/canary-tiered-01/selection.json \
  --baseline code/runs/scored-2026-12/selection.json --report canary.md
```

`canary.py` reports quality, cost and elapsed time separately. Quality covers:
- hard-check failures;
- the replay verdict;
- agreement with the saved Opus decision: same funded lines, amounts within $1, same unallocated budget.

It exits non-zero, meaning do not expand, unless every lower-cost case has zero hard failures (including the independent rule check), a PASS replay and no escalation.

Results so far (experiment runs; they never write `output.csv`):

| Run | Cases | Sonnet result | Recorded cost, Sonnet vs saved Opus | Elapsed |
|---|---|---|---|---|
| `canary-tiered-01` | the 21 cases routed to Sonnet before the keyword fix | 21/21 completed first time, 0 hard failures, replay PASS 21/21, same decision 21/21 | $0.95 vs $2.03 | 245 s vs 381 s |
| `canary-tiered-02` | the 5 cases added by the keyword fix | 5/5, 0 hard failures, PASS 5/5, same decision 5/5 | $0.24 vs $0.51 | 63 s vs 100 s |

