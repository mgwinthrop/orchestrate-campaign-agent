# Campaign allocation agent

My solution to **"Are the Campaigns Working?"**, the December 2026 HackerRank Orchestrate challenge. For each of 500 client requests, an agent decides how to spend the client's remaining ad budget: which ads to fund, in which markets and audiences, and how much. It may also recommend a creative change or an A/B test. A separate evaluator then grades every plan against the raw records, without calling a model.

## Result

- **Final result: ranked #460 of 4,448 participants (top 11%), with a score of 71.3 / 100.** The winning score was 88.1.

  | Part | Score |
  |---|---|
  | Output CSV (the 500 plans) | 23.3 / 30 |
  | Code zip | 24.3 / 30 |
  | AI interview | 14.7 / 30 |
  | Chat transcript | 9.0 / 10 |

- **500 plans**, one for every scored request. Every plan passed the evaluator: 500 pass, 0 fail, 0 incomplete. The independent rule check ran 12,141 rule results across those plans, and no plan failed it. See [`code/evaluation/evaluation.md`](code/evaluation/evaluation.md).
- **Model cost:** $63.97 at list prices for the full run, about $0.128 per request. That covers 2,050 billed model requests on `claude-opus-5-5`, across 580 attempts: 500 final ones and 80 that were superseded or failed. See [`code/evaluation/usage_report.md`](code/evaluation/usage_report.md).

The evaluator's verdicts show that the plans follow the challenge's hard rules. The official Output CSV score was 23.3 / 30, so passing every rule check here did not mean full marks from the official scoring.

## Architecture

```
request row ──► evidence retrieval ──► agent loop (Claude + case-bound tools) ──► submit_plan
                 (as_of cutoff, SQLite)        │                                     │
                                               ▼                                     ▼
                                        trace.jsonl                       blocking checks (verify.py)
                                                                           pass ─► plan.csv ─► output.csv
                                                                           fail ─► corrections, then retry
                         offline evaluator ◄── saved runs + dataset (no model calls)
```

### Evidence retrieval

`campaign_agent/evidence.py` starts from a request and follows each record through the dataset. The case's scopes lead to their deliveries. Each delivery leads to its ad, outcome reports, secondary reports, ad limits, A/B arms and video segments. The retrieval step is plain Python; no model is involved.

- **Cutoff.** Only records reported on or before the request's `as_of` date are visible. When a report has several snapshots, the latest one before the cutoff is used.
- **Status.** Every value is labelled `confirmed`, `pending` (not settled yet, reported as `null`, never `0`) or `unavailable`.
- **Case-bound tools.** The model works through tools that are bound to one case and apply the same cutoff. They can't return a record ID from after the cutoff. One tool returns a completed comparison's two arms, plus a `record_diff` that shows what actually varied between them. That lets the model credit a creative element only when the test isolated it.
- **Media.** Video tools return frames labelled with timestamps measured from the start of the original file. They also return engagement for each video segment.

### Guardrails

- **Code computes the numbers.** The model chooses the plan, but decision metrics are computed from the records by `output.py`.
- **Plans that fail are rejected, not accepted.** `submit_plan` runs every hard check before accepting a plan:
  - the budget reconciles;
  - every funded scope is eligible and within its spend cap and ad limits;
  - every funded line has confirmed primary and secondary results that meet the limit at the cutoff;
  - every citation exists and is from before the cutoff;
  - every figure quoted in a citation appears in the record it cites.

  When a check fails, the model is told exactly what to fix. After two failed corrections the attempt is rejected and retried. `output.csv` is written only when every case has a plan that passed.
- **Batch runner** (`main.py`). It keeps a resumable run ledger, caps attempts per case, routes each case to a model, and enforces a spend cap that is checked before every model request.

### Evaluation

`evaluation/main.py` replays every selected plan offline and gives one verdict per case. It layers four kinds of check:

1. **The verifier** (`verify.py`). It rebuilds the evidence from SQLite and never reads the agent's trace.
2. **Checks across campaigns.** These cover ad-limit totals, whether a cited figure is the latest snapshot and the right subject, and whether the trace actually retrieved what the plan cites.
3. **A case-specific eval** for a worked example. It was written before the agent's plan existed.
4. **An independent rule check** (`independent_check.py`). It re-implements 12 hard rules without importing any agent code, so a bug in the agent can't hide in its own checker.

The usage report counts every attempt once and prices each token type at its own rate. Twelve requests were billed but their responses never reached the agent, because the machine slept during the run. They are reconciled against the provider's usage records instead of being counted as zero.

### Model-cost trade-offs

- **Opus for the submitted run.** Every case used `claude-opus-5-5` with high effort and adaptive thinking. Prompt caching kept uncached input to about 5,000 of 15.8M input tokens, so most input was billed at cache rates.
- **Retries cost money, but bad plans never ship.** Strict checks meant 80 extra attempts on top of the 500 final ones.
- **Optional cheaper routing** (`--model-policy tiered`, for future runs). Only cases with no risk signals go to `claude-sonnet-5-5`. A risk signal is anything such as a creative or test question, video, a completed comparison, pending or revised reports, or economic terms. Anything doubtful stays on Opus, and a Sonnet attempt that fails moves up to Opus. On the scored requests, 26 cases qualify. In paired canary runs, those cases made the same decisions as Opus with no hard failures, for less than half the cost ($1.19 against $2.54).
- **Not deterministic.** A fresh run won't reproduce `output.csv` byte for byte, because the model's wording and some judgement calls vary. The evidence, the computed metrics and every check are deterministic.

## Quick start

```bash
# 1. the challenge dataset (not included here; see "What's not in this repo")
git clone --depth 1 https://github.com/interviewstreet/hackerrank-orchestrate-december26.git /tmp/orchestrate-upstream
cp -R /tmp/orchestrate-upstream/dataset ./dataset

# 2. Python 3.13 environment
uv venv --python 3.13 code/.venv
uv pip install --python code/.venv/bin/python -r code/requirements.lock

# 3. offline checks: no network, no model calls
code/.venv/bin/python -m unittest discover -s code/tests     # 150 pass, 3 skipped (need the full scored run)
python3 code/evidence_report.py case_02 --check-sample       # one case's evidence, compared with the worked answer

# 4. a full paid run (about 1 hour and $64 with 4 workers); needs `ant auth login` or ANTHROPIC_API_KEY
code/.venv/bin/python code/main.py --run-id my-run --workers 4
code/.venv/bin/python code/evaluation/main.py final --selection code/runs/my-run/selection.json --output-csv output.csv
```

[`code/README.md`](code/README.md) has the full setup and run options, how comparison results are used, every blocking check, and the history of how the solution was built.

## Layout

| Path | What it is |
|---|---|
| `code/main.py` | Batch entry point: run ledger, retries, routing, spend cap, `output.csv` |
| `code/campaign_agent/` | Evidence retrieval, tools, agent loop and prompts, output writer, verifier, routing, pricing |
| `code/evaluation/` | Evaluator, independent rule check, usage report, canary comparison, and the submitted reports |
| `code/evals/` | Case-specific acceptance eval |
| `code/tests/` | Offline test suite |
| `code/runs/` | Saved runs of two worked-sample cases, used by the tests |

## What's not in this repo

- **The challenge dataset and problem statement.** These belong to HackerRank and are not redistributed here. Get them from [interviewstreet/hackerrank-orchestrate-december26](https://github.com/interviewstreet/hackerrank-orchestrate-december26). The supplied performance figures are synthetic.
- **The full scored and canary runs.** Their traces contain every prompt, model output and usage record. The reports generated from them are included.
- **Submission artifacts and development transcripts**, such as `output.csv`, the submission zips and coding-session logs.
- **Credentials.** The code reads `ANTHROPIC_API_KEY` or an `ant auth login` session from the environment.

## License

The code and documentation in this repository are released under the [MIT License](LICENSE). This does not cover the challenge dataset or problem statement, which belong to HackerRank and are not included here.
