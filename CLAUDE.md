# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

HackerRank Orchestrate (December 2026) challenge: "Are the Campaigns Working?" Build an **agent** that recommends how to allocate each client's remaining ad budget (which ad variants, which scopes, how much), plus an **evaluator** that grades the agent's full run. The challenge materials (`problem_statement.md`, `dataset/` including `dataset/output_json.md`, `AGENTS.md`, `SUBMISSION.md`) live in HackerRank's repository, https://github.com/interviewstreet/hackerrank-orchestrate-december26, and are not copied here. Put its `dataset/` at this repo's root (git-ignored) before running anything.

## Status and commands

The solution is complete. It was submitted to the December 2026 challenge on 2026-12-13 and finished #460 of 4,448 with 71.3/100 (output CSV 23.3/30, code zip 24.3/30, AI interview 14.7/30, chat transcript 9.0/10). `README.md` gives the overview, and `code/README.md` is the authoritative solution guide: setup, the reproduce command, cost, nondeterminism, and the slice-by-slice development history.

- `code/main.py`: batch agent entry point (run ledger, retries, `--resume`, model routing, spend cap). It writes `./output.csv` only after every case has a valid selected plan.
- `code/campaign_agent/`: evidence retrieval with the `as_of` cutoff (`evidence.py`), case-bound tools (`tools.py`), the Messages API tool loop and system prompt (`agent.py`), code-computed output (`output.py`), and the independent verifier (`verify.py`, `detail_check.py`).
- `code/evaluation/`: offline evaluator (`main.py final`), cross-campaign checks, the independent rule check that shares no agent code, and the report generators. `evaluation.md` and `usage_report.md` are the real reports for the scored run.
- `code/runs/`: only the worked-sample runs (`case_01`, `case_03`, `case_03_attempt1`, `sample_selection.json`) are tracked. The scored run `scored-2026-12` and the canary runs are not in this repository, and `.gitignore` keeps other run folders out.

Python 3.13 with a venv at `code/.venv`. Dependencies are in `code/requirements.txt` (direct) and `code/requirements.lock` (exact). Model calls use `ant auth login` or `ANTHROPIC_API_KEY`.

```bash
code/.venv/bin/python -m unittest discover -s code/tests                      # offline tests, no network
python3 code/evidence_report.py case_02 --check-sample                         # one case's evidence, free
code/.venv/bin/python code/main.py --run-id <run-id> --resume                  # rebuild output.csv from a finished run, no model calls
code/.venv/bin/python code/main.py --run-id <new-id> --workers 4               # fresh paid run (~1 h, ~$64 on claude-opus-5-5)
code/.venv/bin/python code/evaluation/main.py final --selection code/runs/<run-id>/selection.json --output-csv output.csv
```

Develop and validate against `dataset/sample_marketing_requests.csv` (37 cases) and diff with `dataset/sample_output.csv` (worked answers by `case_id`). The scored run is `dataset/marketing_requests.csv` (500 cases, `case_id` like `case_36`). The sample and scored case IDs don't overlap.

## Data model (how the files join)

- Request row (`marketing_requests.csv`): `case_id, campaign_id, question, as_of, decision_deadline, budget_usd, objective, success_event, outcome_value_usd, incentive_cost_usd, secondary_metric, secondary_operator, secondary_limit_pct`. The free-text `question` often carries extra constraints, such as test prices, contribution terms, outcome definitions, and "use available room in each market" notes. These must be parsed.
- `campaign_id` → `dataset/campaign_briefs/<brand>.md`. The file name is the brand slug, and the `campaign_id` is inside the file. Briefs give the goal, qualifying outcome, total budget, testing allowance, and deadline.
- `case_id` → `case_scopes.sqlite` (scopes with `eligible` and `max_spend_usd`). Peer scopes have a NULL `case_id`, `eligible`, and `max_spend_usd`.
- `scope_id` → `delivery_report.sqlite` (`delivery_id`, `ad_id`, date, impressions, clicks, spend).
- `ad_id` → `ads.sqlite` (copy, CTA, `media_path` under `dataset/media/`, `ad_source` = `campaign` | `peer`).
- `delivery_id` → `outcome_reports.sqlite` (funnel/outcome counts by event), `secondary_reports.sqlite` (numerator/denominator/window), `video_segment_metrics.sqlite` (ms-based segments), `ab_tests.sqlite` (comparison_id → arm_id → delivery_id, changed_element, held_fixed).
- `ad_limits.sqlite`: per (scope, ad) `max_spend_usd` or `remaining_capacity`, with `effective_on`.

## Rules that drive correctness

- **`as_of` cutoff.** Only use records with `reported_on <= as_of` (and limits with `effective_on` applicable by then). Reports have multiple snapshots per delivery and event. A NULL count/numerator with `settles_on` means **pending**, so report `null`, never `0`. Pick the latest snapshot at or before the cutoff.
- Metric `status` values are `confirmed`, `pending`, `unavailable` (missing or zero denominator), `partial_window`, and `projected`. `meets_limit` is `true`, `false`, or `null`.
- Fund only `eligible=1` client scopes. Respect the scope `max_spend_usd` and ad limits. Allocations plus `unallocated_budget_usd` must equal `budget_usd`. Leave unsupported spend unallocated. Proposed test costs do **not** reduce `unallocated_budget_usd`. Report them inside `comparisons_json` (`estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` only when the request gives a result date; include delivery plus reporting time).
- Check the outcome event and audience definitions against the request (for example, eligible audience only, or qualifying units net of returns). The worked samples show high-volume lines rejected for coming from ineligible audiences.
- Credit a specific creative element only when the A/B test isolates it. For language tests, check both the copy language and the audience language setting. Use peer ads as benchmarks only when goal, audience, and window are comparable.
- Cite source IDs (`case_xx`, `scope_xx`, `delivery_xx`, `outcome-report_xx`, `secondary-report_xx`, `ab-test_xx`, `ad-limit_xx`, `video-segment_xx`) in `evidence_refs_json`. Cite video timestamps as `MM:SS–MM:SS` from the original video start.

## Output contract (`./output.csv`)

The header must match exactly:
`case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale`

Write exactly 500 rows, UTF-8, LF line endings, compact single-line JSON arrays of objects (`[]` when empty). Never hand-edit or post-process `output.csv`. Fix the generator and rerun it.

## Evaluator and reporting deliverables

- `evaluation/evaluation.md`: one verdict per scored `case_id`, covering evidence retrieval, reasoning, and the decision.
- `evaluation/usage_report.md`: providers and models, call counts, input and output tokens, totals, per-request averages, and estimated cost for the final full run.
- A solution README (setup, one reproduce command, how comparisons are used, nondeterminism), prompts, and dependency manifests. Never commit API keys, `.env` files, or full run traces.
