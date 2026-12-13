"""Run the planning agent on one case, then verify the plan independently.

    code/.venv/bin/python code/run_case.py case_01                 # agent + verify + sample check
    code/.venv/bin/python code/run_case.py case_01 --verify-only   # re-verify the saved plan, no model call
    code/.venv/bin/python code/run_case.py case_01 --verify-only --run-dir /tmp/copy --write-verification

--verify-only reads the run directory and prints. It writes verification.json only with
--write-verification, so saved runs are not modified by re-checking them.

Writes code/runs/<case_id>/{trace.jsonl, plan.json, plan.csv, usage.json, verification.json}.
That directory is never overwritten: if it already holds a trace, the run stops.

For a recorded run (the scored run), give a run root and run ID. Each call then makes a new
attempt directory in the run ledger (campaign_agent/run_record.py). Usage is kept even when
the attempt fails, and an attempt that produces a plan is recorded as the request's final
attempt in selection.json:

    code/.venv/bin/python code/run_case.py case_36 --run-root code/runs/scored-2026-12 \
        --run-id scored-2026-12 --kind scored --requests dataset/marketing_requests.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

from campaign_agent.output import plan_to_row, read_rows, write_rows  # noqa: E402
from campaign_agent.verify import compare_with_sample, verify_row  # noqa: E402
from campaign_agent import data  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("case_id")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--plan", type=Path, default=None,
                    help="verify this plan CSV offline; prints results and writes nothing")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--run-root", type=Path, help="record this attempt in a run ledger rooted here")
    ap.add_argument("--run-id", help="run ID for --run-root")
    ap.add_argument("--kind", default="scored", choices=("scored", "sample", "experiment"))
    ap.add_argument("--requests", type=Path, help="requests CSV the run answers (recorded in run.json)")
    ap.add_argument("--run-dir", type=Path, help="run directory to verify (default code/runs/<case_id>)")
    ap.add_argument("--write-verification", action="store_true",
                    help="with --verify-only, write verification.json into the run directory")
    args = ap.parse_args(argv)
    if bool(args.run_root) != bool(args.run_id):
        ap.error("--run-root and --run-id go together")
    ledger = None
    run_dir = args.run_dir or CODE_DIR / "runs" / args.case_id
    if args.run_root and not (args.verify_only or args.plan):
        from campaign_agent.run_record import RunLedger
        ledger = RunLedger(args.run_root, args.run_id, args.kind, args.requests)
    elif not (args.verify_only or args.plan) and (run_dir / "trace.jsonl").exists():
        ap.error(f"{run_dir} already holds a run; move it aside or record attempts with --run-root/--run-id")

    if args.plan:
        row = next(r for r in read_rows(args.plan) if r["case_id"] == args.case_id)
        checks = verify_row(row, args.data_dir) + case_eval(args.case_id, row, args.data_dir)
        bad = [c for c in checks if not c["ok"]]
        print(f"VERIFICATION of {args.plan}: {len(checks) - len(bad)}/{len(checks)} pass")
        for c in bad:
            print(f"  FAIL {c['check']}  [{c['detail']}]")
        return 1 if bad else 0

    if ledger:
        from campaign_agent.attempts import run_attempt  # needs the anthropic SDK
        res = run_attempt(ledger, args.case_id, args.data_dir)
        run_dir = res["dir"]
        print(f"attempt {run_dir}: {res['status']}" + (f" ({res['error']})" if res["error"] else ""))
        print(f"usage: {json.dumps(res['usage'])}")
        if res["status"] != "completed":
            return 2
    elif not args.verify_only:
        from campaign_agent.agent import AgentRunError, run_agent  # needs the anthropic SDK

        try:
            result = run_agent(args.case_id, run_dir, args.data_dir)
        except AgentRunError as exc:
            # Keep what the failed attempt cost.
            (run_dir / "usage.json").write_text(json.dumps(exc.usage, indent=2) + "\n")
            print(f"attempt failed: {exc}\nusage: {json.dumps(exc.usage)}")
            return 2
        row = plan_to_row(result["plan"], result["tools"].evidence)
        write_rows(run_dir / "plan.csv", [row])
        (run_dir / "plan.json").write_text(json.dumps(result["plan"], indent=2, ensure_ascii=False) + "\n")
        (run_dir / "usage.json").write_text(json.dumps(result["usage"], indent=2) + "\n")
        print(f"plan written to {run_dir / 'plan.csv'}")
        print(f"usage: {json.dumps(result['usage'])}")
    plan_csv = run_dir / "plan.csv"

    row = read_rows(plan_csv)[0]
    checks = verify_row(row, args.data_dir)
    bad = [c for c in checks if not c["ok"]]
    print(f"\nINDEPENDENT VERIFICATION: {len(checks) - len(bad)}/{len(checks)} pass")
    for c in checks:
        print(f"  {'ok  ' if c['ok'] else 'FAIL'} {c['check']}" + (f"  [{c['detail']}]" if c["detail"] else ""))

    # Case-specific acceptance eval, if one was written for this case (expected values from source records).
    eval_checks = case_eval(args.case_id, row, args.data_dir)
    if eval_checks:
        eval_bad = [c for c in eval_checks if not c["ok"]]
        bad += eval_bad
        print(f"\nACCEPTANCE EVAL ({args.case_id}): {'PASS' if not eval_bad else 'FAIL'} "
              f"{len(eval_checks) - len(eval_bad)}/{len(eval_checks)}")
        for c in eval_checks:
            print(f"  {'ok  ' if c['ok'] else 'FAIL'} {c['check']}" + (f"  [{c['detail']}]" if c["detail"] else ""))

    # Only now, after the plan exists and is verified, look at the worked sample.
    sample_path = data.dataset_dir(args.data_dir) / "sample_output.csv"
    sample = next((r for r in read_rows(sample_path) if r["case_id"] == args.case_id), None)
    diffs = compare_with_sample(row, sample) if sample else None
    if sample:
        print(f"\nSAMPLE COMPARISON (after generation): {len(diffs)} difference(s)")
        for d in diffs:
            print(f"  {d['topic']}: ours={d['ours']} sample={d['sample']}")
    if args.verify_only and not args.write_verification:
        return 1 if bad else 0
    (run_dir / "verification.json").write_text(json.dumps(
        {"checks": checks, "acceptance_eval": eval_checks or None,
         "verdict": "pass" if not bad else "fail", "sample_differences": diffs},
        indent=2, ensure_ascii=False) + "\n")
    return 1 if bad else 0


def case_eval(case_id: str, row: dict, data_dir=None) -> list[dict]:
    """Case-specific evals that apply to this exact request (by request identity, not case ID)."""
    sys.path.insert(0, str(CODE_DIR / "evaluation"))
    import case_evals
    request = case_evals.resolve_request(case_id, data.dataset_dir(data_dir))
    return case_evals.run(request, row, data_dir)

if __name__ == "__main__":
    raise SystemExit(main())
