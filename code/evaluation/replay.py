"""Offline evaluator: replay one saved case run through the independent verifier.

    code/.venv/bin/python code/evaluation/replay.py case_01 code/runs/case_01
    code/.venv/bin/python code/evaluation/replay.py case_01 code/runs/case_01 --out /path/verdict.json

Sections of the verdict:
- checks: verify_row's checks as-is (count follows the verifier)
- cross_campaign_checks: rules for every campaign that verify_row lacks (see cross_checks.py)
- source_support: per cited performance record, whether the record supports the detail
- trace_retrieval: per cited performance record, whether a tool result carried it before
  the accepted submit_plan; "unverifiable" (with the reason) when the trace cannot tell
- case_checks: case-specific evals from code/evals/ that apply to this exact request
  (matched by request identity, see case_evals.py; never by case ID alone)
- causes: failures grouped by underlying cause, so one error found by several checks is
  counted once
- not_assessed: checks the saved artifacts cannot support

This makes no model calls. It imports only the verifier side of campaign_agent (no agent,
no Anthropic SDK) and opens the saved run read-only. It never writes inside the run
directory: the verdict goes to stdout, or to --out, which must lie outside the run.

The verifier's checks are taken as-is. The number of checks follows the verifier and is
never fixed here.

Exit status: 0 pass, 1 fail (any check failed), 2 incomplete (a required artifact is
missing or unreadable, the verifier could not run, or a check was unverifiable). A summary goes to stderr.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import traceback
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_agent import data  # noqa: E402
from campaign_agent.output import read_rows  # noqa: E402
from campaign_agent.verify import verify_row  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import case_evals  # noqa: E402
import cross_checks as cc  # noqa: E402

REQUIRED_ARTIFACTS = ("plan.csv", "plan.json", "trace.jsonl", "usage.json")
EXIT = {"pass": 0, "fail": 1, "incomplete": 2}

_FIELD = re.compile(r"^(evidence_refs|comparisons|creative_recommendations|allocations)\[(\d+)\]")
_LINE = re.compile(r"\b(ad_\d+) @ (scope_\d+)")
_SOURCE = re.compile(r"\b(?:case|scope|delivery|outcome-report|secondary-report|ab-test|ad-limit|video-segment)_\d+\b")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _locate(check: str, detail: str) -> dict:
    """Where in the saved plan a check points: field and index, line, and cited sources."""
    loc: dict = {"artifact": "plan.csv"}
    m = _FIELD.match(check)
    if m:
        loc["field"], loc["index"] = f"{m.group(1)}_json", int(m.group(2))
    elif check.startswith("metrics "):
        loc["field"] = "decision_metrics_json"
    elif check.startswith(("budget", "allocations")):
        loc["field"] = "allocations_json"
    line = _LINE.search(check)
    if line:
        loc["ad_variant_id"], loc["scope_id"] = line.groups()
    sources = list(dict.fromkeys(_SOURCE.findall(f"{check} {detail}")))
    if sources:
        loc["source_ids"] = sources
    return loc


def _artifacts(run_dir: Path) -> tuple[dict, list[dict]]:
    """Presence, hash and readability of each required artifact; problems as a list."""
    info, problems = {}, []
    for name in REQUIRED_ARTIFACTS:
        path = run_dir / name
        if not path.is_file():
            info[name] = {"present": False}
            problems.append({"artifact": name, "problem": "missing"})
            continue
        info[name] = {"present": True, "bytes": path.stat().st_size, "sha256": _sha256(path)}
        try:
            if name.endswith(".json"):
                json.loads(path.read_text(encoding="utf-8"))
            elif name == "trace.jsonl":
                events = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
                if not any(e.get("type") == "run_end" for e in events):
                    problems.append({"artifact": name, "problem": "no run_end event (run did not finish)"})
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            problems.append({"artifact": name, "problem": f"unreadable: {exc}"})
    return info, problems


def _empty(verdict, status, problems):
    verdict.update(status=status, problems=problems, checks_run=0, passed=0, failed=0, unverifiable=0,
                   underlying_failures=0, checks=[], cross_campaign_checks=[], source_support=[],
                   trace_retrieval={"plan_matches_trace": None, "records": []}, case_checks=[],
                   failures=[], causes=[], unverifiable_checks=[], not_assessed=cc.NOT_ASSESSED)
    return verdict


def _cause(f: dict) -> str:
    """One key per underlying error: checks that point at the same cited reference share it."""
    if f["section"] == "case_checks":
        return f"{f['eval']}: {f.get('cause') or f['check']}"
    loc = f.get("location", {})
    if loc.get("field") == "evidence_refs_json" and "index" in loc:
        kind = "not received" if f["section"] == "trace_retrieval" else "not supported"
        return f"evidence_refs[{loc['index']}] {loc.get('source_ids', ['?'])[0]} {kind}"
    return f["check"]


def replay(case_id: str, run_dir: str | Path, data_dir: str | Path | None = None,
           requests_csv: str | Path | None = None) -> dict:
    """The single verdict logic, shared by the single-run CLI and the batch evaluator."""
    run_dir = Path(run_dir).resolve()
    verdict: dict = {"case_id": case_id, "run_dir": str(run_dir), "model_calls": 0}
    root = data.dataset_dir(data_dir)
    request = case_evals.resolve_request(case_id, root, requests_csv)
    verdict["request"] = request and {k: request[k] for k in ("requests_file", "case_id", "request_sha256")}
    verdict["applicable_case_evals"] = [Path(m.__file__).name for m in case_evals.applicable(request)]
    if not run_dir.is_dir():
        verdict["artifacts"] = {}
        return _empty(verdict, "incomplete", [{"artifact": ".", "problem": "run directory not found"}])

    artifacts, problems = _artifacts(run_dir)
    verdict["artifacts"] = artifacts
    row = None
    if artifacts["plan.csv"]["present"]:
        try:
            rows = [r for r in read_rows(run_dir / "plan.csv") if r["case_id"] == case_id]
        except (ValueError, json.JSONDecodeError, KeyError) as exc:
            rows = []
            problems.append({"artifact": "plan.csv", "problem": f"unreadable: {exc}"})
        else:
            if len(rows) != 1:
                problems.append({"artifact": "plan.csv", "problem": f"expected 1 row for {case_id}, found {len(rows)}"})
        row = rows[0] if len(rows) == 1 else None
    if request is None:
        problems.append({"artifact": "request", "problem": f"{case_id} is not in the expected requests"})
    if row is None or request is None:
        return _empty(verdict, "incomplete", problems)

    verdict["plan"] = {
        "allocations": [{"ad_variant_id": x["ad_variant_id"], "scope_id": x["scope"]["scope_id"],
                         "allocation_usd": x["allocation_usd"]} for x in row["allocations_json"]],
        "unallocated_budget_usd": row["unallocated_budget_usd"],
        "comparisons": [{"comparison_id": c.get("comparison_id"), "status": c.get("status"), "arms": c.get("arms")}
                        for c in row["comparisons_json"]],
        "evidence_refs": len(row["evidence_refs_json"])}
    checks, cross, support, case_checks = [], [], [], []
    retrieval = {"plan_matches_trace": None, "records": []}
    try:
        checks = verify_row(row, data_dir)
        as_of = request["row"]["as_of"]
        conn = data.open_dataset(root)
        try:
            cross = cc.ad_limit_aggregate(row, conn, as_of)
            support = cc.source_support(row, checks, conn, as_of)
        finally:
            conn.close()
        retrieval = cc.trace_retrieval(row, run_dir)
        case_checks = case_evals.run(request, row, data_dir)
    except Exception as exc:  # the verdict must say why it is incomplete, not crash
        problems.append({"artifact": "plan.csv", "problem": f"evaluator error: {exc!r}",
                         "traceback": traceback.format_exc(limit=3)})

    numbered = [{"index": i, "check": c["check"], "ok": bool(c["ok"]), "detail": c.get("detail", "")}
                for i, c in enumerate(checks)]
    cross = [{"index": i, **c} for i, c in enumerate(cross)]
    failures, unverifiable = [], []
    for c in numbered:
        if not c["ok"]:
            failures.append(dict(c, section="checks", location=_locate(c["check"], c["detail"])))
    for c in cross:
        if not c["ok"]:
            failures.append(dict(c, section="cross_campaign_checks", location=_locate(c["check"], c["detail"])))
    for s in support:
        if not s["ok"]:
            bad = {k: p["detail"] for k, p in s["parts"].items() if p["ok"] is False}
            # Parts reused from verify_row already appear as failures above; report only new ones here.
            new = {k: v for k, v in bad.items() if k in ("latest_snapshot", "subject", "figure_attribution")}
            if new:
                failures.append({"section": "source_support", "check": f"{s['source_id']} supports its detail",
                                 "detail": new, "location": {"artifact": "plan.csv", "field": "evidence_refs_json",
                                                             "index": s["evidence_ref_index"],
                                                             "source_ids": [s["source_id"]]}})
        for k, p in s["parts"].items():
            if p["ok"] is None and k == "figure_attribution":
                unverifiable.append({"section": "source_support", "check": f"{s['source_id']} {k}",
                                     "detail": p["detail"],
                                     "location": {"artifact": "plan.csv", "field": "evidence_refs_json",
                                                  "index": s["evidence_ref_index"], "source_ids": [s["source_id"]]}})
    pm = retrieval["plan_matches_trace"]
    if pm and not pm["ok"]:
        failures.append({"section": "trace_retrieval", "check": "plan.csv is the plan submitted in the trace",
                         "detail": pm["detail"], "location": {"artifact": "trace.jsonl"}})
    for r in retrieval["records"]:
        loc = {"artifact": "trace.jsonl", "field": "evidence_refs_json", "index": r["evidence_ref_index"],
               "source_ids": [r["source_id"]]}
        if r["ok"] is False:
            failures.append({"section": "trace_retrieval", "check": f"{r['source_id']} received before the plan",
                             "detail": r["detail"], "location": loc})
        elif r["ok"] is None:
            unverifiable.append({"section": "trace_retrieval", "check": f"{r['source_id']} received before the plan",
                                 "detail": r["detail"], "location": loc})

    case_checks = [{"index": i, **c} for i, c in enumerate(case_checks)]
    for c in case_checks:
        if not c["ok"]:
            failures.append(dict(c, section="case_checks",
                                 location={"artifact": "plan.csv", "field": c.get("field", "plan")}))
    causes = {}
    for f in failures:
        f["cause"] = _cause(f)
        causes.setdefault(f["cause"], []).append(f"[{f['section']}] {f['check']}")
    assessed = (len(numbered) + len(cross) + len(support) + len(case_checks)
                + sum(r["ok"] is not None for r in retrieval["records"]) + (pm is not None))
    status = ("incomplete" if problems else "fail" if failures else "incomplete" if unverifiable else "pass")
    not_assessed = list(cc.NOT_ASSESSED)
    if not cross:
        not_assessed.append({"check": "ad limit aggregate",
                             "why": "not applicable: no (scope, ad) pair is funded more than once; "
                                    "verify_row checks each line against its limit"})
    verdict.update(status=status, problems=problems, checks_run=assessed, passed=assessed - len(failures),
                   failed=len(failures), unverifiable=len(unverifiable), underlying_failures=len(causes),
                   checks=numbered, cross_campaign_checks=cross, source_support=support,
                   trace_retrieval=retrieval, case_checks=case_checks, failures=failures,
                   causes=[{"cause": k, "found_by": v} for k, v in causes.items()],
                   unverifiable_checks=unverifiable, not_assessed=not_assessed)
    return verdict


def summary(v: dict) -> str:
    sec = lambda name: sum(f["section"] == name for f in v["failures"])
    tr = v["trace_retrieval"]["records"]
    lines = [f"{v['case_id']}: {v['status'].upper()}  {v['underlying_failures']} underlying failure(s) "
             f"({v['failed']} failing checks of {v['checks_run']}), {v['unverifiable']} unverifiable, "
             f"{len(v['problems'])} artifact problem(s), {v['model_calls']} model calls",
             f"  verify_row        {len(v['checks']) - sec('checks')}/{len(v['checks'])} pass",
             f"  cross-campaign    {len(v['cross_campaign_checks']) - sec('cross_campaign_checks')}/"
             f"{len(v['cross_campaign_checks'])} pass",
             f"  source support    {sum(s['ok'] for s in v['source_support'])}/{len(v['source_support'])} "
             "cited performance records supported",
             f"  trace retrieval   {sum(r['status'] == 'received' for r in tr)}/{len(tr)} received before the plan"
             + "".join(f", {sum(r['status'] == k for r in tr)} {k}" for k in
                       ("referenced_only", "not_retrieved", "unverifiable") if any(r['status'] == k for r in tr))
             + (f"; plan matches trace: {v['trace_retrieval']['plan_matches_trace']['ok']}"
                if v["trace_retrieval"]["plan_matches_trace"] else ""),
             f"  case-specific     {len(v['case_checks']) - sec('case_checks')}/{len(v['case_checks'])} pass"
             f" ({', '.join(v.get('applicable_case_evals') or []) or 'none apply to this request'})"]
    lines += [f"  MISSING/BAD {p['artifact']}: {p['problem']}" for p in v["problems"]]
    by_cause = {}
    for f in v["failures"]:
        by_cause.setdefault(f["cause"], []).append(f)
    for n, (cause, fs) in enumerate(by_cause.items(), 1):
        lines.append(f"  CAUSE {n}: {cause}")
        for f in fs:
            where = ", ".join(f"{k}={val}" for k, val in f["location"].items() if k != "source_ids")
            lines.append(f"    FAIL [{f['section']}] {f['check']}  [{where}]\n         {f['detail']}")
    for u in v["unverifiable_checks"]:
        lines.append(f"  UNVERIFIABLE [{u['section']}] {u['check']}: {u['detail']}")
    lines.append("  not assessed: " + "; ".join(n["check"] for n in v["not_assessed"]))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("case_id")
    ap.add_argument("run_dir", type=Path, help="saved run directory, e.g. code/runs/case_01")
    ap.add_argument("--out", type=Path, help="write the verdict JSON here (must be outside the run directory)")
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--requests", type=Path, help="requests CSV the run answers (default: scored, then sample)")
    args = ap.parse_args(argv)
    if args.out and args.out.resolve().is_relative_to(args.run_dir.resolve()):
        ap.error("--out must not be inside the saved run directory")

    verdict = replay(args.case_id, args.run_dir, args.data_dir, args.requests)
    text = json.dumps(verdict, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    print(summary(verdict), file=sys.stderr)
    return EXIT[verdict["status"]]


if __name__ == "__main__":
    sys.exit(main())
