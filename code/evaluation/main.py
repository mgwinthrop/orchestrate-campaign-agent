"""Evaluator: single-run replay and batch evaluation with a Markdown report.

Both modes use the same verdict logic, replay.replay(): verify_row, the shared
cross-campaign checks, source support, trace retrieval, and any case-specific eval that
applies to the exact request (matched by request identity, never by case ID alone). No
model calls are made and saved runs are only read.

Single run:
    code/.venv/bin/python code/evaluation/main.py replay case_01 code/runs/case_01 \\
        --requests dataset/sample_marketing_requests.csv

Batch over the worked samples (labelled sample report):
    code/.venv/bin/python code/evaluation/main.py batch \\
        --requests dataset/sample_marketing_requests.csv --selection code/runs/sample_selection.json \\
        --label SAMPLE --report code/evaluation/sample_evaluation.md --json /tmp/sample_verdicts.json

Sample usage report (labelled):
    code/.venv/bin/python code/evaluation/main.py usage --selection code/runs/sample_selection.json \
        --label SAMPLE --report code/evaluation/sample_usage_report.md

Final scored reports: one command builds evaluation.md and usage_report.md from the same
recorded run (run ledger, see campaign_agent/run_record.py). It checks that every
evaluated plan matches output.csv, then runs the submission-readiness check:
    code/.venv/bin/python code/evaluation/main.py final \
        --selection code/runs/<scored-run-id>/selection.json --output-csv output.csv

Readiness check on its own (rejects empty files, pending notices, sample reports,
incomplete accounting, and reports not built from the current output.csv):
    code/.venv/bin/python code/evaluation/main.py check-submission

Batch coverage comes from the requests CSV: every case in it gets exactly one verdict.
The selection file names one final run per case:

    {"run_id": "...", "kind": "scored", "requests": "<path to requests CSV, relative>",
     "final": {"case_01": "case_01/attempt_02", ...},           # case -> attempt dir (relative)
     "earlier": [{"case_id": "case_03", "run": "case_03_attempt1",
                  "expected_status": "fail", "note": "..."}]}    # optional regression replays

A recorded run (with run_id) takes its candidate attempts from the run ledger: only
attempt directories whose attempt.json carries that run_id. A legacy selection (no run_id,
the worked samples) takes them from the run directories found under its folder. A case
with no selected attempt is incomplete. If several candidates exist and none is selected,
the verdict records an ambiguity finding. Earlier attempts listed under "earlier" are
replayed, and their status is compared with the recorded expectation.

Exit status for batch: 0 when every expected case passes, coverage matches, and
regressions hold; 1 when any selected run fails or a regression changed; 2 when any case is
incomplete or ambiguous, or output.csv coverage does not match. For final: 0 when both
reports are complete and the readiness check passes (failing verdicts are legitimate
findings and do not block); 2 otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import case_evals  # noqa: E402
import replay as rp  # noqa: E402
import usage_report as ur  # noqa: E402
import independent_check as ic  # noqa: E402

from campaign_agent.output import read_rows  # noqa: E402  (replay put code/ on sys.path)


# --------------------------------------------------------------------------- batch

def _plan_case_ids(run_dir: Path) -> list[str]:
    try:
        return [r["case_id"] for r in read_rows(run_dir / "plan.csv")]
    except Exception:
        return []


def discover_runs(runs_root: Path) -> dict[str, list[Path]]:
    """case_id -> run directories under runs_root whose plan.csv answers that case."""
    found: dict[str, list[Path]] = {}
    for d in sorted(p.parent for p in runs_root.rglob("plan.csv")):
        for cid in _plan_case_ids(d):
            found.setdefault(cid, []).append(d.resolve())
    return found


def _unselected(case_id: str, requests_csv: Path, data_dir, finding: dict) -> dict:
    v = {"case_id": case_id, "run_dir": None, "model_calls": 0, "artifacts": {}}
    req = case_evals.resolve_request(case_id, rp.data.dataset_dir(data_dir), requests_csv)
    v["request"] = req and {k: req[k] for k in ("requests_file", "case_id", "request_sha256")}
    v["applicable_case_evals"] = [Path(m.__file__).name for m in case_evals.applicable(req)]
    rp._empty(v, "incomplete", [finding])
    return v


def batch(requests_csv: Path | None, selection_path: Path, data_dir=None, output_csv: Path | None = None) -> dict:
    selection_path = Path(selection_path)
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    runs_root = selection_path.parent
    if requests_csv is None:
        if not selection.get("requests"):
            raise ValueError(f"{selection_path} records no requests file; pass --requests")
        requests_csv = (runs_root / selection["requests"]).resolve()
    requests_csv = Path(requests_csv)
    expected = list(case_evals.read_requests(requests_csv))
    final = {cid: (runs_root / rel).resolve() for cid, rel in selection.get("final", {}).items()}
    earlier = [dict(e, run_dir=str((runs_root / e["run"]).resolve())) for e in selection.get("earlier", [])]
    earlier_dirs = {e["run_dir"] for e in earlier}
    if selection.get("run_id"):
        candidates = {}
        for m in ur.membership(selection_path)["members"]:
            candidates.setdefault(m["case_id"], []).append(m["dir"])
    else:
        candidates = discover_runs(runs_root)

    verdicts, findings = [], []
    for cid in expected:
        if cid in final:
            v = rp.replay(cid, final[cid], data_dir, requests_csv)
            v["selection"] = {"status": "selected", "run": str(final[cid])}
        else:
            cands = [str(d) for d in candidates.get(cid, []) if str(d) not in earlier_dirs]
            if len(cands) > 1:
                finding = {"artifact": "selection", "problem": f"ambiguous: {len(cands)} candidate runs and no final "
                                                               f"selection: {cands}"}
                findings.append({"case_id": cid, "finding": "ambiguous final run", "candidates": cands})
            elif cands:
                finding = {"artifact": "selection", "problem": f"no final run selected (1 unselected candidate: {cands[0]})"}
            else:
                finding = {"artifact": "selection", "problem": "no final run"}
            v = _unselected(cid, requests_csv, data_dir, finding)
            v["selection"] = {"status": "ambiguous" if len(cands) > 1 else "missing", "candidates": cands}
        verdicts.append(v)
    for cid in sorted(set(final) - set(expected)):
        findings.append({"case_id": cid, "finding": "final run selected for a case that is not in the expected requests",
                         "run": str(final[cid])})

    by_case = {v["case_id"]: v for v in verdicts}
    regressions = []
    for e in earlier:
        v = rp.replay(e["case_id"], e["run_dir"], data_dir, requests_csv)
        fin = by_case.get(e["case_id"])
        failing = lambda vv: {f["check"] for f in vv["failures"]} if vv else set()
        regressions.append({
            "case_id": e["case_id"], "run": e["run_dir"], "note": e.get("note", ""),
            "expected_status": e.get("expected_status"), "observed_status": v["status"],
            "holds": e.get("expected_status") in (None, v["status"]),
            "underlying_failures": [c["cause"] for c in v["causes"]],
            "fails_only_here": sorted(failing(v) - failing(fin)),
            "fails_only_in_final": sorted(failing(fin) - failing(v)),
            "causes_only_here": sorted({f["cause"] for f in v["failures"]}
                                       - {f["cause"] for f in (fin or {}).get("failures", [])}),
        })

    # Second implementation of the hard rules, sharing no code with the agent's pre-submit check.
    root = Path(data_dir) if data_dir else ic.DATASET
    reqs = ic._requests(root) if (root / "marketing_requests.csv").is_file() else {}
    reqs.update({r["case_id"]: r for r in case_evals.read_requests(requests_csv).values()})
    indep = {"plans": 0, "rules_checked": 0, "failing": {}}
    for cid in expected:
        if cid in final and (final[cid] / "plan.csv").is_file():
            res = ic.check_plan_csv(final[cid] / "plan.csv", root, reqs)
            indep["plans"] += 1
            indep["rules_checked"] += len(res)
            bad = [f"{r['rule']} {r['detail']}" for r in res if not r["ok"]]
            if bad:
                indep["failing"][cid] = bad
                findings.append({"case_id": cid, "finding": "independent rule check failed: " + "; ".join(bad)})

    coverage = output_coverage(output_csv, expected, by_case) if output_csv else None
    counts = Counter(v["status"] for v in verdicts)
    return {"requests_csv": str(requests_csv), "selection": str(selection_path), "run_id": selection.get("run_id"),
            "kind": selection.get("kind", "sample" if not selection.get("run_id") else None),
            "expected_cases": len(expected),
            "status_counts": dict(counts), "underlying_failures": sum(v["underlying_failures"] for v in verdicts),
            "verdicts": verdicts, "findings": findings, "regressions": regressions, "output_coverage": coverage,
            "independent_rules": indep}


def output_coverage(output_csv: Path, expected: list[str], by_case: dict) -> dict:
    """Does the submitted output.csv answer exactly the expected cases with the evaluated plans?"""
    output_csv = Path(output_csv)
    if not output_csv.is_file():
        return {"ok": False, "problem": f"{output_csv} not found"}
    try:
        rows = read_rows(output_csv)
    except ValueError as exc:
        return {"ok": False, "problem": str(exc)}
    ids = [r["case_id"] for r in rows]
    dupes = sorted(k for k, n in Counter(ids).items() if n > 1)
    missing = [c for c in expected if c not in set(ids)]
    extra = sorted(set(ids) - set(expected))
    mismatched = []
    for r in rows:
        v = by_case.get(r["case_id"])
        if v and v.get("run_dir"):
            plan = [p for p in read_rows(Path(v["run_dir"]) / "plan.csv") if p["case_id"] == r["case_id"]]
            if plan != [r]:
                mismatched.append(r["case_id"])
    ok = not (dupes or missing or extra or mismatched)
    return {"ok": ok, "rows": len(rows), "expected": len(expected), "missing": missing, "extra": extra,
            "duplicates": dupes, "rows_differing_from_evaluated_run": mismatched}


def batch_exit(result: dict) -> int:
    statuses = result["status_counts"]
    cov = result["output_coverage"]
    if statuses.get("fail") or not all(r["holds"] for r in result["regressions"]):
        return 1
    if statuses.get("incomplete") or result["findings"] or (cov is not None and not cov["ok"]):
        return 2
    return 0


# --------------------------------------------------------------------------- report

def reason(v: dict) -> str:
    if v["status"] == "pass":
        return f"All {v['checks_run']} assessed checks pass, case-specific checks included."
    if v["status"] == "incomplete" and v["problems"]:
        return "; ".join(f"{p['artifact']}: {p['problem']}" for p in v["problems"])
    if v["causes"]:
        return f"{len(v['causes'])} underlying failure(s): " + "; ".join(c["cause"] for c in v["causes"])
    return "; ".join(u["detail"] for u in v["unverifiable_checks"]) or v["status"]


def _md(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _not_assessed(v: dict) -> str:
    items = [n["check"] for n in v["not_assessed"]] + [f"{u['check']} ({u['detail']})" for u in v["unverifiable_checks"]]
    return "; ".join(items) or "nothing"


def _case_section(v: dict) -> list[str]:
    head = [f"### {v['case_id']}: {v['status'].upper()}", ""]
    if not v.get("plan"):
        why = reason(v)
        return head + [f"- **Verdict reason:** {why}",
                       f"- **Evidence retrieval:** not assessed ({why}).",
                       f"- **Reasoning:** not assessed ({why}).",
                       f"- **Decision:** not assessed ({why}).",
                       "- **Not assessed:** every check, because there is no plan to evaluate.", ""]
    out = head + [f"- **Run:** `{Path(v['run_dir']).parent.name}/{Path(v['run_dir']).name}`. Request "
                  f"`{v['request']['requests_file']}` (sha256 `{v['request']['request_sha256'][:12]}…`).",
                  f"- **Verdict reason:** {reason(v)}"]
    tr = v["trace_retrieval"]
    recs = tr["records"]
    st = Counter(r["status"] for r in recs)
    pm = tr["plan_matches_trace"]
    out.append(f"- **Evidence retrieval:** {st.get('received', 0)}/{len(recs)} cited performance records were "
               "received in a tool result before submit_plan"
               + "".join(f"; {n} {k.replace('_', ' ')}" for k, n in st.items() if k != "received")
               + (f". plan.csv {'matches' if pm['ok'] else 'differs from'} the submitted plan." if pm else "."))
    for r in recs:
        if r["status"] != "received":
            out.append(f"  - `{r['source_id']}` (evidence_refs[{r['evidence_ref_index']}]): {_md(r['detail'])}")
    sup = v["source_support"]
    comps = v["plan"].get("comparisons", [])
    comp_checks = [c for c in v["checks"] if c["check"].startswith("comparisons[")]
    metric_checks = [c for c in v["checks"] if c["check"].startswith("metrics ")]
    desc = "; ".join(f"{c['status']} {c['comparison_id'] or 'test'}" + (f" (arms {c['arms']})" if c.get("arms") else "")
                     for c in comps) or "none"
    out.append(f"- **Reasoning:** {sum(s['ok'] for s in sup)}/{len(sup)} cited performance records support "
               "their detail (available at cutoff, figures, latest snapshot, subject, figure attribution). "
               f"{sum(c['ok'] for c in metric_checks)}/{len(metric_checks)} decision metrics match the records. "
               f"Comparisons: {desc}; {sum(c['ok'] for c in comp_checks)}/{len(comp_checks)} comparison checks pass.")
    for s_ in sup:
        if not s_["ok"]:
            bad = "; ".join(f"{k}: {p['detail']}" for k, p in s_["parts"].items() if p["ok"] is False)
            out.append(f"  - `{s_['source_id']}` (evidence_refs[{s_['evidence_ref_index']}]): {_md(bad)}")
    for c in comp_checks + metric_checks:
        if not c["ok"]:
            out.append(f"  - {_md(c['check'])}: {_md(c['detail'])}")
    if v["case_checks"]:
        cc_ok = sum(c["ok"] for c in v["case_checks"])
        out.append(f"  - Case-specific ({', '.join(v['applicable_case_evals'])}): {cc_ok}/{len(v['case_checks'])} pass.")
        for c in v["case_checks"]:
            if not c["ok"]:
                out.append(f"    - {_md(c['check'])}: {_md(c['detail'])}")
    plan = v["plan"]
    alloc_checks = [c for c in v["checks"] if c["check"].startswith(("budget", "no negative"))
                    or " @ scope_" in c["check"] and "$" in c["check"].split(":")[0]
                    or "within scope cap" in c["check"]] + v["cross_campaign_checks"]
    lines = ", ".join(f"{a['ad_variant_id']} @ {a['scope_id']} ${a['allocation_usd']:g}"
                      for a in plan.get("allocations", [])) or "none"
    out.append(f"- **Decision:** {lines}; unallocated ${float(plan.get('unallocated_budget_usd', 0)):g}. "
               f"{sum(c['ok'] for c in alloc_checks)}/{len(alloc_checks)} allocation checks pass "
               "(budget, amounts, eligibility, caps, limits, justifying reports).")
    for c in alloc_checks:
        if not c["ok"]:
            out.append(f"  - {_md(c['check'])}: {_md(c['detail'])}")
    if v["causes"]:
        out.append("- **Underlying failures (each counted once):** "
                   + "; ".join(f"{_md(c['cause'])} ({len(c['found_by'])} check(s))" for c in v["causes"]))
    out.append(f"- **Not assessed:** {_md(_not_assessed(v))}.")
    out.append("")
    return out


def render_report(result: dict, label: str, command: str) -> str:
    vs = result["verdicts"]
    counts = result["status_counts"]
    out = [f"# Evaluation report: {label}", ""]
    if label.upper() != "SCORED":
        out += [f"> **{label} report.** This is not the scored evaluation. It covers "
                f"`{Path(result['requests_csv']).name}` and the runs selected in "
                f"`{Path(result['selection']).name}`.", ""]
    out += [f"Generated by `{command}`. No model calls; saved runs are only read.", "",
            "## Summary", "",
            f"- Expected cases (from `{Path(result['requests_csv']).name}`): {result['expected_cases']}",
            f"- Verdicts: " + ", ".join(f"{k} {counts.get(k, 0)}" for k in ("pass", "fail", "incomplete")),
            f"- Underlying failures across selected runs (each counted once): {result['underlying_failures']}"]
    ind = result.get("independent_rules")
    if ind:
        out.append(f"- Independent rule check (`independent_check.py`, no code shared with the agent's pre-submit "
                   f"check): {ind['plans']} plans, {ind['rules_checked']} rule results, "
                   f"{len(ind['failing'])} plans failing")
    cov = result["output_coverage"]
    if cov is None:
        out.append("- output.csv coverage: not checked (no --output-csv given)")
    elif cov.get("problem"):
        out.append(f"- output.csv coverage: **not ok**. {cov['problem']}")
    else:
        out.append(f"- output.csv coverage: {'ok' if cov['ok'] else '**not ok**'}: {cov['rows']} rows for "
                   f"{cov['expected']} expected cases; missing {len(cov['missing'])}, extra {len(cov['extra'])}, "
                   f"duplicates {len(cov['duplicates'])}, rows differing from the evaluated run "
                   f"{len(cov['rows_differing_from_evaluated_run'])}")
    for f in result["findings"]:
        out.append(f"- Finding for {f['case_id']}: {f['finding']}" + (f" {f.get('candidates', '')}" if f.get("candidates") else ""))
    out += ["", "## Verdicts (one per expected case)", "", "| case | run | verdict | reason |", "|---|---|---|---|"]
    for v in vs:
        run = Path(v["run_dir"]).name if v.get("run_dir") else "none"
        out.append(f"| {v['case_id']} | {run} | {v['status'].upper()} | {_md(reason(v))} |")
    out += ["", "## Verdicts in detail", "",
            "Each verdict covers evidence retrieval, reasoning and the decision, and names what could not be "
            "assessed.", ""]
    for v in vs:
        out += _case_section(v)
    if result["regressions"]:
        out += ["## Earlier attempts (regression replay)", "",
                "| case | run | expected | observed | holds | underlying failure only in this attempt | distinguishing checks |",
                "|---|---|---|---|---|---|---|"]
        for r in result["regressions"]:
            out.append(f"| {r['case_id']} | {Path(r['run']).name} | {r['expected_status']} | {r['observed_status']} | "
                       f"{'yes' if r['holds'] else '**no**'} | {_md('; '.join(r['causes_only_here']) or 'none')} | "
                       f"{_md('; '.join(r['fails_only_here']) or 'none')} |")
        out.append("")
    na = (vs[0]["not_assessed"] if vs else [])
    if na:
        out += ["## Not assessed from the artifacts", ""] + [f"- **{n['check']}:** {n['why']}" for n in na] + [""]
    return "\n".join(out)


def evaluation_complete(result: dict) -> bool:
    cov = result["output_coverage"]
    return (not result["status_counts"].get("incomplete") and not result["findings"]
            and cov is not None and cov.get("ok") is True)


def _sha(path: Path) -> str | None:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).is_file() else None


# --------------------------------------------------------------------------- canonical reports

EVALUATION_MD = Path(__file__).resolve().parent / "evaluation.md"
USAGE_MD = Path(__file__).resolve().parent / "usage_report.md"
REPO_ROOT = Path(__file__).resolve().parents[2]
FINAL_COMMAND = ("code/.venv/bin/python code/evaluation/main.py final "
                 "--selection code/runs/<scored-run-id>/selection.json --output-csv output.csv")


def pending_notice(kind: str) -> str:
    title = {"evaluation": "Evaluation report", "usage": "Usage report"}[kind]
    return (f"# {title}: PENDING\n\n"
            "> **PENDING. Not a submission artifact yet.** The scored 500-case run has not been made, so this "
            "report has not been generated.\n\n"
            "Generate it, together with the other canonical report, from the scored run's ledger:\n\n"
            f"```bash\n{FINAL_COMMAND}\n```\n\n"
            + ur.report_meta({"report": kind, "status": "pending"}) + "\n")


def final(selection: Path, output_csv: Path, evaluation_out: Path = EVALUATION_MD, usage_out: Path = USAGE_MD,
          data_dir=None, allow_kinds=("scored",)) -> dict:
    """Both canonical reports from one recorded run, plus the readiness check."""
    sel = json.loads(Path(selection).read_text(encoding="utf-8"))
    kind = sel.get("kind")
    if not sel.get("run_id") or kind not in allow_kinds:
        raise ValueError(f"{selection} is a {kind or 'legacy'} selection without the scored run's ledger; "
                         "canonical reports are built only from the recorded scored run")
    result = batch(None, selection, data_dir, output_csv)
    usage = ur.collect(selection)
    meta = {"label": "SCORED", "run_id": sel["run_id"], "kind": kind,
            "selection_sha256": _sha(selection), "output_csv_sha256": _sha(output_csv)}
    cmd = f"code/.venv/bin/python code/evaluation/main.py final --selection {selection} --output-csv {output_csv}"
    ev_text = render_report(result, "SCORED", cmd) + "\n" + ur.report_meta(
        dict(meta, report="evaluation", complete=evaluation_complete(result))) + "\n"
    Path(evaluation_out).write_text(ev_text, encoding="utf-8")
    Path(usage_out).write_text(ur.render(usage, "SCORED", cmd, meta), encoding="utf-8")
    return {"evaluation": result, "usage": usage,
            "readiness": check_submission(evaluation_out, usage_out, output_csv)}


def check_submission(evaluation_md: Path = EVALUATION_MD, usage_md: Path = USAGE_MD,
                     output_csv: Path = REPO_ROOT / "output.csv") -> dict:
    """Reject empty files, pending notices, sample reports, incomplete accounting, stale reports."""
    problems, metas = [], {}
    for name, path in (("evaluation", evaluation_md), ("usage", usage_md)):
        path = Path(path)
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
        if not text.strip():
            problems.append(f"{path.name}: empty or missing")
            continue
        meta = ur.read_meta(text)
        if meta is None:
            problems.append(f"{path.name}: no report-meta line (not generated by main.py final)")
            continue
        metas[name] = meta
        if meta.get("status") == "pending":
            problems.append(f"{path.name}: still the pending notice")
            continue
        if meta.get("report") != name:
            problems.append(f"{path.name}: is a {meta.get('report')} report")
        if meta.get("label") != "SCORED" or meta.get("kind") != "scored":
            problems.append(f"{path.name}: labelled {meta.get('label')} ({meta.get('kind')}), not the scored run")
        if not meta.get("complete"):
            problems.append(f"{path.name}: marked incomplete")
        if meta.get("output_csv_sha256") != _sha(output_csv):
            problems.append(f"{path.name}: built from a different output.csv than {output_csv}")
    if len(metas) == 2 and all(m.get("status") != "pending" for m in metas.values()):
        if metas["evaluation"].get("run_id") != metas["usage"].get("run_id") or \
                metas["evaluation"].get("selection_sha256") != metas["usage"].get("selection_sha256"):
            problems.append("evaluation.md and usage_report.md come from different runs or selections")
    return {"ok": not problems, "problems": problems}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay", help="evaluate one saved run (same verdict logic as batch)")
    r.add_argument("rest", nargs=argparse.REMAINDER)
    b = sub.add_parser("batch", help="evaluate the selected final run for every expected request")
    b.add_argument("--requests", type=Path, help="default: the requests file recorded in the selection")
    b.add_argument("--selection", type=Path, required=True)
    b.add_argument("--output-csv", type=Path)
    b.add_argument("--report", type=Path)
    b.add_argument("--json", type=Path)
    b.add_argument("--label", default="SAMPLE")
    b.add_argument("--data-dir", type=Path)
    u = sub.add_parser("usage", help="usage and cost report for one run")
    u.add_argument("--selection", type=Path, required=True)
    u.add_argument("--report", type=Path)
    u.add_argument("--json", type=Path)
    u.add_argument("--label", default="SAMPLE")
    f = sub.add_parser("final", help="build evaluation.md and usage_report.md from the scored run, then check readiness")
    f.add_argument("--selection", type=Path, required=True)
    f.add_argument("--output-csv", type=Path, default=REPO_ROOT / "output.csv")
    f.add_argument("--data-dir", type=Path)
    c = sub.add_parser("check-submission", help="are the canonical reports ready to submit?")
    c.add_argument("--evaluation", type=Path, default=EVALUATION_MD)
    c.add_argument("--usage", type=Path, default=USAGE_MD)
    c.add_argument("--output-csv", type=Path, default=REPO_ROOT / "output.csv")
    args = ap.parse_args(argv)
    if args.cmd == "replay":
        return rp.main(args.rest)
    if args.cmd == "usage":
        usage = ur.collect(args.selection)
        cmd = "code/.venv/bin/python code/evaluation/main.py " + " ".join(sys.argv[1:] if argv is None else map(str, argv))
        if args.report:
            if args.label.upper() == "SCORED":
                ap.error("the SCORED usage report is written only by `main.py final`")
            args.report.write_text(ur.render(usage, args.label, cmd, {"label": args.label, "kind": usage["kind"],
                                                                       "run_id": usage["run_id"]}), encoding="utf-8")
        if args.json:
            args.json.write_text(json.dumps(usage, indent=2, default=str) + "\n", encoding="utf-8")
        o = usage["overall"]
        print(f"{'complete' if usage['complete'] else 'INCOMPLETE'}: {len(usage['attempts'])} attempts, "
              f"{o['model_calls']} calls, {o['total_tokens']:,} tokens, cost {o['estimated_cost_usd']} USD; "
              f"per request ({usage['requests_in_run']}): {usage['per_request']}", file=sys.stderr)
        for p in usage["problems"]:
            print(f"  PROBLEM {p}", file=sys.stderr)
        return 0 if usage["complete"] else 2
    if args.cmd == "check-submission":
        res = check_submission(args.evaluation, args.usage, args.output_csv)
        print("READY" if res["ok"] else "NOT READY", file=sys.stderr)
        for p in res["problems"]:
            print(f"  {p}", file=sys.stderr)
        return 0 if res["ok"] else 1
    if args.cmd == "final":
        try:
            res = final(args.selection, args.output_csv, data_dir=args.data_dir)
        except ValueError as exc:
            ap.error(str(exc))
        ev, us, rd = res["evaluation"], res["usage"], res["readiness"]
        print(f"evaluation.md: {ev['expected_cases']} verdicts {ev['status_counts']}; "
              f"coverage {ev['output_coverage']}", file=sys.stderr)
        print(f"usage_report.md: {'complete' if us['complete'] else 'INCOMPLETE'}; {us['overall']}", file=sys.stderr)
        print("READY" if rd["ok"] else "NOT READY: " + "; ".join(rd["problems"]), file=sys.stderr)
        return 0 if rd["ok"] else 2

    result = batch(args.requests, args.selection, args.data_dir, args.output_csv)
    command = "code/.venv/bin/python code/evaluation/main.py " + " ".join(sys.argv[1:] if argv is None else argv)
    if args.report:
        if args.label.upper() == "SCORED" or args.report.resolve() == EVALUATION_MD:
            ap.error("the canonical evaluation.md is written only by `main.py final`")
        args.report.write_text(render_report(result, args.label, command) + "\n"
                               + ur.report_meta({"report": "evaluation", "label": args.label,
                                                 "kind": result["kind"], "run_id": result["run_id"]}) + "\n",
                               encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    c = result["status_counts"]
    print(f"{result['expected_cases']} expected cases: " + ", ".join(f"{k} {c.get(k, 0)}" for k in ("pass", "fail", "incomplete"))
          + f"; {result['underlying_failures']} underlying failures; {len(result['findings'])} finding(s)", file=sys.stderr)
    for v in result["verdicts"]:
        if v.get("selection", {}).get("status") == "selected":
            print(f"  {v['case_id']} {v['status'].upper()}: {reason(v)}", file=sys.stderr)
    for reg in result["regressions"]:
        print(f"  regression {Path(reg['run']).name}: expected {reg['expected_status']}, observed "
              f"{reg['observed_status']} ({'holds' if reg['holds'] else 'CHANGED'}); underlying failure only here: "
              f"{reg['causes_only_here']}; distinguishing checks: {reg['fails_only_here']}", file=sys.stderr)
    if result["output_coverage"] is not None:
        print(f"  output.csv coverage: {result['output_coverage']}", file=sys.stderr)
    return batch_exit(result)


if __name__ == "__main__":
    sys.exit(main())
