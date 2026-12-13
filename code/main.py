"""Batch entry point: answer every scored request through the agent's API, then write ./output.csv.

Fresh run (records a new run ledger under code/runs/<run-id>/):
    code/.venv/bin/python code/main.py --run-id scored-2026-12

Resume the same run after an interruption (same requests file required):
    code/.venv/bin/python code/main.py --run-id scored-2026-12 --resume

Restrict an invocation to named requests (for a pilot) while the run keeps the full input:
    code/.venv/bin/python code/main.py --run-id scored-2026-12 --case-id case_36 --case-id case_43
The whole requests file is still validated and fingerprinted, and the run is the same ledger,
so a later unrestricted --resume skips the cases already selected. A restricted invocation
never assembles output.csv.

Then build both canonical reports from that run:
    code/.venv/bin/python code/evaluation/main.py final \\
        --selection code/runs/scored-2026-12/selection.json --output-csv output.csv

What happens, in order:
1. The requests CSV is validated before any case starts: the published header, required
   fields present and well-formed, and unique case IDs. A problem stops the run before any
   API call or run directory is made.
2. Prices are checked before launch for the configured model (campaign_agent/pricing.py).
3. The run ledger is opened. A fresh run records the requests file, its sha256, the model
   and the effort in run.json. A resume is refused if the requests file has changed, or if
   the run root holds another run.
4. Each request, in file order:
   - skipped if it already has a valid selected attempt;
   - recovered with no API call if a completed attempt was left unselected by a stop
     between finishing and selecting;
   - otherwise attempted through the agent (campaign_agent.attempts.run_attempt), up to
     --max-attempts attempts in total for the case across all resumes.
   Failed and interrupted attempts stay in the ledger with their usage. A model answering
   without a configured price is reported at once, and its identity and raw usage stay in the
   trace (the usage report then shows the run as incomplete).
5. output.csv is assembled only when every request has a valid selected attempt. Rows are
   the selected plans in request-file order, with the published header. They are checked for
   exact coverage, uniqueness, and equality with each selected plan.csv, then written to a
   temporary file and moved into place. An incomplete run leaves any existing output.csv
   untouched and lists the missing cases.

Exit status: 0 output.csv written (or, with --case-id, every named case selected); 2 incomplete (output.csv not written); 3 output.csv
written but at least one call has no price (usage accounting incomplete); 4 invalid input or
refused resume.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))

from campaign_agent import pricing, routing  # noqa: E402
from campaign_agent.attempts import (attempts_of, recover_unselected, run_attempt, selected_ok,  # noqa: E402
                                     settle_running)
from campaign_agent.output import HEADER, read_rows, write_rows  # noqa: E402
from campaign_agent.run_record import RunLedger  # noqa: E402

REQUEST_HEADER = ["case_id", "campaign_id", "question", "as_of", "decision_deadline", "budget_usd", "objective",
                  "success_event", "outcome_value_usd", "incentive_cost_usd", "secondary_metric",
                  "secondary_operator", "secondary_limit_pct"]
OPTIONAL = {"outcome_value_usd", "incentive_cost_usd"}
NUMERIC = {"budget_usd", "outcome_value_usd", "incentive_cost_usd", "secondary_limit_pct"}
OBJECTIVES = {"cost_per_outcome", "net_value", "max_confirmed_outcomes"}
OPERATORS = {"<=", "<", ">=", ">"}
DEFAULT_REQUESTS = REPO_ROOT / "dataset" / "marketing_requests.csv"


class InputError(ValueError):
    pass


# --------------------------------------------------------------------------- input

def load_requests(path: Path) -> list[dict]:
    """Validated request rows in file order. Raises InputError listing every problem."""
    path = Path(path)
    problems = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != REQUEST_HEADER:
            raise InputError(f"{path}: header {reader.fieldnames} != published header {REQUEST_HEADER}")
        rows = list(reader)
    if not rows:
        raise InputError(f"{path}: no requests")
    seen = {}
    for n, r in enumerate(rows, start=2):
        where = f"{path.name} line {n} ({r.get('case_id') or 'no case_id'})"
        for k in REQUEST_HEADER:
            if k not in OPTIONAL and not (r.get(k) or "").strip():
                problems.append(f"{where}: {k} is empty")
        if r["case_id"] and not re.fullmatch(r"case_\d+", r["case_id"]):
            problems.append(f"{where}: case_id {r['case_id']!r} is not case_<n>")
        if r["case_id"] in seen:
            problems.append(f"{where}: duplicate case_id (first on line {seen[r['case_id']]})")
        seen.setdefault(r["case_id"], n)
        for k in NUMERIC:
            v = (r.get(k) or "").strip()
            if v:
                try:
                    x = float(v)
                    if not math.isfinite(x) or x < 0:
                        raise ValueError
                except ValueError:
                    problems.append(f"{where}: {k}={v!r} is not a non-negative number")
        dates = {}
        for k in ("as_of", "decision_deadline"):
            try:
                dates[k] = date.fromisoformat(r[k])
            except (TypeError, ValueError):
                problems.append(f"{where}: {k}={r.get(k)!r} is not an ISO date")
        if len(dates) == 2 and dates["as_of"] > dates["decision_deadline"]:
            problems.append(f"{where}: as_of is after decision_deadline")
        if r["objective"] and r["objective"] not in OBJECTIVES:
            problems.append(f"{where}: objective {r['objective']!r} not in {sorted(OBJECTIVES)}")
        if r["secondary_operator"] and r["secondary_operator"] not in OPERATORS:
            problems.append(f"{where}: secondary_operator {r['secondary_operator']!r} not in {sorted(OPERATORS)}")
    if problems:
        raise InputError("\n".join(problems))
    return rows


def configured_models(policy: str = "opus-only") -> list[str]:
    from campaign_agent.agent import MODEL
    return [MODEL] + ([routing.LOWER_COST_MODEL] if policy == "tiered" else [])


def preflight_pricing(models: list[str]) -> None:
    missing = [m for m in models if m not in pricing.PRICES]
    if missing:
        raise InputError(f"no configured price for {missing}; add it to campaign_agent/pricing.py before launch")


# --------------------------------------------------------------------------- ledger

def open_ledger(root: Path, run_id: str, requests: Path, resume: bool, data_dir=None,
                policy: str | None = None, kind: str = "scored") -> RunLedger:
    """Open or create the run. A fresh run records its model policy; a resume keeps the recorded
    one and refuses a different --model-policy (a run made before policies existed is opus-only)."""
    root = Path(root)
    exists = (root / "run.json").is_file()
    if exists and not resume:
        raise InputError(f"{root} already holds run {json.loads((root / 'run.json').read_text())['run_id']}; "
                         "pass --resume to continue it, or choose a new --run-id")
    if not exists and resume:
        raise InputError(f"nothing to resume: {root} has no run.json")
    if exists:
        try:
            ledger = RunLedger(root, run_id)  # raises if root belongs to another run
            ledger.check_input(requests)
        except ValueError as exc:
            raise InputError(str(exc)) from exc
        if ledger.meta.get("kind") != kind:
            raise InputError(f"{root} is a {ledger.meta.get('kind')} run, not a {kind} run")
        recorded = ledger.meta.get("model_policy", "opus-only")
        if policy is not None and policy != recorded:
            raise InputError(f"run {run_id} was made with model policy {recorded!r}; refusing to resume it with "
                             f"{policy!r}. Start a new run (new --run-id) to use another policy.")
        return ledger
    from campaign_agent.agent import EFFORT, MODEL
    policy = policy or "opus-only"
    return RunLedger(root, run_id, kind, requests,
                     # "model" is the single model only under opus-only; a tiered run routes per case
                     # (each attempt.json records its route and model).
                     extra={"model": MODEL if policy == "opus-only" else None,
                            "models": configured_models(policy), "effort": EFFORT,
                            "requests_file": Path(requests).name,
                            "model_policy": policy,
                            "data_dir": str(Path(data_dir).resolve()) if data_dir else None})


# --------------------------------------------------------------------------- run

class SpendCapReached(Exception):
    """Raised before a model request the run's spending cap does not allow. Ends the attempt
    (status "stopped"); the attempt is never selected."""


class SpendCap:
    """Run-level spending cap (None = no limit), enforced before every model request.

    Counted against the limit:
      - recorded cost of every finished attempt in this run (usage.json), earlier invocations included;
      - the upper-bound exposure of any earlier request whose usage is unknown (usage_report.lost_call);
      - the cost of every call answered in this invocation, as it is answered;
      - a reservation for every request in flight, and for the one about to be sent.
    A reservation is the most expensive single call recorded in this run so far (at least $0.05).
    The cap can therefore be exceeded only if an in-flight call costs more than any call before it,
    and then by at most that difference for each worker. Without a cap nothing is counted or blocked.
    """

    MIN_RESERVE = 0.05

    def __init__(self, ledger: RunLedger, limit_usd: float | None):
        self.ledger, self.limit, self.lock = ledger, limit_usd, threading.Lock()
        self.live = 0.0          # answered in this invocation
        self.in_flight = 0
        self.max_call = 0.0
        self.base = self._from_disk() if limit_usd is not None else 0.0

    def _from_disk(self) -> float:
        sys.path.insert(0, str(CODE_DIR / "evaluation"))
        import usage_report as ur
        total, unbounded = 0.0, 0
        data_dir = Path(self.ledger.meta["data_dir"]) if self.ledger.meta.get("data_dir") else REPO_ROOT / "dataset"
        for d in sorted(self.ledger.root.glob("case_*/attempt_*")):
            u, t = d / "usage.json", d / "trace.jsonl"
            if u.is_file():
                total += json.loads(u.read_text(encoding="utf-8")).get("estimated_cost_usd") or 0.0
            if t.is_file():
                events = [json.loads(l) for l in t.read_text(encoding="utf-8").splitlines() if l.strip()]
                for e in events:
                    if e.get("type") == "model_call":
                        c = pricing.call_cost(e.get("model"), e.get("usage") or {})[0]
                        self.max_call = max(self.max_call, c or 0.0)
                lost = ur.lost_call(events, data_dir)
                if lost:
                    if lost.get("bound"):
                        total += lost["bound"]["cost_usd_max"]
                    else:
                        unbounded += 1
        # A lost request with no computable bound counts as the SDK's maximum number of requests at
        # the most expensive call seen (never as zero).
        return total + unbounded * ur.SDK_MAX_REQUESTS * max(self.max_call, self.MIN_RESERVE)

    def recorded(self) -> float:
        """Recorded cost of the run's finished attempts (as in usage.json), for the summary."""
        return sum(json.loads(u.read_text(encoding="utf-8")).get("estimated_cost_usd") or 0.0
                   for u in self.ledger.root.glob("case_*/attempt_*/usage.json"))

    def _reserve(self) -> float:
        return max(self.max_call, self.MIN_RESERVE)

    def committed(self) -> float:
        return self.base + self.live + self.in_flight * self._reserve()

    def allows(self) -> tuple[bool, float]:
        """Whether a new attempt may start (its first request must fit)."""
        if self.limit is None:
            return True, 0.0
        with self.lock:
            c = self.committed()
            return c + self._reserve() <= self.limit, c

    def before_request(self) -> None:
        if self.limit is None:
            return
        with self.lock:
            c = self.committed()
            if c + self._reserve() > self.limit:
                raise SpendCapReached(f"spend cap ${self.limit:g}: committed ${c:.4f} + reservation "
                                      f"${self._reserve():.4f} for the next request would exceed it")
            self.in_flight += 1

    def after_request(self, model: str | None, raw: dict | None) -> None:
        """A request ended: answered (model and usage given) or failed (None)."""
        if self.limit is None:
            return
        with self.lock:
            self.in_flight = max(0, self.in_flight - 1)
            if raw is not None:
                cost = pricing.call_cost(model, raw)[0]
                if cost is None:  # unpriced: count the most expensive priced call instead of zero
                    cost = self._reserve()
                self.live += cost
                self.max_call = max(self.max_call, cost)


def _attempt_meta(ledger: RunLedger, case_id: str) -> list[dict]:
    return [json.loads((d / "attempt.json").read_text(encoding="utf-8")) for d in attempts_of(ledger, case_id)]


def run_case(ledger: RunLedger, case_id: str, max_attempts: int, data_dir, client, on_call, log,
             rerun: bool = False, policy: str = "opus-only", cap: SpendCap | None = None) -> dict:
    settled = settle_running(ledger, case_id)
    for d in settled:
        log(f"{case_id}: {d.name} was left running by a stopped process; marked interrupted, usage kept")
    if not rerun:
        if selected_ok(ledger, case_id):
            return {"case_id": case_id, "outcome": "already selected", "api_attempts": 0}
        recovered = recover_unselected(ledger, case_id)
        if recovered:
            log(f"{case_id}: recovered completed attempt {recovered.name} (no API call)")
            return {"case_id": case_id, "outcome": "recovered", "api_attempts": 0, "attempt": recovered.name}
    # Without --rerun the bound counts every attempt of the case in this run; with --rerun it allows
    # max_attempts new ones. A new attempt is selected only if it completes.
    limit = (len(attempts_of(ledger, case_id)) + max_attempts) if rerun else max_attempts
    made, last_error = 0, None
    evidence = None
    while len(attempts_of(ledger, case_id)) < limit:
        ok, spent = cap.allows() if cap else (True, 0.0)
        if not ok:
            last_error = (f"spend cap ${cap.limit:g} reached (committed ${spent:.2f} incl. unknown-usage bounds "
                          "and in-flight reservations); no new attempt started")
            log(f"{case_id}: {last_error}")
            break
        if evidence is None:
            from campaign_agent.evidence import build_case_evidence
            evidence = build_case_evidence(case_id, data_dir)
        route = routing.route(evidence, policy, _attempt_meta(ledger, case_id), data_dir)
        def call_done(m, u, miss):
            if cap:
                cap.after_request(m, u)
            on_call(case_id, m, u, miss)
        res = run_attempt(ledger, case_id, data_dir, client=client, route=route, on_call=call_done,
                          before_call=cap.before_request if cap else None,
                          call_failed=(lambda: cap.after_request(None, None)) if cap else None)
        made += 1
        if res["status"] == "stopped":
            last_error = res["error"]
            log(f"{case_id}: {res['dir'].name} stopped by the spend cap before a request: {last_error}")
            break
        if res["status"] == "completed":
            log(f"{case_id}: {'rerun ' if rerun else ''}{res['dir'].name} completed and selected "
                f"[{route['model']}: {route['reason'][:80]}]")
            return {"case_id": case_id, "outcome": "rerun" if rerun else "completed", "api_attempts": made,
                    "attempt": res["dir"].name, "model": route["model"], "tier": route["tier"]}
        last_error = res["error"]
        log(f"{case_id}: {'rerun ' if rerun else ''}{res['dir'].name} {res['status']} [{route['model']}]: {last_error}")
    return {"case_id": case_id, "outcome": "needs attention", "api_attempts": made,
            "attempts_used": len(attempts_of(ledger, case_id)), "max_attempts": limit,
            "last_error": (("rerun failed; earlier selection kept: " if rerun else "")
                           + (last_error or "attempt limit reached on an earlier invocation"))}


def run(requests_path: Path, run_root: Path, run_id: str, resume: bool = False, output: Path | None = None,
        data_dir=None, client=None, workers: int = 1, max_attempts: int = 3, log=print,
        case_ids: list[str] | None = None, rerun: bool = False, policy: str | None = None,
        max_spend_usd: float | None = None, kind: str = "scored") -> dict:
    requests = load_requests(requests_path)  # before anything else, always the whole file
    all_ids = [r["case_id"] for r in requests]
    if case_ids is not None:
        unknown = [c for c in case_ids if c not in all_ids]
        dup = sorted({c for c in case_ids if case_ids.count(c) > 1})
        if unknown or dup or not case_ids:
            raise InputError(f"--case-id: not in {Path(requests_path).name}: {unknown}; repeated: {dup}"
                             if case_ids else "--case-id: no case IDs given")
    if rerun and case_ids is None:
        raise InputError("--rerun needs --case-id: name the requests to answer again")
    if policy is not None and policy not in routing.POLICIES:
        raise InputError(f"--model-policy must be one of {routing.POLICIES}")
    run_json = Path(run_root) / "run.json"
    planned = policy or (json.loads(run_json.read_text()).get("model_policy", "opus-only")
                         if run_json.is_file() else "opus-only")
    preflight_pricing(configured_models(planned))  # before any run directory or API call
    ledger = open_ledger(run_root, run_id, requests_path, resume, data_dir, policy, kind)
    policy = ledger.meta.get("model_policy", "opus-only")
    cap = SpendCap(ledger, max_spend_usd)
    gaps, lock = [], threading.Lock()

    def on_call(case_id, model, raw, cost_missing):
        if cost_missing:
            with lock:
                gaps.append({"case_id": case_id, "model": model, "usage": raw})
            log(f"PRICING GAP: {case_id} was answered by {model!r}, which has no configured price; its raw usage "
                "is kept in the trace and the usage report will be incomplete until the price is added")

    ids = [c for c in all_ids if case_ids is None or c in case_ids]  # request-file order
    go = lambda cid: run_case(ledger, cid, max_attempts, data_dir, client, on_call, log, rerun, policy, cap)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(go, ids))
    else:
        results = [go(cid) for cid in ids]

    if case_ids is None and kind == "scored":
        out = assemble_output(ledger, all_ids, output or REPO_ROOT / "output.csv")
    elif kind != "scored":
        out = {"written": False, "restricted": True, "path": None,
               "missing": [c for c in all_ids if not selected_ok(ledger, c)],
               "reason": f"{kind} run; output.csv is written only by the scored run"}
    else:
        out = {"written": False, "restricted": True, "path": str(output or REPO_ROOT / "output.csv"),
               "missing": [c for c in all_ids if not selected_ok(ledger, c)],
               "reason": "restricted to --case-id; output.csv is assembled only by an unrestricted run"}
    summary = {"run_id": ledger.run_id, "run_root": str(ledger.root), "requests": len(ids), "model_policy": policy,
               "max_spend_usd": max_spend_usd, "recorded_cost_usd": round(cap.recorded(), 4),
               "requests_in_file": len(all_ids), "restricted_to": ids if case_ids is not None else None,
               "results": results, "pricing_gaps": gaps,
               "needs_attention": [r for r in results if r["outcome"] == "needs attention"], "output": out}
    name = "batch_status.json" if case_ids is None else "batch_status_restricted.json"
    (ledger.root / name).write_text(_relative_paths(json.dumps(summary, indent=2, default=str)) + "\n")
    return summary


# --------------------------------------------------------------------------- output.csv

def _relative_paths(text: str) -> str:
    """Status files ship with the traces: write repository paths relative to the repository root."""
    return text.replace(str(REPO_ROOT) + "/", "")


def assemble_output(ledger: RunLedger, case_ids: list[str], output: Path) -> dict:
    """Write output.csv from the selected attempts, or leave it untouched and say why."""
    output = Path(output)
    sel = json.loads((ledger.root / "selection.json").read_text(encoding="utf-8"))
    missing = [c for c in case_ids if not selected_ok(ledger, c)]
    extra = sorted(set(sel.get("final", {})) - set(case_ids))
    if missing or extra or len(set(case_ids)) != len(case_ids):
        return {"written": False, "path": str(output), "missing": missing, "unexpected_selections": extra,
                "reason": "run incomplete; existing output.csv left untouched"}
    plans = []
    for cid in case_ids:
        rows = read_rows(ledger.root / sel["final"][cid] / "plan.csv")
        assert len(rows) == 1 and rows[0]["case_id"] == cid
        plans.append(rows[0])
    tmp = output.with_name(output.name + ".tmp")
    write_rows(tmp, plans)
    written = read_rows(tmp)  # also checks the published header
    problems = []
    if [r["case_id"] for r in written] != case_ids:
        problems.append("case order or coverage differs from the requests file")
    if len({r["case_id"] for r in written}) != len(written):
        problems.append("duplicate case_id")
    if written != plans:
        problems.append("a row differs from its selected plan.csv")
    # A second implementation of the hard rules (no code shared with the agent's pre-submit check).
    sys.path.insert(0, str(CODE_DIR / "evaluation"))
    import independent_check as ic
    root = Path(ledger.meta["data_dir"]) if ledger.meta.get("data_dir") else ic.DATASET
    reqs = {r["case_id"]: r for r in load_requests(ledger.root / ledger.meta["requests"])} \
        if ledger.meta.get("requests") else None
    failing = {r["case_id"]: [f"{x['rule']} {x['detail']}" for x in ic.check_row(json.loads(json.dumps(r)), root, reqs)
                              if not x["ok"]] for r in written}
    failing = {c: v for c, v in failing.items() if v}
    if failing:
        problems.append(f"independent rule check failed for {len(failing)} plan(s): "
                        + "; ".join(f"{c}: {v[0]}" for c, v in list(failing.items())[:5]))
    with tmp.open(encoding="utf-8", newline="") as fh:
        if fh.readline().rstrip("\n") != ",".join(HEADER):
            problems.append("header differs from the published header")
    if problems:
        tmp.unlink()
        return {"written": False, "path": str(output), "missing": [], "reason": "; ".join(problems)}
    os.replace(tmp, output)
    return {"written": True, "path": str(output), "rows": len(written), "missing": []}


def main(argv=None, client=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--requests", type=Path, default=DEFAULT_REQUESTS)
    ap.add_argument("--run-id", default="scored")
    ap.add_argument("--run-root", type=Path, help="default code/runs/<run-id>")
    ap.add_argument("--resume", action="store_true", help="continue an existing run with the same requests file")
    ap.add_argument("--output", type=Path, default=REPO_ROOT / "output.csv")
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-attempts", type=int, default=3, help="attempts per case across the whole run")
    ap.add_argument("--model-policy", choices=routing.POLICIES,
                    help="fresh run: opus-only (default) or tiered; a resume keeps the run's recorded policy")
    ap.add_argument("--max-spend-usd", type=float,
                    help="stop starting new attempts once this run's recorded cost reaches this amount")
    ap.add_argument("--kind", choices=("scored", "experiment"), default="scored",
                    help="experiment for canaries; output.csv is written only for scored runs")
    ap.add_argument("--rerun", action="store_true",
                    help="with --case-id: make a new attempt even if the case already has a selected one")
    ap.add_argument("--case-id", action="append", dest="case_ids",
                    help="process only this request (repeatable); the whole file is still validated and recorded")
    args = ap.parse_args(argv)
    root = args.run_root or CODE_DIR / "runs" / args.run_id
    log = lambda msg: print(msg, file=sys.stderr, flush=True)
    try:
        s = run(args.requests, root, args.run_id, args.resume, args.output, args.data_dir, client,
                args.workers, args.max_attempts, log, args.case_ids, args.rerun, args.model_policy,
                args.max_spend_usd, args.kind)
    except InputError as exc:
        log(f"REFUSED: {exc}")
        return 4
    out = s["output"]
    log(f"run {s['run_id']}: {s['requests']} requests; "
        + ", ".join(f"{k} {sum(r['outcome'] == k for r in s['results'])}" for k in
                    ("completed", "rerun", "recovered", "already selected", "needs attention")))
    for r in s["needs_attention"]:
        log(f"  NEEDS ATTENTION {r['case_id']}: {r['last_error']} ({r['attempts_used']}/{r['max_attempts']} attempts)")
    for g in s["pricing_gaps"]:
        log(f"  PRICING GAP {g['case_id']}: model {g['model']}")
    if out.get("restricted"):
        if s["restricted_to"] and args.rerun:
            log("rerun done; run an unrestricted --resume to rebuild output.csv from the selected attempts")
        log(f"restricted invocation: output.csv not assembled; {len(out['missing'])} of "
            f"{s['requests_in_file']} requests still have no selected attempt")
        return 2 if s["needs_attention"] else (3 if s["pricing_gaps"] else 0)
    if not out["written"]:
        log(f"output.csv NOT written ({out['reason']}); missing: {out['missing']}")
        return 2
    log(f"output.csv written: {out['path']} ({out['rows']} rows)")
    return 3 if s["pricing_gaps"] else 0


if __name__ == "__main__":
    sys.exit(main())
