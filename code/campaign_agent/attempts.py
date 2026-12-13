"""One attempt of one request inside a run ledger, plus the resume rules.

Shared by run_case.py (one case) and main.py (the scored batch), so both record attempts
the same way:

- run_attempt makes a new attempt directory and runs the agent through its API client. It
  writes plan.csv, plan.json and usage.json, marks the attempt completed and selects it as
  the request's final attempt. A failed attempt keeps its trace and usage.json and is
  marked "error". An interruption (KeyboardInterrupt, SystemExit) is marked "interrupted",
  with usage taken from the trace, and is re-raised.
- Selection rule: the latest completed attempt with a valid plan for the case is final.
- selected_ok tells whether a case already has a valid final attempt (resume skips it).
- recover_unselected handles a run that stopped after an attempt was completed but before it
  was selected. It selects that attempt under the same rule, with no API call.
- settle_running marks attempts left "running" by a killed process as interrupted and
  writes their usage.json from the trace, so their usage is kept and nothing is re-run in them.
"""

from __future__ import annotations

import json
from pathlib import Path

from .run_record import RunLedger

_TOKENS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")


def _meta(d: Path) -> dict:
    return json.loads((Path(d) / "attempt.json").read_text(encoding="utf-8"))


def usage_from_trace(trace: Path) -> dict:
    """Usage totals rebuilt from a trace's model_call events (raw usage per call)."""
    u = {"model_calls": 0, **{k: 0 for k in _TOKENS}, "models": {}, "from_trace": True}
    if not Path(trace).is_file():
        return dict(u, missing_trace=True)
    for line in Path(trace).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("type") != "model_call":
            continue
        u["model_calls"] += 1
        for k in _TOKENS:
            u[k] += (e.get("usage") or {}).get(k) or 0
        u["models"][e.get("model")] = u["models"].get(e.get("model"), 0) + 1
    return u


def plan_valid(d: Path, case_id: str) -> bool:
    """A completed attempt whose plan.csv holds exactly one row, for this case."""
    from .output import read_rows
    d = Path(d)
    try:
        meta = _meta(d)
        rows = read_rows(d / "plan.csv")
    except Exception:
        return False
    return (meta.get("case_id") == case_id and meta.get("status") == "completed"
            and (d / "plan.json").is_file() and len(rows) == 1 and rows[0]["case_id"] == case_id)


def attempts_of(ledger: RunLedger, case_id: str) -> list[Path]:
    case_dir = ledger.root / case_id
    return sorted(p for p in case_dir.glob("attempt_*") if (p / "attempt.json").is_file()) if case_dir.is_dir() else []


def selected_ok(ledger: RunLedger, case_id: str) -> bool:
    sel = json.loads((ledger.root / "selection.json").read_text(encoding="utf-8"))
    rel = sel.get("final", {}).get(case_id)
    if not rel:
        return False
    d = ledger.root / rel
    return d.is_dir() and _meta(d).get("run_id") == ledger.run_id and plan_valid(d, case_id)


def settle_running(ledger: RunLedger, case_id: str) -> list[Path]:
    """Mark attempts a killed process left 'running' as interrupted; keep their usage."""
    settled = []
    for d in attempts_of(ledger, case_id):
        if _meta(d).get("status") == "running":
            if not (d / "usage.json").is_file():
                (d / "usage.json").write_text(json.dumps(usage_from_trace(d / "trace.jsonl"), indent=2) + "\n")
            RunLedger.finish_attempt(d, "interrupted", "process stopped while the attempt was running")
            settled.append(d)
    return settled


def recover_unselected(ledger: RunLedger, case_id: str) -> Path | None:
    """Select the latest completed, valid attempt if a stop left it unselected. No API call."""
    valid = [d for d in attempts_of(ledger, case_id) if plan_valid(d, case_id)]
    if not valid:
        return None
    ledger.select_final(case_id, valid[-1])
    return valid[-1]


def _summary(usage: dict | None) -> dict | None:
    if not usage:
        return None
    total = sum(usage.get(k) or 0 for k in _TOKENS)
    return {"model_calls": usage.get("model_calls"), "total_tokens": total,
            "models_answered": usage.get("models"), "estimated_cost_usd": usage.get("estimated_cost_usd"),
            "cost_missing": usage.get("cost_missing") or []}


def _record(d: Path, t0: float, usage: dict | None) -> None:
    import time
    from . import pricing
    s = _summary(usage)
    answered = list((s or {}).get("models_answered") or {})
    RunLedger.annotate_attempt(d, elapsed_s=round(time.time() - t0, 2), usage_summary=s,
                               prices_usd_per_mtok={m: pricing.PRICES.get(m) for m in answered},
                               prices_as_of=pricing.PRICES_AS_OF)


def run_attempt(ledger: RunLedger, case_id: str, data_dir=None, client=None, on_call=None,
                route: dict | None = None, before_call=None, call_failed=None) -> dict:
    """Run one new attempt. Returns {"dir", "status", "usage", "error"}.

    ``route`` (from campaign_agent.routing) chooses the model and effort and is recorded in
    attempt.json with the prices, elapsed time and usage summary. Without it the agent's default
    model is used and recorded as the opus-only route.
    """
    import time
    from . import pricing
    from .agent import EFFORT, MODEL, AgentRunError, run_agent  # needs the anthropic SDK (or a client double)
    from .output import plan_to_row, write_rows

    route = route or {"policy": "opus-only", "model": MODEL, "effort": EFFORT, "tier": "baseline",
                      "reason": "opus-only policy", "signals": []}
    d = ledger.new_attempt(case_id)
    RunLedger.annotate_attempt(d, route=route, model_requested=route["model"],
                               price_requested_usd_per_mtok=pricing.PRICES.get(route["model"]))
    t0 = time.time()
    try:
        result = run_agent(case_id, d, data_dir, client=client, on_call=on_call,
                           model=route["model"], effort=route["effort"],
                           before_call=before_call, call_failed=call_failed)
        row = plan_to_row(result["plan"], result["tools"].evidence)
        write_rows(d / "plan.csv", [row])
        (d / "plan.json").write_text(json.dumps(result["plan"], indent=2, ensure_ascii=False) + "\n")
        (d / "usage.json").write_text(json.dumps(result["usage"], indent=2) + "\n")
    except AgentRunError as exc:
        (d / "usage.json").write_text(json.dumps(exc.usage, indent=2) + "\n")
        msg = str(exc)
        status = ("rejected" if msg.startswith("PlanRejected") else
                  "stopped" if msg.startswith("SpendCapReached") else "error")
        _record(d, t0, exc.usage)
        RunLedger.finish_attempt(d, status, str(exc))
        return {"dir": d, "status": status, "usage": exc.usage, "error": str(exc)}
    except Exception as exc:  # e.g. writing the plan failed after the agent finished
        if not (d / "usage.json").is_file():
            (d / "usage.json").write_text(json.dumps(usage_from_trace(d / "trace.jsonl"), indent=2) + "\n")
        RunLedger.finish_attempt(d, "error", repr(exc))
        return {"dir": d, "status": "error", "usage": None, "error": repr(exc)}
    except BaseException as exc:
        if not (d / "usage.json").is_file():
            (d / "usage.json").write_text(json.dumps(usage_from_trace(d / "trace.jsonl"), indent=2) + "\n")
        RunLedger.finish_attempt(d, "interrupted", repr(exc))
        raise
    _record(d, t0, result["usage"])
    RunLedger.finish_attempt(d, "completed")
    ledger.select_final(case_id, d)
    return {"dir": d, "status": "completed", "usage": result["usage"], "error": None}
