"""Compare a paired canary run (e.g. the tiered model policy) with the saved Opus baseline. Offline.

    code/.venv/bin/python code/evaluation/canary.py \\
        --canary code/runs/<canary-run>/selection.json \\
        --baseline code/runs/scored-2026-12/selection.json [--report canary.md] [--json canary.json]

For every case in the canary run it reports, separately:
  quality  hard contract and evidence checks (verify.py, recomputed from the source records),
           the replay verdict, and agreement with the baseline decision (same funded lines,
           amounts within $1, same unallocated budget);
  cost     recorded estimated cost of every canary attempt for the case vs the baseline's
           selected attempt (calls with unknown usage are flagged, never counted as zero);
  time     elapsed seconds of the canary attempts vs the baseline attempt.

Gate: the lower-cost route may be expanded only if every canary case answered by the
lower-cost model has zero hard-check failures and a PASS replay, and no case needed escalation.
A decision that differs from the baseline is reported for review; it is not a failure by
itself, because the baseline is not ground truth.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import replay as rp  # noqa: E402
import usage_report as ur  # noqa: E402
import independent_check as ic  # noqa: E402
from campaign_agent.output import read_rows  # noqa: E402


def _attempts(root: Path, case_id: str) -> list[tuple[Path, dict]]:
    return [(d, json.loads((d / "attempt.json").read_text(encoding="utf-8")))
            for d in sorted((root / case_id).glob("attempt_*")) if (d / "attempt.json").is_file()]


def _elapsed(d: Path, meta: dict) -> float | None:
    if meta.get("elapsed_s") is not None:
        return meta["elapsed_s"]
    t = d / "trace.jsonl"
    if not t.is_file():
        return None
    return round(sum(json.loads(l).get("seconds") or 0 for l in t.read_text(encoding="utf-8").splitlines()
                     if l.strip() and json.loads(l).get("type") == "model_call"), 2)


def _cost(d: Path) -> float | None:
    u = d / "usage.json"
    return json.loads(u.read_text(encoding="utf-8")).get("estimated_cost_usd") if u.is_file() else None


def _decision(row: dict) -> dict:
    return {"lines": sorted((a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2))
                            for a in row["allocations_json"]),
            "unallocated": round(float(row["unallocated_budget_usd"]), 2)}


def _agree(a: dict, b: dict) -> bool:
    if a["unallocated"] != b["unallocated"] or len(a["lines"]) != len(b["lines"]):
        return False
    return all(x[:2] == y[:2] and abs(x[2] - y[2]) <= 1.0 for x, y in zip(a["lines"], b["lines"]))


def compare(canary_selection: Path, baseline_selection: Path, data_dir=None) -> dict:
    from campaign_agent.verify import verify_row
    can_sel = json.loads(Path(canary_selection).read_text(encoding="utf-8"))
    base_sel = json.loads(Path(baseline_selection).read_text(encoding="utf-8"))
    can_root, base_root = Path(canary_selection).parent, Path(baseline_selection).parent
    requests = (can_root / can_sel["requests"]).resolve() if can_sel.get("requests") else None
    cases = sorted({p.name for p in can_root.glob("case_*") if p.is_dir()}, key=lambda c: int(c.split("_")[1]))
    out = []
    for c in cases:
        atts = _attempts(can_root, c)
        tiers = [((m.get("route") or {}).get("tier"), m.get("model_requested"), m.get("status")) for _, m in atts]
        lost = [d.name for d, _ in atts if (d / "trace.jsonl").is_file() and ur.lost_call(
            [json.loads(l) for l in (d / "trace.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()],
            Path(data_dir) if data_dir else HERE.parents[1] / "dataset")]
        sel = can_sel.get("final", {}).get(c)
        rec = {"case_id": c, "attempts": [{"attempt": d.name, "tier": t, "model": m, "status": s}
                                          for (d, _), (t, m, s) in zip(atts, tiers)],
               "escalated": any(t == "escalated" for t, _, _ in tiers),
               "selected": sel, "unknown_usage_attempts": lost}
        costs = [_cost(d) for d, _ in atts]
        rec["canary_cost_usd"] = None if None in costs or lost else round(sum(costs), 6)
        times = [_elapsed(d, m) for d, m in atts]
        rec["canary_elapsed_s"] = None if None in times else round(sum(times), 2)
        if sel:
            row = read_rows(can_root / sel / "plan.csv")[0]
            hard = [ch for ch in verify_row(row, data_dir) if not ch["ok"]]
            hard += [{"check": f"independent {r['rule']}", "detail": r["detail"]}
                     for r in ic.check_plan_csv(can_root / sel / "plan.csv", Path(data_dir) if data_dir else ic.DATASET)
                     if not r["ok"]]
            v = rp.replay(c, can_root / sel, data_dir, requests)
            rec.update(selected_model=dict(zip([d.name for d, _ in atts], [m for _, m, _ in tiers])).get(Path(sel).name),
                       selected_tier=dict(zip([d.name for d, _ in atts], [t for t, _, _ in tiers])).get(Path(sel).name),
                       hard_failures=[f"{ch['check']}: {ch['detail']}" for ch in hard], replay=v["status"])
            base = base_sel.get("final", {}).get(c)
            if base:
                brow = read_rows(base_root / base / "plan.csv")[0]
                bd = base_root / base
                rec.update(baseline_attempt=base, decision_agrees=_agree(_decision(row), _decision(brow)),
                           canary_decision=_decision(row), baseline_decision=_decision(brow),
                           baseline_cost_usd=_cost(bd),
                           baseline_elapsed_s=_elapsed(bd, json.loads((bd / "attempt.json").read_text(encoding="utf-8"))))
        else:
            rec.update(hard_failures=["no selected plan"], replay="incomplete")
        out.append(rec)
    cheap = [r for r in out if r.get("selected_tier") == "lower-cost" or
             any(a["tier"] == "lower-cost" for a in r["attempts"])]
    blocking = [r["case_id"] for r in cheap if r["hard_failures"] or r["replay"] != "pass" or r["escalated"]]
    def tot(k):
        vals = [r.get(k) for r in out]
        return None if any(v is None for v in vals) else round(sum(vals), 4)
    return {"canary": str(canary_selection), "baseline": str(baseline_selection), "cases": out,
            "lower_cost_cases": [r["case_id"] for r in cheap],
            "gate": {"expand_lower_cost_route": bool(cheap) and not blocking, "blocking_cases": blocking,
                     "rule": "zero hard-check failures, PASS replay and no escalation on every lower-cost case"},
            "quality": {"hard_failures": sum(bool(r["hard_failures"]) for r in out),
                        "replay_pass": sum(r["replay"] == "pass" for r in out),
                        "decision_agrees": sum(bool(r.get("decision_agrees")) for r in out),
                        "decision_differs": [r["case_id"] for r in out if r.get("decision_agrees") is False]},
            "cost": {"canary_usd": tot("canary_cost_usd"), "baseline_usd": tot("baseline_cost_usd")},
            "time": {"canary_s": tot("canary_elapsed_s"), "baseline_s": tot("baseline_elapsed_s")}}


def render(r: dict) -> str:
    g, q, c, t = r["gate"], r["quality"], r["cost"], r["time"]
    out = ["# Canary comparison", "", f"- Canary: `{r['canary']}`; baseline: `{r['baseline']}`",
           f"- **Gate:** {'expand the lower-cost route' if g['expand_lower_cost_route'] else 'do NOT expand'} "
           f"({g['rule']}); blocking cases: {g['blocking_cases'] or 'none'}", "",
           "## Quality", "", f"- Hard-check failures: {q['hard_failures']}; replay PASS: {q['replay_pass']}/{len(r['cases'])}",
           f"- Decision agrees with baseline: {q['decision_agrees']}/{len(r['cases'])}; differs: {q['decision_differs'] or 'none'}",
           "", "## Cost (recorded estimates)", "", f"- Canary ${c['canary_usd']}; baseline ${c['baseline_usd']}",
           "", "## Elapsed time", "", f"- Canary {t['canary_s']} s; baseline {t['baseline_s']} s", "",
           "## Cases", "", "| case | attempts (tier/model/status) | hard failures | replay | agrees | canary $ | baseline $ | canary s | baseline s |",
           "|---|---|---|---|---|---|---|---|---|"]
    for x in r["cases"]:
        out.append(f"| {x['case_id']} | " + "; ".join(f"{a['attempt']} {a['tier']}/{a['model']}/{a['status']}" for a in x["attempts"])
                   + f" | {len(x['hard_failures'])} | {x['replay']} | {x.get('decision_agrees')} | {x['canary_cost_usd']} | "
                   f"{x.get('baseline_cost_usd')} | {x['canary_elapsed_s']} | {x.get('baseline_elapsed_s')} |")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--canary", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--data-dir", type=Path)
    a = ap.parse_args(argv)
    r = compare(a.canary, a.baseline, a.data_dir)
    if a.report:
        a.report.write_text(render(r), encoding="utf-8")
    if a.json:
        a.json.write_text(json.dumps(r, indent=2, default=str), encoding="utf-8")
    print(f"gate: {'EXPAND' if r['gate']['expand_lower_cost_route'] else 'DO NOT EXPAND'}; quality {r['quality']}; "
          f"cost {r['cost']}; time {r['time']}")
    return 0 if r["gate"]["expand_lower_cost_route"] else 1


if __name__ == "__main__":
    sys.exit(main())
