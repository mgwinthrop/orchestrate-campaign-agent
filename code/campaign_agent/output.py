"""Turn an agent plan into the published output.csv row format."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from . import economics

HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]

_CREATIVE_KEYS = ("ad_variant_id", "element", "reference", "observation", "proposed_change", "reason", "source_id")
_COMPARISON_KEYS = ("status", "comparison_id", "arms", "varied", "held_fixed", "finding", "decision_rule",
                    "estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline")


def primary_metric(placement: dict, objective: str, unit: dict | None = None) -> dict:
    """The request's primary metric for one placement, named after the objective.

    net_value is observed contribution minus observed spend (see economics.py); ``unit`` holds
    the per-outcome value and incentive. Without a known value it is reported as unavailable.
    """
    if objective == "max_confirmed_outcomes":
        o = placement["primary_outcome"]
        return {"name": objective, "value": o["count"], "unit": "count", "status": o["status"]}
    if objective == "net_value":
        o = placement["primary_outcome"]
        if unit is None:
            return {"name": objective, "value": None, "unit": "USD", "status": "unavailable"}
        value = economics.net_value(o["count"], placement["spend_usd"], unit)
        return {"name": objective, "value": value, "unit": "USD",
                "status": o["status"] if value is not None or o["status"] != "confirmed" else "unavailable"}
    c = placement["cost_per_outcome"]
    return {"name": objective, "value": c["value"], "unit": c["unit"], "status": c["status"]}


def decision_metrics(evidence: dict, tolerances: list[dict] | None = None,
                     unit_economics: list[dict] | None = None) -> list[dict]:
    """Primary and secondary metrics for every bookable placement, computed from records.

    ``tolerances`` (from the agent) are attached to the matching placement's secondary
    metric as ``tolerance``; one for a placement with no entry gets an entry of its own.
    """
    rq = evidence["request"]
    out = []
    for p in evidence["placements"]:
        if not p["bookable"]:
            continue
        s = p["secondary"]
        unit = economics.unit_values(evidence, unit_economics, p["ad_id"], p["scope_id"]) \
            if rq["objective"] == "net_value" else None
        out.append({
            "ad_variant_id": p["ad_id"],
            "scope": {"scope_id": p["scope_id"]},
            "spend_usd": p["spend_usd"],
            "qualifying_outcomes": p["primary_outcome"]["count"],
            "primary": primary_metric(p, rq["objective"], unit),
            **({"unit_economics": unit} if unit else {}),
            "secondary": {"name": s["name"], "value": s["value"], "unit": s["unit"], "status": s["status"],
                          "operator": s["operator"], "limit": s["limit"], "meets_limit": s["meets_limit"],
                          "numerator": s["numerator"], "denominator": s["denominator"]},
        })
    for t in tolerances or []:
        tol = {k: t.get(k) for k in ("source_id", "denominator", "observed_numerator",
                                     "max_numerator_within_limit", "calculation")}
        entry = next((m for m in out if (m["ad_variant_id"], m["scope"]["scope_id"]) == (t["ad_variant_id"],
                                                                                         t["scope_id"])), None)
        if entry is None:
            entry = {"ad_variant_id": t["ad_variant_id"], "scope": {"scope_id": t["scope_id"]},
                     "secondary": {"name": rq["secondary_metric"], "operator": rq["secondary_operator"],
                                   "limit": rq["secondary_limit_pct"]}}
            out.append(entry)
        entry["secondary"]["tolerance"] = tol
    return out


def plan_to_row(plan: dict, evidence: dict) -> dict:
    return {
        "case_id": evidence["request"]["case_id"],
        "allocations_json": [{"ad_variant_id": a["ad_variant_id"], "scope": {"scope_id": a["scope_id"]},
                              "allocation_usd": a["allocation_usd"]} for a in plan["allocations"]],
        "unallocated_budget_usd": plan["unallocated_budget_usd"],
        "decision_metrics_json": decision_metrics(evidence, plan.get("secondary_tolerance"),
                                                  plan.get("unit_economics")),
        "creative_recommendations_json": [{k: c[k] for k in _CREATIVE_KEYS if k in c}
                                          for c in plan["creative_recommendations"]],
        "comparisons_json": [{k: c[k] for k in _COMPARISON_KEYS if k in c} for c in plan["comparisons"]],
        "evidence_refs_json": [{"source_id": r["source_id"], "detail": r["detail"]} for r in plan["evidence_refs"]],
        "rationale": plan["rationale"],
    }


def _cell(value):
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(HEADER)
        for r in rows:
            w.writerow([_cell(r[k]) for k in HEADER])


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != HEADER:
            raise ValueError(f"header mismatch in {path}: {reader.fieldnames}")
        return [{k: (json.loads(v) if k.endswith("_json") else v) for k, v in row.items()} for row in reader]
