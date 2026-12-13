"""Compare computed evidence with a worked plan in dataset/sample_output.csv.

Run only after the evidence has been built; nothing here feeds back into the
evidence or decision logic.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from . import data


def load_sample_plan(case_id: str, data_dir: Path | None = None) -> dict | None:
    path = data.dataset_dir(data_dir) / "sample_output.csv"
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["case_id"] == case_id:
                return {k: (json.loads(v) if k.endswith("_json") else v) for k, v in row.items()}
    return None


def _close(a, b, tol=0.01) -> bool:
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= tol


def compare(evidence: dict, plan: dict) -> list[dict]:
    """Return one check per comparable item: {check, ok, ours, sample}."""
    checks: list[dict] = []
    placements = {(p["ad_id"], p["scope_id"]): p for p in evidence["placements"]}
    scopes = {s["scope_id"]: s for s in evidence["scopes"]}

    for m in plan["decision_metrics_json"]:
        key = (m["ad_variant_id"], m["scope"]["scope_id"])
        label = f"{key[0]} @ {key[1]}"
        p = placements.get(key)
        if p is None:
            checks.append({"check": f"{label} present", "ok": False, "ours": None, "sample": "listed"})
            continue
        sp, ss = m["primary"], m["secondary"]
        ours_p = p["cost_per_outcome"]
        checks.append({"check": f"{label} cost_per_outcome",
                       "ok": _close(ours_p["value"], sp["value"]) and ours_p["status"] == sp["status"],
                       "ours": (ours_p["value"], ours_p["status"]), "sample": (sp["value"], sp["status"])})
        if "qualifying_outcomes" in m:
            checks.append({"check": f"{label} qualifying_outcomes",
                           "ok": p["primary_outcome"]["count"] == m["qualifying_outcomes"],
                           "ours": p["primary_outcome"]["count"], "sample": m["qualifying_outcomes"]})
        if "spend_usd" in m:
            checks.append({"check": f"{label} spend_usd", "ok": _close(p["spend_usd"], m["spend_usd"]),
                           "ours": p["spend_usd"], "sample": m["spend_usd"]})
        ours_s = p["secondary"]
        checks.append({"check": f"{label} {ss['name']}",
                       "ok": (_close(ours_s["value"], ss["value"]) and ours_s["status"] == ss["status"]
                              and ours_s["meets_limit"] == ss["meets_limit"]),
                       "ours": (ours_s["value"], ours_s["status"], ours_s["meets_limit"]),
                       "sample": (ss["value"], ss["status"], ss["meets_limit"])})

    # The sample's allocations must sit in bookable scopes and within our capacity.
    per_scope = {c["scope_id"]: c for c in evidence["capacity"]["per_scope"]}
    for a in plan["allocations_json"]:
        sid = a["scope"]["scope_id"]
        cap = per_scope.get(sid)
        checks.append({"check": f"allocation {a['ad_variant_id']} @ {sid} is bookable",
                       "ok": scopes.get(sid, {}).get("bookable") is True,
                       "ours": scopes.get(sid, {}).get("bookable"), "sample": True})
        checks.append({"check": f"allocation {a['ad_variant_id']} @ {sid} matches best fundable ad",
                       "ok": bool(cap) and cap["best_fundable_ad"] == a["ad_variant_id"],
                       "ours": cap and cap["best_fundable_ad"], "sample": a["ad_variant_id"]})
        checks.append({"check": f"allocation {a['ad_variant_id']} @ {sid} amount",
                       "ok": bool(cap) and _close(cap["supportable_usd"], a["allocation_usd"]),
                       "ours": cap and cap["supportable_usd"], "sample": a["allocation_usd"]})
    checks.append({"check": "unallocated_budget_usd",
                   "ok": _close(evidence["capacity"]["left_unallocated_usd"], plan["unallocated_budget_usd"]),
                   "ours": evidence["capacity"]["left_unallocated_usd"],
                   "sample": float(plan["unallocated_budget_usd"])})

    # Every source the sample cites should be reachable from our evidence.
    ours_ids = _all_source_ids(evidence)
    missing = [r["source_id"] for r in plan["evidence_refs_json"] if r["source_id"] not in ours_ids]
    checks.append({"check": "sample evidence_refs reachable", "ok": not missing,
                   "ours": f"{len(ours_ids)} ids", "sample": missing or "all present"})
    return checks


def _all_source_ids(evidence: dict) -> set[str]:
    ids = {evidence["request"]["source_id"]}
    ids |= {s["scope_id"] for s in evidence["scopes"]}
    ids |= {l["limit_id"] for l in evidence["ad_limits"]}
    for d in evidence["deliveries"]:
        ids.add(d["delivery_id"])
        ids |= {x for x in (d["primary_outcome"]["report_id"], d["secondary"]["report_id"]) if x}
        ids |= {f["report_id"] for f in d["funnel"].values()}
        ids |= {a["comparison_id"] for a in d["ab_test_arms"]}
        ids |= set(d["video_segment_ids"])
    return ids
