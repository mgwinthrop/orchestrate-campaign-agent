"""Evidence retrieval for one marketing request.

Starting from the request row, trace every delivery in the case's scopes to its
audience/placement (scope), ad, outcome reports, secondary reports, ad limits,
A/B test arms, and video segments, applying the request's ``as_of`` cutoff.

Missing evidence is never collapsed into zero:

* ``status = "confirmed"``   a settled count exists at the cutoff (may be 0).
* ``status = "pending"``     the latest report at the cutoff has no count yet
                             and carries a ``settles_on`` date.
* ``status = "unavailable"`` no report at the cutoff, or the rate/cost has a
                             zero denominator, so no value can be computed.

Eligibility is always taken from the delivery's own ``scope_id`` row in
``case_scopes``. It is never inferred from city, region, or any other
descriptive column, because one city can hold several scopes with different
audiences and different eligibility.
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from pathlib import Path

from . import data

CONFIRMED, PENDING, UNAVAILABLE = "confirmed", "pending", "unavailable"
_STATUS_RANK = {CONFIRMED: 0, PENDING: 1, UNAVAILABLE: 2}


def _num(value: str | None) -> float | None:
    value = (value or "").strip()
    return float(value) if value else None


def _r2(value: float | None) -> float | None:
    return None if value is None else round(value, 2)


def _meets(value: float | None, operator: str, limit: float | None) -> bool | None:
    if value is None or limit is None:
        return None
    ops = {
        "<=": value <= limit,
        "<": value < limit,
        ">=": value >= limit,
        ">": value > limit,
        "==": value == limit,
    }
    if operator not in ops:
        raise ValueError(f"Unsupported secondary operator {operator!r}")
    return ops[operator]


def _worst(*statuses: str) -> str:
    return max(statuses, key=_STATUS_RANK.__getitem__)


# --------------------------------------------------------------------------- #
# Request
# --------------------------------------------------------------------------- #


def parse_request(row: dict) -> dict:
    return {
        "source_id": row["case_id"],
        "case_id": row["case_id"],
        "campaign_id": row["campaign_id"],
        "question": row["question"],
        "as_of": row["as_of"],
        "decision_deadline": row["decision_deadline"] or None,
        "budget_usd": _num(row["budget_usd"]),
        "objective": row["objective"],
        "success_event": row["success_event"],
        "outcome_value_usd": _num(row.get("outcome_value_usd")),
        "incentive_cost_usd": _num(row.get("incentive_cost_usd")),
        "secondary_metric": row["secondary_metric"],
        "secondary_operator": row["secondary_operator"],
        "secondary_limit_pct": _num(row["secondary_limit_pct"]),
        "request_file": row.get("_source_file"),
    }


# --------------------------------------------------------------------------- #
# Report snapshots
# --------------------------------------------------------------------------- #


def _latest_at_cutoff(rows: list[sqlite3.Row], as_of: str) -> tuple[sqlite3.Row | None, list[str]]:
    """Latest snapshot reported on or before ``as_of``; also the IDs hidden by the cutoff."""
    visible = [r for r in rows if r["reported_on"] <= as_of]
    hidden = [r["report_id"] for r in rows if r["reported_on"] > as_of]
    latest = max(visible, key=lambda r: r["reported_on"]) if visible else None
    return latest, hidden


def _outcome_evidence(rows: list[sqlite3.Row], event: str, as_of: str) -> dict:
    latest, hidden = _latest_at_cutoff([r for r in rows if r["event"] == event], as_of)
    if latest is None:
        return {
            "event": event, "count": None, "status": UNAVAILABLE, "report_id": None,
            "reported_on": None, "settles_on": None, "measurement_definition": None,
            "hidden_after_cutoff": hidden,
        }
    status = CONFIRMED if latest["count"] is not None else PENDING
    return {
        "event": event,
        "count": latest["count"],
        "status": status,
        "report_id": latest["report_id"],
        "reported_on": latest["reported_on"],
        "settles_on": latest["settles_on"],
        "measurement_definition": latest["measurement_definition"],
        "hidden_after_cutoff": hidden,
    }


def _secondary_evidence(rows: list[sqlite3.Row], request: dict) -> dict:
    metric, as_of = request["secondary_metric"], request["as_of"]
    latest, hidden = _latest_at_cutoff([r for r in rows if r["metric"] == metric], as_of)
    base = {
        "name": metric,
        "unit": "percent",
        "operator": request["secondary_operator"],
        "limit": request["secondary_limit_pct"],
        "hidden_after_cutoff": hidden,
    }
    if latest is None:
        return {**base, "numerator": None, "denominator": None, "value": None,
                "status": UNAVAILABLE, "meets_limit": None, "report_id": None,
                "reported_on": None, "settles_on": None, "window_days": None}
    num, den = latest["numerator"], latest["denominator"]
    if num is None:
        status, value = PENDING, None
    elif not den:
        status, value = UNAVAILABLE, None  # zero denominator: rate undefined
    else:
        status, value = CONFIRMED, 100.0 * num / den
    return {
        **base,
        "numerator": num,
        "denominator": den,
        "value": _r2(value),
        "status": status,
        "meets_limit": _meets(value, base["operator"], base["limit"]),
        "report_id": latest["report_id"],
        "reported_on": latest["reported_on"],
        "settles_on": latest["settles_on"],
        "window_days": latest["window_days"],
    }


def _cost_per_outcome(spend: float, outcome: dict) -> dict:
    if outcome["status"] != CONFIRMED:
        return {"value": None, "unit": "USD", "status": outcome["status"]}
    if outcome["count"] == 0:
        # Measured zero outcomes: cost per outcome is undefined, not zero.
        return {"value": None, "unit": "USD", "status": UNAVAILABLE,
                "note": "zero confirmed outcomes"}
    return {"value": _r2(spend / outcome["count"]), "unit": "USD", "status": CONFIRMED}


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #


def _rows_by_delivery(conn, table: str, delivery_ids: list[str], order: str) -> dict[str, list]:
    if not delivery_ids:
        return {}
    marks = ",".join("?" * len(delivery_ids))
    out: dict[str, list] = defaultdict(list)
    sql = f"SELECT * FROM {table}.{table} WHERE delivery_id IN ({marks}) ORDER BY {order}"
    for row in conn.execute(sql, delivery_ids):
        out[row["delivery_id"]].append(row)
    return out


def build_case_evidence(case_id: str, data_dir: str | Path | None = None) -> dict:
    """Return the cutoff-filtered evidence needed for one funding decision."""
    root = data.dataset_dir(data_dir)
    request = parse_request(data.load_request(root, case_id))
    as_of = request["as_of"]
    conn = data.open_dataset(root)
    try:
        return _build(conn, request, as_of)
    finally:
        conn.close()


def _build(conn: sqlite3.Connection, request: dict, as_of: str) -> dict:
    scopes = {
        r["scope_id"]: dict(r)
        for r in conn.execute(
            "SELECT * FROM case_scopes.case_scopes WHERE case_id = ? ORDER BY scope_id",
            (request["case_id"],),
        )
    }
    for s in scopes.values():
        s["source_id"] = s["scope_id"]
        s["bookable"] = s["eligible"] == 1

    scope_ids = list(scopes)
    marks = ",".join("?" * len(scope_ids)) or "NULL"
    delivery_rows = list(conn.execute(
        f"""SELECT d.*, a.ad_source, a.campaign_id AS ad_campaign_id, a.cta, a.media_path, a.ad_copy
            FROM delivery_report.delivery_report d
            LEFT JOIN ads.ads a ON a.ad_id = d.ad_id
            WHERE d.scope_id IN ({marks})
            ORDER BY d.scope_id, d.ad_id, d.delivery_date, d.delivery_id""",
        scope_ids,
    ))

    excluded: list[dict] = []
    in_window = []
    for d in delivery_rows:
        if d["delivery_date"] > as_of:
            excluded.append({"source_id": d["delivery_id"], "reason": f"delivered {d['delivery_date']}, after as_of"})
        else:
            in_window.append(d)

    ids = [d["delivery_id"] for d in in_window]
    outcomes = _rows_by_delivery(conn, "outcome_reports", ids, "reported_on")
    secondaries = _rows_by_delivery(conn, "secondary_reports", ids, "reported_on")
    segments = _rows_by_delivery(conn, "video_segment_metrics", ids, "segment_start_ms")
    arms = _rows_by_delivery(conn, "ab_tests", ids, "comparison_id, arm_id")

    deliveries = []
    for d in in_window:
        scope = scopes[d["scope_id"]]
        did = d["delivery_id"]
        outcome = _outcome_evidence(outcomes.get(did, []), request["success_event"], as_of)
        funnel = {}
        for r in outcomes.get(did, []):
            if r["stage"] == "funnel" and r["reported_on"] <= as_of:
                funnel[r["event"]] = {"count": r["count"], "report_id": r["report_id"],
                                      "status": CONFIRMED if r["count"] is not None else PENDING}
        for r in outcomes.get(did, []):
            if r["reported_on"] > as_of:
                excluded.append({"source_id": r["report_id"], "reason": f"reported {r['reported_on']}, after as_of"})
        for r in secondaries.get(did, []):
            if r["reported_on"] > as_of:
                excluded.append({"source_id": r["report_id"], "reason": f"reported {r['reported_on']}, after as_of"})
        deliveries.append({
            "delivery_id": did,
            "scope_id": d["scope_id"],
            "ad_id": d["ad_id"],
            "ad_source": d["ad_source"],
            "delivery_date": d["delivery_date"],
            "impressions": d["impressions"],
            "clicks": d["clicks"],
            "spend_usd": d["spend_usd"],
            "audience": {k: scope[k] for k in ("country", "region", "audience", "age_band",
                                               "language", "platform", "channel", "device", "os")},
            # Eligibility comes from this delivery's own scope row only.
            "bookable": scope["bookable"],
            "eligibility_source_id": scope["scope_id"],
            "primary_outcome": outcome,
            "cost_per_outcome": _cost_per_outcome(d["spend_usd"], outcome),
            "funnel": funnel,
            "secondary": _secondary_evidence(secondaries.get(did, []), request),
            "ab_test_arms": [
                {"comparison_id": a["comparison_id"], "arm_id": a["arm_id"],
                 "changed_element": a["changed_element"], "held_fixed": a["held_fixed"],
                 "reported_on": a["reported_on"], "visible_at_cutoff": a["reported_on"] <= as_of}
                for a in arms.get(did, [])
            ],
            "video_segment_ids": [s["segment_report_id"] for s in segments.get(did, [])
                                  if s["reported_on"] <= as_of],
            "video_segments": [dict(s) for s in segments.get(did, []) if s["reported_on"] <= as_of],
            "creative": {"ad_copy": d["ad_copy"], "cta": d["cta"], "media_path": d["media_path"] or None},
        })
        for a in arms.get(did, []):
            if a["reported_on"] > as_of:
                excluded.append({"source_id": a["comparison_id"], "reason": f"reported {a['reported_on']}, after as_of"})
        for s in segments.get(did, []):
            if s["reported_on"] > as_of:
                excluded.append({"source_id": s["segment_report_id"], "reason": f"reported {s['reported_on']}, after as_of"})

    ad_limits = _ad_limits(conn, scope_ids, as_of, excluded)
    placements = _placements(deliveries, request)
    capacity = _capacity(request, scopes, placements, ad_limits)
    return {
        "request": request,
        "scopes": list(scopes.values()),
        "deliveries": deliveries,
        "placements": placements,
        "ad_limits": ad_limits,
        "capacity": capacity,
        "comparisons": _comparisons(conn, deliveries, request),
        "scope_reports": _scope_reports(scopes, deliveries, capacity, excluded),
        "excluded_after_cutoff": excluded,
    }


# Creative attributes that a comparison can hold fixed or vary, read from records, not from prose.
_ARM_ATTRIBUTES = {
    "scope (market, audience, placement)": lambda d: d["scope_id"],
    "ad copy": lambda d: d["creative"]["ad_copy"],
    "CTA label": lambda d: d["creative"]["cta"],
    "media attachment": lambda d: d["creative"]["media_path"],
    "delivery date": lambda d: d["delivery_date"],
}


def _comparisons(conn, deliveries: list[dict], request: dict) -> list[dict]:
    """Completed A/B comparisons that touch the case's deliveries, visible at the cutoff.

    Each arm pools its assigned deliveries. ``record_diff`` is computed from the
    delivery and ad records themselves, so it can be checked against the
    comparison's own ``held_fixed`` / ``changed_element`` prose.
    """
    as_of = request["as_of"]
    by_id = {d["delivery_id"]: d for d in deliveries}
    comparison_ids = sorted({a["comparison_id"] for d in deliveries for a in d["ab_test_arms"]
                             if a["visible_at_cutoff"]})
    out = []
    for cid in comparison_ids:
        rows = list(conn.execute(
            "SELECT * FROM ab_tests.ab_tests WHERE comparison_id = ? ORDER BY arm_id, delivery_id", (cid,)))
        arms: dict[str, list] = defaultdict(list)
        for r in rows:
            arms[r["arm_id"]].append(r)
        arm_out = []
        for arm_id, arm_rows in arms.items():
            ds = [by_id[r["delivery_id"]] for r in arm_rows if r["delivery_id"] in by_id]
            missing = [r["delivery_id"] for r in arm_rows if r["delivery_id"] not in by_id]
            pooled = _placements(ds, request)[0] if len({(d["ad_id"], d["scope_id"]) for d in ds}) == 1 else None
            arm_out.append({
                "arm_id": arm_id,
                "delivery_ids": [r["delivery_id"] for r in arm_rows],
                "deliveries_outside_case": missing,
                "ad_ids": sorted({d["ad_id"] for d in ds}),
                "scope_ids": sorted({d["scope_id"] for d in ds}),
                "assignment_method": arm_rows[0]["assignment_method"],
                "changed_element": arm_rows[0]["changed_element"],
                "held_fixed": arm_rows[0]["held_fixed"],
                "reported_on": max(r["reported_on"] for r in arm_rows),
                "spend_usd": pooled and pooled["spend_usd"],
                "qualifying_outcomes": pooled and pooled["primary_outcome"]["count"],
                "primary_status": pooled and pooled["primary_outcome"]["status"],
                "cost_per_outcome": pooled and pooled["cost_per_outcome"],
                "secondary": pooled and pooled["secondary"],
                "source_ids": ([r["delivery_id"] for r in arm_rows] + (pooled["source_ids"] if pooled else [])),
            })
        arm_deliveries = [[by_id[i] for i in a["delivery_ids"] if i in by_id] for a in arm_out]
        record_diff = {"held_fixed": [], "varied": []}
        if all(arm_deliveries):
            for name, get in _ARM_ATTRIBUTES.items():
                values = {get(d) for ds in arm_deliveries for d in ds}
                record_diff["varied" if len(values) > 1 else "held_fixed"].append(name)
            spends = {a["spend_usd"] for a in arm_out}
            record_diff["varied" if len(spends) > 1 else "held_fixed"].append("arm spend")
        out.append({"comparison_id": cid, "arms": arm_out, "record_diff": record_diff})
    return out


def _scope_reports(scopes: dict, deliveries: list[dict], capacity: dict, excluded: list[dict]) -> list[dict]:
    """Per scope: which reports were visible at the cutoff and what booking they support."""
    screen = {p["scope_id"]: p for p in capacity["per_scope"]}
    out = []
    for sid, s in scopes.items():
        ds = [d for d in deliveries if d["scope_id"] == sid]
        visible, pending = [], []
        for d in ds:
            for rep in (d["primary_outcome"], d["secondary"]):
                if rep["report_id"]:
                    entry = {"report_id": rep["report_id"], "delivery_id": d["delivery_id"], "ad_id": d["ad_id"],
                             "reported_on": rep["reported_on"], "status": rep["status"]}
                    (pending if rep["status"] == PENDING else visible).append(
                        {**entry, "settles_on": rep["settles_on"]} if rep["status"] == PENDING else entry)
        sc = screen.get(sid)
        out.append({
            "scope_id": sid,
            "region": s["region"],
            "bookable": s["bookable"],
            "visible_reports": visible,
            "pending_reports": pending,
            "supports_booking": (sc and [o["ad_id"] for o in sc["options"] if o["fundable"]]) or [],
            "cannot_book_yet": (sc and [{"ad_id": o["ad_id"], "why": _block_reason(o)}
                                        for o in sc["options"] if not o["fundable"]]) or [],
        })
    return out


def _block_reason(option: dict) -> str:
    if option["secondary_status"] == PENDING:
        return "secondary metric pending at as_of"
    if option["meets_limit"] is False:
        return "secondary metric misses the limit"
    if option["cost_per_outcome"] is None:
        return "no confirmed cost per outcome"
    if option.get("ad_limit_usd") == 0:
        return "ad limit is $0"
    return "not fundable"


def _ad_limits(conn, scope_ids: list[str], as_of: str, excluded: list[dict]) -> list[dict]:
    if not scope_ids:
        return []
    marks = ",".join("?" * len(scope_ids))
    rows = list(conn.execute(
        f"SELECT * FROM ad_limits.ad_limits WHERE scope_id IN ({marks}) ORDER BY reported_on, limit_id",
        scope_ids,
    ))
    out = []
    for r in rows:
        if r["reported_on"] > as_of:
            excluded.append({"source_id": r["limit_id"], "reason": f"reported {r['reported_on']}, after as_of"})
            continue
        out.append({**dict(r), "source_id": r["limit_id"],
                    "in_effect_at_as_of": r["effective_on"] <= as_of})
    # A later report for the same (scope, ad) supersedes an earlier one.
    latest = {}
    for lim in out:
        latest[(lim["scope_id"], lim["ad_id"])] = lim["limit_id"]
    for lim in out:
        lim["current"] = latest[(lim["scope_id"], lim["ad_id"])] == lim["limit_id"]
    return out


def _placements(deliveries: list[dict], request: dict) -> list[dict]:
    """Pool deliveries by (ad, scope). Pool counts only when every part is confirmed."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for d in deliveries:
        groups[(d["ad_id"], d["scope_id"])].append(d)

    out = []
    for (ad_id, scope_id), ds in groups.items():
        spend = sum(d["spend_usd"] for d in ds)
        p_status = _worst(*(d["primary_outcome"]["status"] for d in ds))
        outcome = {
            "event": request["success_event"],
            "count": sum(d["primary_outcome"]["count"] for d in ds) if p_status == CONFIRMED else None,
            "status": p_status,
        }
        s_status = _worst(*(d["secondary"]["status"] for d in ds))
        num = den = value = None
        if s_status == CONFIRMED:
            num = sum(d["secondary"]["numerator"] for d in ds)
            den = sum(d["secondary"]["denominator"] for d in ds)
            value = 100.0 * num / den
        secondary = {
            "name": request["secondary_metric"], "unit": "percent",
            "numerator": num, "denominator": den, "value": _r2(value), "status": s_status,
            "operator": request["secondary_operator"], "limit": request["secondary_limit_pct"],
            "meets_limit": _meets(value, request["secondary_operator"], request["secondary_limit_pct"]),
        }
        out.append({
            "ad_id": ad_id,
            "scope_id": scope_id,
            "bookable": ds[0]["bookable"],
            "delivery_ids": [d["delivery_id"] for d in ds],
            "spend_usd": spend,
            "primary_outcome": outcome,
            "cost_per_outcome": _cost_per_outcome(spend, outcome),
            "secondary": secondary,
            "source_ids": [x for d in ds for x in (d["primary_outcome"]["report_id"],
                                                    d["secondary"]["report_id"]) if x],
        })
    return out


def _capacity(request: dict, scopes: dict, placements: list[dict], ad_limits: list[dict]) -> dict:
    """How much of the budget the bookable scopes could absorb.

    A placement is *fundable* when its scope is bookable, its primary result is
    confirmed with a defined cost, and its secondary metric is confirmed and
    meets the limit. This is an evidence screen, not the final allocation.
    """
    current_limits = {(l["scope_id"], l["ad_id"]): l for l in ad_limits if l["current"]}
    per_scope = []
    for scope_id, s in scopes.items():
        if not s["bookable"]:
            continue
        options = []
        for p in placements:
            if p["scope_id"] != scope_id:
                continue
            lim = current_limits.get((scope_id, p["ad_id"]))
            fundable = (p["cost_per_outcome"]["status"] == CONFIRMED
                        and p["secondary"]["meets_limit"] is True
                        and not (lim and lim["max_spend_usd"] == 0))
            options.append({
                "ad_id": p["ad_id"],
                "cost_per_outcome": p["cost_per_outcome"]["value"],
                "secondary_value": p["secondary"]["value"],
                "secondary_status": p["secondary"]["status"],
                "meets_limit": p["secondary"]["meets_limit"],
                "ad_limit_usd": lim["max_spend_usd"] if lim else None,
                "ad_limit_id": lim["limit_id"] if lim else None,
                "fundable": fundable,
            })
        options.sort(key=lambda o: (not o["fundable"],
                                    o["cost_per_outcome"] if o["cost_per_outcome"] is not None else float("inf")))
        best = next((o for o in options if o["fundable"]), None)
        caps = [c for c in (s["max_spend_usd"], best and best["ad_limit_usd"]) if c is not None]
        if best is None:
            supportable = 0.0
        elif caps:
            supportable = min(caps)
        else:
            supportable = None  # bookable with no recorded cap: amount needs judgement
        per_scope.append({
            "scope_id": scope_id,
            "region": s["region"],
            "audience": s["audience"],
            "age_band": s["age_band"],
            "max_spend_usd": s["max_spend_usd"],
            "best_fundable_ad": best and best["ad_id"],
            "supportable_usd": supportable,
            "options": options,
        })
    budget = request["budget_usd"]
    known = [p["supportable_usd"] for p in per_scope if p["supportable_usd"] is not None]
    uncapped = [p["scope_id"] for p in per_scope if p["supportable_usd"] is None]
    total = min(budget, sum(known)) if not uncapped else None
    return {
        "budget_usd": budget,
        "per_scope": per_scope,
        "supportable_usd": total,
        "left_unallocated_usd": None if total is None else round(budget - total, 2),
        "uncapped_scopes": uncapped,
    }
