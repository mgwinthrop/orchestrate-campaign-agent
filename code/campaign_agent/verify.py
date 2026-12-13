"""Independent checks of a plan row against the dataset.

The verifier rebuilds the evidence from SQLite itself and never reads the
agent's trace or tool outputs. Each check returns {check, ok, detail}.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

from . import data, media
from .detail_check import RecordFacts, check_detail
from . import economics
from .evidence import CONFIRMED, build_case_evidence

_TS = re.compile(r"(\d{1,2}):(\d{2})(?:\.(\d))?")
_TOL = 0.005


def _source_dates(conn, source_id: str) -> tuple[str | None, str | None]:
    """(kind, date the record became available) for any dataset source ID."""
    lookups = [
        ("outcome_report", "SELECT reported_on FROM outcome_reports.outcome_reports WHERE report_id=?"),
        ("secondary_report", "SELECT reported_on FROM secondary_reports.secondary_reports WHERE report_id=?"),
        ("ad_limit", "SELECT reported_on FROM ad_limits.ad_limits WHERE limit_id=?"),
        ("comparison", "SELECT MAX(reported_on) FROM ab_tests.ab_tests WHERE comparison_id=? HAVING COUNT(*)>0"),
        ("video_segment", "SELECT reported_on FROM video_segment_metrics.video_segment_metrics WHERE segment_report_id=?"),
        ("delivery", "SELECT delivery_date FROM delivery_report.delivery_report WHERE delivery_id=?"),
        ("scope", "SELECT '' FROM case_scopes.case_scopes WHERE scope_id=?"),
        ("ad", "SELECT '' FROM ads.ads WHERE ad_id=?"),
    ]
    for kind, sql in lookups:
        row = conn.execute(sql, (source_id,)).fetchone()
        if row is not None:
            return kind, row[0] or None
    return None, None


def verify_row(row: dict, data_dir: str | Path | None = None) -> list[dict]:
    root = data.dataset_dir(data_dir)
    ev = build_case_evidence(row["case_id"], root)
    rq = ev["request"]
    as_of = rq["as_of"]
    checks: list[dict] = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    allocs = row["allocations_json"]
    unalloc = float(row["unallocated_budget_usd"])
    total = sum(float(a["allocation_usd"]) for a in allocs)
    check("budget reconciles", abs(total + unalloc - rq["budget_usd"]) < _TOL,
          f"allocations {total:.2f} + unallocated {unalloc:.2f} vs budget {rq['budget_usd']:.2f}")
    check("no negative amounts", all(float(a["allocation_usd"]) > 0 for a in allocs) and unalloc >= 0)

    scopes = {s["scope_id"]: s for s in ev["scopes"]}
    placements = {(p["ad_id"], p["scope_id"]): p for p in ev["placements"]}
    limits = defaultdict(list)
    for lim in ev["ad_limits"]:
        limits[(lim["scope_id"], lim["ad_id"])].append(lim)
    per_scope = defaultdict(float)
    cited = {r["source_id"] for r in row["evidence_refs_json"]}

    conn = data.open_dataset(root)
    try:
        for a in allocs:
            ad, sid, amt = a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])
            per_scope[sid] += amt
            label = f"{ad} @ {sid} ${amt:g}"
            s = scopes.get(sid)
            check(f"{label}: scope belongs to case and is bookable", s is not None and s["bookable"],
                  "" if s is None else f"eligible={s['eligible']} (source {sid})")
            ad_row = conn.execute("SELECT ad_source, campaign_id FROM ads.ads WHERE ad_id=?", (ad,)).fetchone()
            check(f"{label}: campaign ad of this client",
                  ad_row is not None and ad_row["ad_source"] == "campaign" and ad_row["campaign_id"] == rq["campaign_id"])
            current = [l for l in limits.get((sid, ad), []) if l["current"]]
            for lim in current:
                if lim["max_spend_usd"] is not None:
                    check(f"{label}: within ad limit {lim['limit_id']}", amt <= lim["max_spend_usd"] + _TOL,
                          f"limit ${lim['max_spend_usd']:g}, effective {lim['effective_on']}")
            p = placements.get((ad, sid))
            if p is None:
                check(f"{label}: has delivery evidence at cutoff", False, "no delivery for this ad in this scope")
                continue
            check(f"{label}: primary confirmed at cutoff", p["cost_per_outcome"]["status"] == CONFIRMED,
                  f"cost per outcome {p['cost_per_outcome']['value']} ({p['cost_per_outcome']['status']})")
            sec = p["secondary"]
            check(f"{label}: secondary confirmed and meets limit", sec["status"] == CONFIRMED and sec["meets_limit"],
                  f"{sec['name']} {sec['numerator']}/{sec['denominator']} = {sec['value']}% "
                  f"{sec['operator']} {sec['limit']} ({sec['status']})")
            for sid_used in p["source_ids"]:
                _, when = _source_dates(conn, sid_used)
                check(f"{label}: justifying report {sid_used} available at cutoff",
                      when is not None and when <= as_of, f"reported {when}, as_of {as_of}")
            missing = [x for x in p["source_ids"] if x not in cited]
            check(f"{label}: justifying reports cited", not missing, f"not cited: {missing}" if missing else "")

        for sid, amt in per_scope.items():
            cap = scopes.get(sid, {}).get("max_spend_usd")
            check(f"{sid}: total ${amt:g} within scope cap", cap is None or amt <= cap + _TOL,
                  "no cap recorded" if cap is None else f"cap ${cap:g}")

        for ref in row["evidence_refs_json"]:
            src = ref["source_id"]
            if src == rq["case_id"]:
                continue
            kind, when = _source_dates(conn, src)
            check(f"cited {src} exists and was available at cutoff",
                  kind is not None and (when in (None, "") or when <= as_of),
                  f"{kind or 'unknown id'} reported {when or 'n/a'}")

        # Every figure written in a detail must come from the record that detail cites.
        facts = RecordFacts(conn, ev, data.load_brief(root, rq["campaign_id"]))
        for i, ref in enumerate(row["evidence_refs_json"]):
            ok, why = check_detail(facts, ref["source_id"], ref["detail"])
            check(f"evidence_refs[{i}] {ref['source_id']}: detail figures match the cited record", ok, why)
    finally:
        conn.close()

    # Recompute decision metrics independently.
    for m in row["decision_metrics_json"]:
        p = placements.get((m["ad_variant_id"], m["scope"]["scope_id"]))
        label = f"metrics {m['ad_variant_id']} @ {m['scope']['scope_id']}"
        if "primary" not in m:
            continue
        if p is None:
            check(f"{label}: placement exists", False)
            continue
        if m["primary"]["name"] == "max_confirmed_outcomes":
            want_value, want_status = p["primary_outcome"]["count"], p["primary_outcome"]["status"]
        elif rq["objective"] == "net_value":
            # Independently: outcomes x (value - incentive) - spend, with each figure traced to its source.
            ue = m.get("unit_economics")
            if ue is None and rq["outcome_value_usd"] is not None:
                ue = {"value_per_outcome_usd": rq["outcome_value_usd"],
                      "incentive_per_outcome_usd": rq["incentive_cost_usd"] or 0.0, "source_id": rq["case_id"]}
            if ue is not None:
                errs = economics.check_entry(ev, {**ue, "ad_variant_id": m["ad_variant_id"]})
                check(f"{label}: unit economics come from {ue.get('source_id')}", not errs, "; ".join(errs))
            want_value = economics.net_value(p["primary_outcome"]["count"], p["spend_usd"], ue)
            want_status = p["primary_outcome"]["status"] if want_value is not None or \
                p["primary_outcome"]["status"] != "confirmed" else "unavailable"
        else:
            want_value, want_status = p["cost_per_outcome"]["value"], p["cost_per_outcome"]["status"]
        ok = (m["primary"]["name"] == rq["objective"]
              and _eq(m["primary"]["value"], want_value) and m["primary"]["status"] == want_status
              and _eq(m["secondary"]["value"], p["secondary"]["value"])
              and m["secondary"]["status"] == p["secondary"]["status"]
              and m["secondary"]["meets_limit"] == p["secondary"]["meets_limit"])
        check(f"{label}: values match records", ok)

    # Comparisons.
    comps = {c["comparison_id"]: c for c in ev["comparisons"]}
    for i, c in enumerate(row["comparisons_json"]):
        if c.get("status") == "analyzed":
            rec = comps.get(c.get("comparison_id"))
            check(f"comparisons[{i}] {c.get('comparison_id')}: completed and visible at cutoff", rec is not None)
            if rec:
                check(f"comparisons[{i}]: arms match records",
                      sorted(c["arms"]) == sorted(a["arm_id"] for a in rec["arms"]),
                      f"recorded arms {[a['arm_id'] for a in rec['arms']]}")
        else:
            check(f"comparisons[{i}] proposed: design complete",
                  c.get("comparison_id") is None and c.get("arms") and c.get("varied")
                  and c.get("held_fixed") and c.get("decision_rule"))

    # Creative timestamps must fall inside the linked video.
    ads = {d["ad_id"]: d["creative"] for d in ev["deliveries"]}
    for i, c in enumerate(row["creative_recommendations_json"]):
        times = [int(m) * 60 + int(s) + (int(f) / 10 if f else 0) for m, s, f in _TS.findall(c.get("reference", ""))]
        cr = ads.get(c.get("ad_variant_id"))
        if not times or not cr or not cr["media_path"]:
            continue
        path = media.resolve_media(root, cr["media_path"])
        if media.is_video(path):
            dur = media.video_info(path)["duration_s"]
            check(f"creative[{i}] {c['reference']}: inside the {dur}s video", all(0 <= t <= dur for t in times))
    return checks


def _eq(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= 0.01


def compare_with_sample(row: dict, sample: dict) -> list[dict]:
    """Disagreements between a generated plan and the worked sample (run after generation)."""
    out = []

    def note(topic, ours, theirs):
        if ours != theirs:
            out.append({"topic": topic, "ours": ours, "sample": theirs})

    key = lambda a: (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
    note("allocations", sorted(map(key, row["allocations_json"])), sorted(map(key, sample["allocations_json"])))
    note("unallocated_budget_usd", float(row["unallocated_budget_usd"]), float(sample["unallocated_budget_usd"]))
    an = lambda r: sorted((c["comparison_id"], tuple(sorted(c["arms"])))
                          for c in r["comparisons_json"] if c.get("status") == "analyzed")
    note("analyzed comparisons", an(row), an(sample))
    note("proposed test count", sum(c.get("status") == "proposed" for c in row["comparisons_json"]),
         sum(c.get("status") == "proposed" for c in sample["comparisons_json"]))
    note("creative references", sorted(c.get("reference") for c in row["creative_recommendations_json"]),
         sorted(c.get("reference") for c in sample["creative_recommendations_json"]))
    ours_ids = {r["source_id"] for r in row["evidence_refs_json"]}
    sample_ids = {r["source_id"] for r in sample["evidence_refs_json"]}
    if sample_ids - ours_ids:
        out.append({"topic": "sources the sample cites that the plan does not",
                    "ours": None, "sample": sorted(sample_ids - ours_ids)})
    if ours_ids - sample_ids:
        out.append({"topic": "sources the plan cites that the sample does not",
                    "ours": sorted(ours_ids - sample_ids), "sample": None})
    return out
