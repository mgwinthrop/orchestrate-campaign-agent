"""Checks that apply to every campaign and that verify_row does not already make.

Coverage inventory: each requirement mapped to where it is enforced.

| requirement                                   | enforced by                                                    |
|-----------------------------------------------|----------------------------------------------------------------|
| allocations nonnegative                       | verify_row "no negative amounts" (stricter: a $0 line fails)    |
| allocations + unallocated = request budget    | verify_row "budget reconciles"                                 |
| funded line's delivery is in an eligible scope| verify_row "<line>: scope belongs to case and is bookable" and |
|                                               | "<line>: has delivery evidence at cutoff"                      |
| allocations sharing a scope cap               | verify_row "<scope>: total $X within scope cap" (aggregate)    |
| allocations sharing an ad cap                 | verify_row checks each line on its own; **ad_limit_aggregate** |
|                                               | here sums lines that share a (scope, ad) limit                 |
| limits resolved at the cutoff                 | here: latest limit reported on or before as_of, from SQLite    |
| cited record exists, available at cutoff      | verify_row "cited <id> exists and was available at cutoff"     |
| detail figures come from the cited record     | verify_row "evidence_refs[i] <id>: detail figures match ..."   |
| cited snapshot is the latest at cutoff        | **source_support.latest_snapshot** here                        |
| ads/scopes named in a detail match the record | **source_support.subject** here                                |
| each quoted figure sits next to the record's  | **source_support.figure_attribution** here (nearest ad ID in   |
| own ad, not another ad named in the detail    | the same sentence; ties are unverifiable)                      |
| agent received the record before the plan     | **trace_retrieval** here (separate from source support)        |

Case-specific rules stay in code/evals/<case_id>.py and are not run here.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict

PERFORMANCE_KINDS = ("delivery", "outcome-report", "secondary-report", "video-segment", "ab-test")
_TOL = 0.005
_AD = re.compile(r"\bad_\d+\b")
_SCOPE = re.compile(r"\bscope_\d+\b")

# Key the tool output uses for a record's own ID, and fields that show its content was sent.
_ID_KEY = {"delivery": "delivery_id", "outcome-report": "report_id", "secondary-report": "report_id",
           "video-segment": "segment_report_id", "ab-test": "comparison_id"}
_CONTENT = {"delivery": {"spend_usd", "impressions", "clicks"}, "outcome-report": {"count"},
            "secondary-report": {"numerator", "denominator"},
            "video-segment": {"playbacks_at_start", "playbacks_at_end"}, "ab-test": {"arms"}}


def kind_of(source_id: str) -> str:
    return source_id.rsplit("_", 1)[0]


# --------------------------------------------------------------------------- limits

def resolve_limit(conn, scope_id: str, ad_id: str, as_of: str):
    """Latest ad limit for (scope, ad) reported on or before the cutoff, or None."""
    return conn.execute(
        "SELECT * FROM ad_limits.ad_limits WHERE scope_id=? AND ad_id=? AND reported_on<=? "
        "ORDER BY reported_on DESC, effective_on DESC, limit_id DESC LIMIT 1", (scope_id, ad_id, as_of)).fetchone()


def ad_limit_aggregate(row: dict, conn, as_of: str) -> list[dict]:
    """Lines sharing one (scope, ad) limit must stay within it together.

    A pair funded once is already checked line by line in verify_row, so only pairs funded
    more than once produce a check here.
    """
    groups = defaultdict(list)
    for i, a in enumerate(row["allocations_json"]):
        groups[(a["scope"]["scope_id"], a["ad_variant_id"])].append((i, float(a["allocation_usd"])))
    out = []
    for (sid, ad), lines in groups.items():
        if len(lines) < 2:
            continue
        total = sum(amt for _, amt in lines)
        lim = resolve_limit(conn, sid, ad, as_of)
        name = f"ad limit aggregate {ad} @ {sid}: ${total:g} across allocations {[i for i, _ in lines]}"
        if lim is None:
            out.append({"check": name, "ok": True, "detail": f"no ad limit reported by {as_of}"})
        else:
            out.append({"check": name, "ok": total <= lim["max_spend_usd"] + _TOL,
                        "detail": f"{lim['limit_id']} max ${lim['max_spend_usd']:g} "
                                  f"(reported {lim['reported_on']}, effective {lim['effective_on']})"})
    return out


# --------------------------------------------------------------------------- source support

def _record(conn, source_id: str):
    """(ads, scopes, snapshot key, reported_on) for a performance record, or None if unknown."""
    k = kind_of(source_id)
    if k == "delivery":
        r = conn.execute("SELECT * FROM delivery_report.delivery_report WHERE delivery_id=?", (source_id,)).fetchone()
        return r and ({r["ad_id"]}, {r["scope_id"]}, None, None)
    if k == "ab-test":
        rows = conn.execute("SELECT d.ad_id, d.scope_id FROM ab_tests.ab_tests t JOIN delivery_report.delivery_report d "
                            "USING (delivery_id) WHERE t.comparison_id=?", (source_id,)).fetchall()
        return rows and ({r["ad_id"] for r in rows}, {r["scope_id"] for r in rows}, None, None)
    table, id_col, key_cols = {
        "outcome-report": ("outcome_reports.outcome_reports", "report_id", ("delivery_id", "event")),
        "secondary-report": ("secondary_reports.secondary_reports", "report_id", ("delivery_id", "metric")),
        "video-segment": ("video_segment_metrics.video_segment_metrics", "segment_report_id",
                          ("delivery_id", "segment_start_ms", "segment_end_ms")),
    }[k]
    r = conn.execute(f"SELECT * FROM {table} WHERE {id_col}=?", (source_id,)).fetchone()
    if r is None:
        return None
    d = conn.execute("SELECT ad_id, scope_id FROM delivery_report.delivery_report WHERE delivery_id=?",
                     (r["delivery_id"],)).fetchone()
    return ({d["ad_id"]}, {d["scope_id"]}, (table, id_col, {c: r[c] for c in key_cols}), r["reported_on"])


def _latest_snapshot(conn, snap, as_of):
    table, id_col, key = snap
    where = " AND ".join(f"{c}=?" for c in key)
    r = conn.execute(f"SELECT {id_col} AS id, reported_on FROM {table} WHERE {where} AND reported_on<=? "
                     f"ORDER BY reported_on DESC LIMIT 1", (*key.values(), as_of)).fetchone()
    return r and (r["id"], r["reported_on"])


def source_support(row: dict, verify_checks: list[dict], conn, as_of: str) -> list[dict]:
    """Per cited performance record: does the record support what the detail claims?

    Reuses verify_row's availability and figure checks (by index) and adds the snapshot
    and subject checks.
    """
    by_name = {c["check"]: (i, c) for i, c in enumerate(verify_checks)}
    out = []
    for n, ref in enumerate(row["evidence_refs_json"]):
        src, detail = ref["source_id"], ref["detail"]
        if kind_of(src) not in PERFORMANCE_KINDS:
            continue
        parts = {}
        for key, name in (("available_at_cutoff", f"cited {src} exists and was available at cutoff"),
                          ("figures_match", f"evidence_refs[{n}] {src}: detail figures match the cited record")):
            hit = by_name.get(name)
            parts[key] = ({"ok": hit[1]["ok"], "detail": hit[1]["detail"], "verify_check_index": hit[0]}
                          if hit else {"ok": None, "detail": "verify_row made no such check"})
        rec = _record(conn, src)
        if not rec:
            parts["latest_snapshot"] = parts["subject"] = parts["figure_attribution"] = {
                "ok": False, "detail": f"{src} not found in the dataset"}
        else:
            ads, scopes, snap, reported = rec
            if snap is None:
                parts["latest_snapshot"] = {"ok": True, "detail": "single record (no snapshots)"}
            elif reported > as_of:
                parts["latest_snapshot"] = {"ok": False, "detail": f"reported {reported}, after cutoff {as_of}"}
            else:
                latest = _latest_snapshot(conn, snap, as_of)
                parts["latest_snapshot"] = {"ok": latest[0] == src,
                                            "detail": f"latest at {as_of} is {latest[0]} ({latest[1]})"}
            named_ads, named_scopes = set(_AD.findall(detail)), set(_SCOPE.findall(detail))
            bad = []
            if named_ads and not named_ads & ads:
                bad.append(f"detail names {sorted(named_ads)}, record is {sorted(ads)}")
            if named_scopes and not named_scopes & scopes:
                bad.append(f"detail names {sorted(named_scopes)}, record is {sorted(scopes)}")
            parts["subject"] = {"ok": not bad, "detail": "; ".join(bad) or
                                f"record {sorted(ads)} @ {sorted(scopes)}; detail names "
                                f"{sorted(named_ads | named_scopes) or 'no ad or scope'}"}
            parts["figure_attribution"] = (figure_attribution(detail, ads, record_figures(conn, src))
                                           if len(ads) == 1 else {"ok": True, "detail": "multi-ad record"})
        ok = all(p["ok"] is not False for p in parts.values())
        out.append({"evidence_ref_index": n, "source_id": src, "ok": ok, "parts": parts})
    return out


_MASK = re.compile(r"\b(?:case|scope|delivery|outcome-report|secondary-report|ab-test|ad-limit|video-segment|ad|arm)_\w+"
                   r"|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}:\d{2}(?:\.\d+)?\b")
_NUM = re.compile(r"(?<![\w.])(\d+(?:,\d{3})*(?:\.\d+)?)")
_SENTENCE_END = re.compile(r"[.;](?=\s|$)")


def record_figures(conn, source_id: str) -> list[float]:
    """Numbers a single-ad performance record carries (counts, spend, rates)."""
    k = kind_of(source_id)
    q = {"delivery": ("SELECT spend_usd, impressions, clicks, interactions, video_starts "
                      "FROM delivery_report.delivery_report WHERE delivery_id=?"),
         "outcome-report": "SELECT count FROM outcome_reports.outcome_reports WHERE report_id=?",
         "secondary-report": ("SELECT numerator, denominator, 100.0*numerator/NULLIF(denominator,0) "
                              "FROM secondary_reports.secondary_reports WHERE report_id=?"),
         "video-segment": ("SELECT playbacks_at_start, playbacks_at_end, cta_clicks "
                           "FROM video_segment_metrics.video_segment_metrics WHERE segment_report_id=?")}.get(k)
    r = conn.execute(q, (source_id,)).fetchone() if q else None
    return [float(v) for v in (r or []) if v is not None]


def _matches(token: str, figures) -> bool:
    decimals = len(token.split(".")[1]) if "." in token else 0
    v = float(token.replace(",", ""))
    return any(abs(round(f, decimals) - v) < 1e-9 for f in figures)


def figure_attribution(detail: str, record_ads: set, figures) -> dict:
    """Is each of the record's figures in the detail next to the record's own ad?

    Each figure is assigned to the nearest ad ID in the same sentence. A figure nearest
    another named ad is misattributed. An equal-distance tie between two ads is
    unverifiable. Ads written without their ID ("the Boston ad") are not seen.
    """
    ads = [(m.start(), m.end(), m.group()) for m in _AD.finditer(detail)]
    if not ads:
        return {"ok": True, "detail": "detail names no ad ID"}
    masked = _MASK.sub(lambda m: " " * len(m.group()), detail)
    ends = [m.end() for m in _SENTENCE_END.finditer(detail)] + [len(detail)]
    sentence = lambda pos: next(i for i, e in enumerate(ends) if pos < e or e == len(detail))
    wrong, ties, seen = [], [], []
    for m in _NUM.finditer(masked):
        if not _matches(m.group(1), figures):
            continue
        near = [(min(abs(m.start() - e), abs(s - m.end())), a) for s, e, a in ads
                if sentence(s) == sentence(m.start())]
        if not near:
            continue
        best = min(d for d, _ in near)
        owners = {a for d, a in near if d == best}
        if len(owners) > 1:
            ties.append(f"{m.group(1)} is equally near {sorted(owners)}")
        elif owners - record_ads:
            wrong.append(f"{m.group(1)} is written next to {owners.pop()}, but the record is {sorted(record_ads)}'s")
        else:
            seen.append(m.group(1))
    if wrong:
        return {"ok": False, "detail": "; ".join(wrong)}
    if ties:
        return {"ok": None, "detail": "; ".join(ties)}
    return {"ok": True, "detail": f"figures {seen} sit next to {sorted(record_ads)}" if seen
            else "no record figure sits near a named ad"}


# --------------------------------------------------------------------------- trace retrieval

def _walk(o):
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


def load_trace(path):
    """Parse trace.jsonl. Returns (events, reason it cannot support retrieval checks or None)."""
    if not path.is_file():
        return [], "trace.jsonl is missing"
    events = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    calls = [e for e in events if e.get("type") == "tool_call"]
    if not calls:
        return events, "trace has no tool_call events"
    if any("output" not in e for e in calls):
        return events, "trace tool_call events do not record tool outputs"
    if not [e for e in calls if e.get("tool") == "submit_plan" and not _truthy(e.get("is_error"))]:
        return events, "trace has no accepted submit_plan, so 'before the plan' has no reference point"
    return events, None


def _truthy(v):
    return v is True or str(v).lower() == "true"


def trace_retrieval(row: dict, run_dir) -> dict:
    """Per cited performance record: did a tool result carry it before the accepted plan?

    'Received' means a tool output object whose own ID field is the record's ID and that
    carries the record's content fields. An ID that only appears in a list of references
    (for example a placement's source_ids) does not count. An ID that appears only in text
    that is not JSON cannot be judged, so the check is unverifiable.
    """
    events, reason = load_trace(run_dir / "trace.jsonl")
    cited = [(n, r["source_id"]) for n, r in enumerate(row["evidence_refs_json"])
             if kind_of(r["source_id"]) in PERFORMANCE_KINDS]
    if reason:
        return {"plan_matches_trace": None, "records": [
            {"evidence_ref_index": n, "source_id": s, "ok": None, "status": "unverifiable", "detail": reason}
            for n, s in cited]}

    calls = [e for e in events if e.get("type") == "tool_call"]
    submit_at = max(i for i, e in enumerate(calls) if e["tool"] == "submit_plan" and not _truthy(e.get("is_error")))
    submitted = calls[submit_at]["input"]
    plan_matches = _plan_matches(row, submitted)

    received, mentioned, opaque = defaultdict(list), defaultdict(list), []
    for e in calls[:submit_at]:
        where = f"turn {e.get('turn')} {e['tool']}"
        for b in e["output"]:
            if b.get("type") != "text":
                continue
            try:
                doc = json.loads(b["text"])
            except (json.JSONDecodeError, TypeError):
                opaque.append((where, b.get("text", "")))
                continue
            for obj in _walk(doc):
                for k, key in _ID_KEY.items():
                    v = obj.get(key)
                    if isinstance(v, str) and kind_of(v) == k and _CONTENT[k] & obj.keys():
                        received[v].append(where)
            for s in set(re.findall(r"\b(?:%s)_\d+\b" % "|".join(PERFORMANCE_KINDS), b["text"])):
                mentioned[s].append(where)

    records = []
    for n, s in cited:
        if received.get(s):
            rec = {"status": "received", "ok": True, "detail": f"content first received in {received[s][0]}"}
        elif any(s in text for _, text in opaque):
            rec = {"status": "unverifiable", "ok": None,
                   "detail": f"only appears in non-JSON tool text ({[w for w, t in opaque if s in t][0]}), "
                             "so whether its content was sent cannot be told"}
        elif mentioned.get(s):
            rec = {"status": "referenced_only", "ok": False,
                   "detail": f"ID listed in {mentioned[s][0]} but its content was never in a tool result"}
        else:
            rec = {"status": "not_retrieved", "ok": False, "detail": "never appeared in a tool result before submit_plan"}
        records.append({"evidence_ref_index": n, "source_id": s, **rec})
    return {"plan_matches_trace": plan_matches, "records": records}


def _plan_matches(row: dict, submitted: dict) -> dict:
    """plan.csv must be the plan the agent submitted in the trace."""
    def allocs(xs, scope):
        return sorted((a["ad_variant_id"], scope(a), round(float(a["allocation_usd"]), 2)) for a in xs)
    diffs = []
    if allocs(row["allocations_json"], lambda a: a["scope"]["scope_id"]) != \
            allocs(submitted.get("allocations", []), lambda a: a["scope_id"]):
        diffs.append("allocations")
    if abs(float(row["unallocated_budget_usd"]) - float(submitted.get("unallocated_budget_usd", "nan"))) > _TOL:
        diffs.append("unallocated_budget_usd")
    if [(r["source_id"], r["detail"]) for r in row["evidence_refs_json"]] != \
            [(r["source_id"], r["detail"]) for r in submitted.get("evidence_refs", [])]:
        diffs.append("evidence_refs")
    return {"ok": not diffs, "detail": f"differs in {diffs}" if diffs else "plan.csv matches the submitted plan"}


NOT_ASSESSED = [
    {"check": "figure attribution for ads named without their ID",
     "why": "figure_attribution ties each figure to the nearest ad ID in its sentence. Phrases such as "
            "'the Boston ad' or 'the oat-milk video' carry no ID, so a figure assigned through them is not "
            "checked. A shared claim ('ad_12 and ad_13 both drew 12') is credited only to the nearer ID, so "
            "the other ad's share of the claim is not checked. An equal-distance tie between two IDs is "
            "reported as unverifiable"},
    {"check": "ad limit remaining_capacity",
     "why": "remaining_capacity is a unit count (orders, slots). The artifacts give no dollars-per-unit "
            "conversion, so only max_spend_usd is compared with allocations"},
    {"check": "retrieval of what the agent saw in images and video frames",
     "why": "the trace stores image blocks as sha256 hashes, not pixels, so visual claims are not tied to tool output"},
    {"check": "whether the plan's reasoning used a retrieved record correctly",
     "why": "the trace keeps summarized thinking only; retrieval shows a record was received, not how it was used"},
]
