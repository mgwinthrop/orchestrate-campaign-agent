"""Tools the planning agent can call for one case.

Every tool is bound to a single request and reads through its ``as_of`` cutoff:
records reported after the cutoff are never returned. Media tools return only
what is visible at a timestamp; they make no performance claims.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path

from . import data, media
from .evidence import build_case_evidence


TOOL_DEFS = [
    {
        "name": "get_request_and_brief",
        "description": "The request row (budget, as_of cutoff, objective, success event, secondary metric and "
                       "limit, question) and the campaign brief. Call this first.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_scope_evidence",
        "description": "Cutoff-filtered evidence for every scope in the case: eligibility and spend caps, each "
                       "ad+scope placement with spend, qualifying outcomes, cost per outcome, secondary metric "
                       "counts and status (confirmed / pending / unavailable), ad limits, which reports were "
                       "visible at as_of, and a deterministic capacity screen. Values that are not settled are "
                       "null, never 0.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_comparison",
        "description": "A completed A/B comparison visible at as_of: each arm's deliveries, spend, outcomes, cost "
                       "per outcome, secondary metric counts, the recorded held_fixed / changed_element text, "
                       "and record_diff (what the delivery and ad records show was held fixed or varied).",
        "input_schema": {
            "type": "object",
            "properties": {"comparison_id": {"type": "string"}},
            "required": ["comparison_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_creative",
        "description": "Ad copy, CTA, media path and media metadata (video duration) for a campaign ad in this case.",
        "input_schema": {
            "type": "object",
            "properties": {"ad_id": {"type": "string"}},
            "required": ["ad_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_video_segments",
        "description": "Segment engagement for a video delivery visible at as_of: time window (ms from the start "
                       "of the original video), playbacks at start and end, CTA clicks. Engagement only; it is "
                       "not a qualifying outcome.",
        "input_schema": {
            "type": "object",
            "properties": {"delivery_id": {"type": "string"}},
            "required": ["delivery_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "view_video_frames",
        "description": "Frames from the linked original video of an ad, each labelled with its timestamp from the "
                       "start of the file. Use it to observe what is on screen (scene, on-screen text, product "
                       "shown). At most 12 frames per call.",
        "input_schema": {
            "type": "object",
            "properties": {
                "ad_id": {"type": "string"},
                "start_s": {"type": "number", "minimum": 0},
                "end_s": {"type": "number", "exclusiveMinimum": 0},
                "step_s": {"type": "number", "exclusiveMinimum": 0},
            },
            "required": ["ad_id", "start_s", "end_s", "step_s"],
            "additionalProperties": False,
        },
    },
    {
        "name": "view_image",
        "description": "The still image attached to an ad, for image ads.",
        "input_schema": {
            "type": "object",
            "properties": {"ad_id": {"type": "string"}},
            "required": ["ad_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "submit_plan",
        "description": "Submit the final plan. Call exactly once, after gathering evidence. Shape errors are "
                       "returned for correction; the plan is not otherwise judged here.",
        "input_schema": {
            "type": "object",
            "properties": {
                "allocations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "ad_variant_id": {"type": "string"},
                            "scope_id": {"type": "string"},
                            "allocation_usd": {"type": "number"},
                        },
                        "required": ["ad_variant_id", "scope_id", "allocation_usd"],
                    },
                },
                "unallocated_budget_usd": {"type": "number"},
                "creative_recommendations": {
                    "type": "array",
                    "description": "Keep `observation` (what is on screen, with timestamp) separate from "
                                   "`reason` (an untested hypothesis about why it may matter).",
                    "items": {
                        "type": "object",
                        "properties": {
                            "ad_variant_id": {"type": ["string", "null"]},
                            "element": {"type": "string"},
                            "reference": {"type": "string", "description": "Timestamp window MM:SS–MM:SS, "
                                                                            "image detail, or exact copy line."},
                            "observation": {"type": "string"},
                            "proposed_change": {"type": "string"},
                            "reason": {"type": "string"},
                            "source_id": {"type": "string"},
                        },
                        "required": ["ad_variant_id", "element", "reference", "observation",
                                     "proposed_change", "reason"],
                    },
                },
                "comparisons": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "status": {"type": "string", "enum": ["analyzed", "proposed"]},
                            "comparison_id": {"type": ["string", "null"]},
                            "arms": {"type": "array", "items": {"type": "string"}},
                            "varied": {"type": "array", "items": {"type": "string"}},
                            "held_fixed": {"type": "array", "items": {"type": "string"}},
                            "finding": {"type": "string"},
                            "decision_rule": {"type": "string"},
                        },
                        "required": ["status", "comparison_id", "arms", "varied", "held_fixed"],
                    },
                },
                "evidence_refs": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"source_id": {"type": "string"}, "detail": {"type": "string"}},
                        "required": ["source_id", "detail"],
                    },
                },
                "secondary_tolerance": {
                    "type": "array",
                    "description": "Only when the request asks how many secondary events a cohort could "
                                   "tolerate: one entry per cohort, using that cohort's own secondary report.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "ad_variant_id": {"type": "string"},
                            "scope_id": {"type": "string"},
                            "source_id": {"type": "string", "description": "The secondary report for the cohort."},
                            "denominator": {"type": "integer"},
                            "observed_numerator": {"type": ["integer", "null"]},
                            "max_numerator_within_limit": {"type": "integer"},
                            "calculation": {"type": "string"},
                        },
                        "required": ["ad_variant_id", "scope_id", "source_id", "denominator",
                                     "max_numerator_within_limit", "calculation"],
                    },
                },
                "unit_economics": {
                    "type": "array",
                    "description": "Only for objective net_value: the per-qualifying-outcome value and "
                                   "incentive for each ad, exactly as stated in the source you cite (the "
                                   "request, or a signed ad-limit record in effect at as_of). The code "
                                   "computes net_value = outcomes x (value - incentive) - spend from these.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "ad_variant_id": {"type": "string"},
                            "scope_id": {"type": ["string", "null"]},
                            "value_per_outcome_usd": {"type": "number"},
                            "incentive_per_outcome_usd": {"type": ["number", "null"],
                                                          "description": "null: the request's incentive_cost_usd "
                                                                         "column (0 if blank)."},
                            "source_id": {"type": "string"},
                        },
                        "required": ["ad_variant_id", "value_per_outcome_usd", "source_id"],
                    },
                },
                "rationale": {"type": "string"},
            },
            "required": ["allocations", "unallocated_budget_usd", "creative_recommendations", "comparisons",
                         "evidence_refs", "rationale"],
        },
    },
]


class CaseTools:
    """Executes tool calls for one case and records each call for the trace."""

    def __init__(self, case_id: str, data_dir: str | Path | None = None):
        self.data_dir = data.dataset_dir(data_dir)
        self.record_check_refusals = 0
        self.record_check_unresolved = []
        self.evidence = build_case_evidence(case_id, self.data_dir)
        self.request = self.evidence["request"]
        self.plan: dict | None = None
        self.calls: list[dict] = []
        self._ads = {d["ad_id"]: d for d in self.evidence["deliveries"] if d["ad_source"] == "campaign"}

    # ---- dispatch -------------------------------------------------------- #

    def run(self, name: str, args: dict) -> tuple[list[dict], bool, dict]:
        """Return (tool_result content blocks, is_error, trace record)."""
        handler = getattr(self, f"_t_{name}", None)
        try:
            if handler is None:
                raise ValueError(f"unknown tool {name}")
            blocks = handler(**args)
            is_error = False
        except (ValueError, KeyError, FileNotFoundError, RuntimeError, TypeError) as exc:
            blocks, is_error = [{"type": "text", "text": f"Error: {exc}"}], True
        record = {"tool": name, "input": args, "is_error": is_error, "output": _trace_view(blocks)}
        self.calls.append(record)
        return blocks, is_error, record

    # ---- tools ----------------------------------------------------------- #

    def _t_get_request_and_brief(self):
        rq = {k: v for k, v in self.request.items() if k != "request_file"}
        return _json({"request": rq, "brief": data.load_brief(self.data_dir, rq["campaign_id"])})

    def _t_get_scope_evidence(self):
        ev = self.evidence
        placements = [{
            "ad_id": p["ad_id"], "scope_id": p["scope_id"], "bookable": p["bookable"],
            "delivery_ids": p["delivery_ids"], "spend_usd": p["spend_usd"],
            "qualifying_outcomes": p["primary_outcome"]["count"], "primary_status": p["primary_outcome"]["status"],
            "cost_per_outcome": p["cost_per_outcome"], "secondary": p["secondary"], "source_ids": p["source_ids"],
        } for p in ev["placements"]]
        deliveries = [{
            "delivery_id": d["delivery_id"], "ad_id": d["ad_id"], "scope_id": d["scope_id"],
            "delivery_date": d["delivery_date"], "impressions": d["impressions"], "clicks": d["clicks"],
            "spend_usd": d["spend_usd"],
            "outcome_report": {k: d["primary_outcome"][k] for k in
                               ("report_id", "count", "status", "reported_on", "settles_on", "measurement_definition")},
            "secondary_report": {k: d["secondary"][k] for k in
                                 ("report_id", "numerator", "denominator", "value", "status", "reported_on",
                                  "settles_on", "window_days")},
            "funnel": d["funnel"],
            "comparison_ids": sorted({a["comparison_id"] for a in d["ab_test_arms"] if a["visible_at_cutoff"]}),
            "has_video_segments": bool(d["video_segments"]),
        } for d in ev["deliveries"]]
        scopes = [{k: s[k] for k in ("scope_id", "country", "region", "audience", "age_band", "language",
                                     "platform", "channel", "os", "bookable", "max_spend_usd")}
                  for s in ev["scopes"]]
        limits = [{k: l[k] for k in ("limit_id", "scope_id", "ad_id", "max_spend_usd", "remaining_capacity",
                                     "effective_on", "reported_on", "reason", "in_effect_at_as_of", "current")}
                  for l in ev["ad_limits"]]
        return _json({
            "as_of": self.request["as_of"],
            "scopes": scopes,
            "placements": placements,
            "deliveries": deliveries,
            "ad_limits": limits,
            "scope_reports": ev["scope_reports"],
            "capacity_screen": {k: ev["capacity"][k] for k in ("budget_usd", "supportable_usd",
                                                               "left_unallocated_usd", "uncapped_scopes")}
                               | {"per_scope": [{k: p[k] for k in ("scope_id", "max_spend_usd", "best_fundable_ad",
                                                                   "supportable_usd")}
                                                for p in ev["capacity"]["per_scope"]]},
        })

    def _t_get_comparison(self, comparison_id: str):
        for c in self.evidence["comparisons"]:
            if c["comparison_id"] == comparison_id:
                return _json(c)
        raise KeyError(f"{comparison_id} is not a completed comparison for this case at as_of")

    def _creative(self, ad_id: str) -> dict:
        if ad_id not in self._ads:
            raise KeyError(f"{ad_id} is not a campaign ad delivered in this case")
        return self._ads[ad_id]["creative"]

    def _t_get_creative(self, ad_id: str):
        c = self._creative(ad_id)
        out = {"ad_id": ad_id, **c, "media_kind": None}
        if c["media_path"]:
            path = media.resolve_media(self.data_dir, c["media_path"])
            if media.is_video(path):
                out["media_kind"] = "video"
                out["video"] = media.video_info(path)
            else:
                out["media_kind"] = "image"
        return _json(out)

    def _t_get_video_segments(self, delivery_id: str):
        d = next((x for x in self.evidence["deliveries"] if x["delivery_id"] == delivery_id), None)
        if d is None:
            raise KeyError(f"{delivery_id} is not a delivery in this case")
        segs = []
        for s in d["video_segments"]:
            start, end = s["segment_start_ms"] / 1000, s["segment_end_ms"] / 1000
            segs.append({
                "segment_report_id": s["segment_report_id"],
                "window": f"{media.mmss(start)}–{media.mmss(end)}",
                "start_s": start, "end_s": end,
                "playbacks_at_start": s["playbacks_at_start"], "playbacks_at_end": s["playbacks_at_end"],
                "retained_pct": round(100 * s["playbacks_at_end"] / s["playbacks_at_start"], 2)
                if s["playbacks_at_start"] else None,
                "cta_clicks": s["cta_clicks"],
                "cta_clicks_per_second": round(s["cta_clicks"] / (end - start), 2)
                if s["cta_clicks"] is not None else None,
                "reported_on": s["reported_on"],
            })
        return _json({"delivery_id": delivery_id, "ad_id": d["ad_id"], "segments": segs,
                      "note": "Engagement counts only; they do not establish qualifying outcomes."})

    def _t_view_video_frames(self, ad_id: str, start_s: float, end_s: float, step_s: float):
        c = self._creative(ad_id)
        if not c["media_path"]:
            raise ValueError(f"{ad_id} has no media attachment")
        path = media.resolve_media(self.data_dir, c["media_path"])
        if not media.is_video(path):
            raise ValueError(f"{ad_id} media is not a video; use view_image")
        info = media.video_info(path)
        blocks = [{"type": "text", "text": f"{c['media_path']} duration {info['duration_s']}s. "
                                           "Timestamps are from the start of the original file."}]
        for t in media.timestamps(start_s, end_s, step_s, info["duration_s"]):
            jpg = media.frame_at(path, t)
            blocks.append({"type": "text", "text": f"Frame at {media.mmss(t)} ({t:.2f}s):"})
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                       "data": base64.standard_b64encode(jpg).decode()}})
        return blocks

    def _t_view_image(self, ad_id: str):
        c = self._creative(ad_id)
        if not c["media_path"]:
            raise ValueError(f"{ad_id} has no media attachment")
        path = media.resolve_media(self.data_dir, c["media_path"])
        mtype = media.image_media_type(path)
        if mtype is None:
            raise ValueError(f"{ad_id} media is not an image")
        return [{"type": "text", "text": c["media_path"]},
                {"type": "image", "source": {"type": "base64", "media_type": mtype,
                                             "data": base64.standard_b64encode(path.read_bytes()).decode()}}]

    def _t_submit_plan(self, **plan):
        errors = plan_shape_errors(plan)
        if self.request["objective"] == "net_value":
            from .economics import check_entry
            for e in plan.get("unit_economics") or []:
                errors += check_entry(self.evidence, e)
            bookable = {p["ad_id"] for p in self.evidence["placements"] if p["bookable"]}
            given = {e.get("ad_variant_id") for e in plan.get("unit_economics") or []}
            if self.request["outcome_value_usd"] is None and bookable - given:
                errors.append(f"objective net_value: unit_economics is missing for {sorted(bookable - given)}")
        if errors:
            raise ValueError("plan shape problems: " + "; ".join(errors))
        bad = record_check(plan, self.evidence, self.data_dir)
        if bad:
            items = [f"{c['check']}: {c['detail']}" if c["detail"] else c["check"] for c in bad]
            if self.record_check_refusals >= MAX_RECORD_CHECK_REFUSALS:
                # Fail closed: the attempt ends without a plan; nothing reaches plan.csv or output.csv.
                self.record_check_unresolved = items
                raise PlanRejected(f"plan still fails {len(bad)} blocking check(s) after "
                                   f"{MAX_RECORD_CHECK_REFUSALS} corrections: " + "; ".join(items))
            self.record_check_refusals += 1
            raise ValueError("plan refused by the blocking pre-submit checks; correct exactly these items "
                             f"and resubmit (correction {self.record_check_refusals} of "
                             f"{MAX_RECORD_CHECK_REFUSALS}):\n" + "\n".join(f"- {i}" for i in items))
        self.plan = plan
        return [{"type": "text", "text": "Plan received."}]


class PlanRejected(Exception):
    """A plan still failing blocking checks after the correction limit. Not caught by CaseTools.run,
    so it ends the attempt (run_agent raises AgentRunError and the attempt is not selected)."""


# Blocking pre-submit checks: every hard contract and evidence check in verify.py, computed from the
# source records on the row the plan would become. They cover: budget reconciliation, positive
# allocation lines, bookable scopes of this case, scope caps and ad limits, confirmed primary and
# secondary results at the cutoff, citations that exist and were available at the cutoff, figures
# supported by the cited record, recomputed decision metrics, recorded comparison arms, and
# timestamps inside the asset. verify.py re-runs all of them on the written row; it does not read
# anything the agent or this pre-check recorded. After MAX_RECORD_CHECK_REFUSALS corrections an
# unresolved violation raises PlanRejected and fails the attempt.
MAX_RECORD_CHECK_REFUSALS = 2


def record_check(plan: dict, evidence: dict, data_dir) -> list[dict]:
    from .output import plan_to_row
    from .verify import verify_row
    row = plan_to_row(plan, evidence)
    bad = [dict(c) for c in verify_row(row, data_dir) if not c["ok"]]
    for c in bad:  # say exactly what to fix where the verifier's own message is terse
        if c["check"] == "no negative amounts" and not c["detail"]:
            lines = [f"{a['ad_variant_id']} @ {a['scope_id']} ${a['allocation_usd']:g}"
                     for a in plan["allocations"] if a["allocation_usd"] <= 0]
            c["detail"] = (f"remove zero or negative allocation lines {lines}" if lines else
                           f"unallocated_budget_usd {plan['unallocated_budget_usd']:g} is negative")
        elif ": inside the " in c["check"] and not c["detail"]:
            c["detail"] = ("a timestamp in this reference is past the end of the video; timestamps are "
                           "minutes:seconds from the start of the original video")
    return bad


_SOURCE_ID = re.compile(r"(?:case|scope|delivery|outcome-report|secondary-report|ab-test|ad-limit|"
                        r"video-segment|ad)_\d+")


def plan_shape_errors(plan: dict) -> list[str]:
    """Shape-only validation. Decision quality is checked separately by verify.py."""
    errs = []
    for key in ("allocations", "creative_recommendations", "comparisons", "evidence_refs"):
        if not isinstance(plan.get(key), list) or not all(isinstance(x, dict) for x in plan.get(key, [])):
            errs.append(f"{key} must be an array of objects")
    if not isinstance(plan.get("unallocated_budget_usd"), (int, float)):
        errs.append("unallocated_budget_usd must be a number")
    if not isinstance(plan.get("rationale"), str) or not plan.get("rationale", "").strip():
        errs.append("rationale must be non-empty text")
    for i, c in enumerate(plan.get("comparisons") or []):
        for k in ("arms", "varied", "held_fixed"):
            if not isinstance(c.get(k), list) or not all(isinstance(x, str) for x in c.get(k, [])):
                errs.append(f"comparisons[{i}].{k} must be a list of strings")
        if c.get("status") == "proposed":
            if c.get("comparison_id") is not None:
                errs.append(f"comparisons[{i}] proposed tests use comparison_id null")
            if not c.get("decision_rule"):
                errs.append(f"comparisons[{i}] proposed tests need decision_rule")
        elif c.get("status") == "analyzed":
            if not c.get("comparison_id") or not c.get("finding"):
                errs.append(f"comparisons[{i}] analyzed comparisons need comparison_id and finding")
        else:
            errs.append(f"comparisons[{i}].status must be analyzed or proposed")
    for i, r in enumerate(plan.get("evidence_refs") or []):
        sid = r.get("source_id")
        if not isinstance(sid, str) or not _SOURCE_ID.fullmatch(sid):
            errs.append(f"evidence_refs[{i}].source_id {sid!r} is not a source ID such as outcome-report_12")
        if not isinstance(r.get("detail"), str) or not r.get("detail", "").strip():
            errs.append(f"evidence_refs[{i}].detail must be non-empty text")
    for i, a in enumerate(plan.get("allocations") or []):
        if not isinstance(a.get("allocation_usd"), (int, float)) or isinstance(a.get("allocation_usd"), bool):
            errs.append(f"allocations[{i}].allocation_usd must be a number")
        for k in ("ad_variant_id", "scope_id"):
            if not isinstance(a.get(k), str):
                errs.append(f"allocations[{i}].{k} must be a string")
    for i, e in enumerate(plan.get("unit_economics") or []):
        if not isinstance(e.get("value_per_outcome_usd"), (int, float)) or isinstance(e.get("value_per_outcome_usd"), bool):
            errs.append(f"unit_economics[{i}].value_per_outcome_usd must be a number")
        for k in ("ad_variant_id", "source_id"):
            if not isinstance(e.get(k), str):
                errs.append(f"unit_economics[{i}].{k} must be a string")
    for i, t in enumerate(plan.get("secondary_tolerance") or []):
        for k in ("denominator", "max_numerator_within_limit"):
            if not isinstance(t.get(k), int) or isinstance(t.get(k), bool):
                errs.append(f"secondary_tolerance[{i}].{k} must be an integer")
        for k in ("ad_variant_id", "scope_id", "source_id"):
            if not isinstance(t.get(k), str):
                errs.append(f"secondary_tolerance[{i}].{k} must be a string")
    return errs


def _json(obj) -> list[dict]:
    return [{"type": "text", "text": json.dumps(obj, ensure_ascii=False, default=str)}]


def _trace_view(blocks: list[dict]) -> list[dict]:
    """Trace-friendly copy: images are replaced by their hash and size."""
    out = []
    for b in blocks:
        if b["type"] == "image":
            raw = base64.standard_b64decode(b["source"]["data"])
            out.append({"type": "image", "media_type": b["source"]["media_type"],
                        "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)})
        else:
            out.append(b)
    return out
