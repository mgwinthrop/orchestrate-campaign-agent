"""Usage and cost report for one run, from its saved traces. No model calls.

Membership (see campaign_agent/run_record.py):
- a recorded run (selection.json carries run_id): every attempt directory under the run
  root whose attempt.json has that run_id, so final, superseded, retried and failed
  attempts all count. Directories of another run, samples and experiments are listed as
  excluded.
- a legacy sample selection (no run_id): exactly the runs listed under "final" and
  "earlier". Nothing else in the folder counts.

Counting:
- trace.jsonl is the call ledger: one model_call event per API response, with the
  provider's usage. Each call counts once. Members are de-duplicated by path and calls by
  request_id. usage.json, when present, must agree with the trace, or the run is
  incomplete.
- input_tokens is uncached input. Cache writes and cache reads are separate fields and are
  added once each:
      total input  = input_tokens + cache_creation_input_tokens + cache_read_input_tokens
      total tokens = total input + output_tokens
  The cache_creation TTL breakdown splits cache_creation_input_tokens; it is never added on top.
- cost = uncached input * input price + output * output price + 5-minute writes * 5m write price
  + 1-hour writes * 1h write price + cache reads * read price (campaign_agent/pricing.py).
  A call without a known price makes the cost incomplete, never zero.
- Per-request averages divide by the number of requests in the run: the rows of its
  requests CSV when one is recorded, otherwise the distinct case IDs among its attempts.

Anything missing (no trace, an interrupted trace, usage.json disagreeing with the trace, a
token field missing, no price, or a request with no attempt) marks the report INCOMPLETE.

Provider reconciliation: a request whose response never arrived has no usage in the trace. If the
run folder holds provider_reconciliation.json (per-minute usage exported from the provider's usage
API), those requests are resolved from it: the file attributes each unrecorded billed request to an
attempt, the cost is computed here from its tokens, and every check window must balance exactly:
provider usage = recorded calls (by call time from the trace) + the unrecorded rows. A window that
does not balance, an attribution that does not add up, or a lost request the file does not cover
keeps the report INCOMPLETE.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_agent import pricing  # noqa: E402
from campaign_agent.run_record import attempt_members  # noqa: E402

TOKEN_FIELDS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")
PROVIDER = "Anthropic (Claude Messages API)"


def _json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def membership(selection_path: Path) -> dict:
    """The run's attempts: final and superseded ones, plus what was excluded and why."""
    selection_path = Path(selection_path).resolve()
    sel = _json(selection_path)
    root = selection_path.parent
    final = {cid: (root / rel).resolve() for cid, rel in sel.get("final", {}).items()}
    problems, members = [], {}
    run_id = sel.get("run_id")
    if run_id:
        dirs, excluded = attempt_members(root, run_id)
        for d in dirs:
            members[d] = {"case_id": _json(d / "attempt.json")["case_id"], "dir": d, "source": "ledger",
                          "attempt": _json(d / "attempt.json")}
    else:
        excluded = []
        problems_note = ("legacy selection: membership is the explicit final/earlier list; attempts made before "
                         "the run ledger existed were not kept, so earlier calls may be missing")
        listed = [(cid, p) for cid, p in final.items()] + \
                 [(e["case_id"], (root / e["run"]).resolve()) for e in sel.get("earlier", [])]
        for cid, d in listed:
            members.setdefault(d, {"case_id": cid, "dir": d, "source": "listed", "attempt": None})
    for cid, d in final.items():
        if d not in members:
            problems.append(f"{cid}: final attempt {d} is not a member of this run")
        elif members[d]["case_id"] != cid:
            problems.append(f"{cid}: final attempt {d} belongs to {members[d]['case_id']}")
    for m in members.values():
        m["role"] = "final" if final.get(m["case_id"]) == m["dir"] else "superseded"
    member_dirs = set(members)
    for trace in sorted(root.rglob("trace.jsonl")):
        d = trace.parent.resolve()
        if d not in member_dirs and not (d / "attempt.json").exists():
            excluded.append({"dir": str(d), "why": "not listed and no attempt.json (another run, sample or experiment)"})
    requests = None
    if sel.get("requests"):
        requests = (root / sel["requests"]).resolve()
    legacy_note = None if run_id else problems_note
    return {"legacy_note": legacy_note, "selection": str(selection_path), "run_id": run_id, "kind": sel.get("kind", "sample" if not run_id else None),
            "requests": requests, "final": final, "members": sorted(members.values(), key=lambda m: str(m["dir"])),
            "excluded": excluded, "problems": problems}


def _zero():
    return {"model_calls": 0, "input_tokens": 0, "cache_write_5m_tokens": 0, "cache_write_1h_tokens": 0,
            "cache_read_input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0.0}


def _add(acc: dict, raw: dict, cost) -> None:
    writes, _ = pricing.split_cache_writes(raw)
    acc["model_calls"] += 1
    acc["input_tokens"] += raw.get("input_tokens") or 0
    acc["cache_write_5m_tokens"] += writes["5m"]
    acc["cache_write_1h_tokens"] += writes["1h"]
    acc["cache_read_input_tokens"] += raw.get("cache_read_input_tokens") or 0
    acc["output_tokens"] += raw.get("output_tokens") or 0
    if cost is None or acc["estimated_cost_usd"] is None:
        acc["estimated_cost_usd"] = None
    else:
        acc["estimated_cost_usd"] += cost


def _finish(acc: dict) -> dict:
    acc["total_input_tokens"] = (acc["input_tokens"] + acc["cache_write_5m_tokens"] + acc["cache_write_1h_tokens"]
                                 + acc["cache_read_input_tokens"])
    acc["total_tokens"] = acc["total_input_tokens"] + acc["output_tokens"]
    if acc["estimated_cost_usd"] is not None:
        acc["estimated_cost_usd"] = round(acc["estimated_cost_usd"], 6)
    return acc



# --------------------------------------------------------------------------- calls with unknown usage
# A request that was sent but whose response never arrived (the client timed out or lost the
# connection) has no usage in the trace. The provider may or may not have processed and billed it.
# Its tokens and cost are reported as unknown, with an upper bound on exposure built only from
# exact figures in the trace and documented limits:
#   input  <= previous call's total input + its output tokens + the new tool results, where text
#             is bounded by its UTF-8 bytes (+20 per block) and an image by width*height/750
#             (the published image-token formula; resizing only lowers it)
#   output <= the request's max_tokens (MAX_TOKENS below, from campaign_agent/agent.py)
#   requests <= 1 + the SDK's default max_retries (2), all at the highest input rate.
MAX_TOKENS = 16000
SDK_MAX_REQUESTS = 3
# Connect-phase failures: no connection was made, so the request was never sent.
_NOT_SENT = ("ConnectError", "ConnectTimeout")
_LOST = ("APITimeoutError", "APIConnectionError", "ReadTimeout", "ConnectError", "RemoteProtocolError")


def _image_px(path: Path):
    """(width, height) from a JPEG or PNG header, or None."""
    import struct
    try:
        b = path.read_bytes()
    except OSError:
        return None
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", b[16:24])
    if b[:2] == b"\xff\xd8":
        i = 2
        while i < len(b) - 9:
            if b[i] != 0xFF:
                i += 1
                continue
            marker, seg = b[i + 1], struct.unpack(">H", b[i + 2:i + 4])[0]
            if marker in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", b[i + 5:i + 9])
                return w, h
            i += 2 + seg
    return None


def lost_call(events: list[dict], data_dir: Path) -> dict | None:
    """The pending request of an attempt that ended in a transport error, with its exposure bound."""
    end = next((e for e in reversed(events) if e.get("type") == "run_end"), None)
    calls = [i for i, e in enumerate(events) if e.get("type") == "model_call"]
    requests = [i for i, e in enumerate(events) if e.get("type") == "model_request"]
    if requests:
        # Traces that log each request before sending it: a request after the last answered call,
        # in an attempt that did not complete, was sent without a response being received.
        if not (requests[-1] > (calls[-1] if calls else -1) and (end is None or end.get("status") != "completed")):
            return None
        if end and any(n in _NOT_SENT for n in end.get("error_chain") or []):
            return None  # failed while connecting: the request never left the client
        sent_at = events[requests[-1]].get("ts")
    else:
        # Older traces: infer the pending request from a transport error at the end of the attempt.
        if not end or end.get("status") != "error" or not any(k in (end.get("error") or "") for k in _LOST):
            return None
        sent_at = None
    entry = {"error": (end or {}).get("error") or "attempt interrupted (no run_end)", "tokens": "unknown",
             "cost": "unknown", "sent_at": sent_at}
    if not calls:
        return dict(entry, bound=None, bound_note="no earlier call to bound the request from")
    last = events[calls[-1]]
    u = last.get("usage") or {}
    prev_input = sum(u.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    added, images, unknown_images = 0, 0, []
    for e in events[calls[-1] + 1:]:
        if e.get("type") != "tool_call":
            continue
        blocks = e.get("output") or []
        if isinstance(blocks, str):
            added += len(blocks.encode("utf-8")) + 20
            continue
        media = None
        for b in blocks:
            if b.get("type") == "text":
                added += len((b.get("text") or "").encode("utf-8")) + 20
                media = b.get("text") if str(b.get("text", "")).startswith("media/") else media
            elif b.get("type") == "image":
                px = _image_px(data_dir / media) if media else None
                if px is None and b.get("width") and b.get("height"):
                    px = (b["width"], b["height"])
                if px is None:
                    unknown_images.append(e.get("tool"))
                else:
                    images += -(-px[0] * px[1] // 750)
    if unknown_images:
        return dict(entry, bound=None, bound_note=f"image size unknown for {unknown_images}")
    model = last.get("model")
    price = pricing.PRICES.get(model)
    in_max = prev_input + (u.get("output_tokens") or 0) + added + images
    if price is None:
        return dict(entry, bound=None, bound_note=f"no price for {model}")
    rate_in = max(price["input"], price["cache_write_5m"], price.get("cache_write_1h") or 0)
    per_request = (in_max * rate_in + MAX_TOKENS * price["output"]) / 1e6
    return dict(entry, model=model, bound={
        "input_tokens_max_per_request": in_max, "output_tokens_max_per_request": MAX_TOKENS,
        "requests_max": SDK_MAX_REQUESTS, "input_rate_usd_per_mtok": rate_in,
        "cost_usd_max": round(per_request * SDK_MAX_REQUESTS, 4)}, bound_note="")


def _rel(path) -> str:
    """A path relative to the repository root when it lies inside it (reports must not carry home paths)."""
    root = Path(__file__).resolve().parents[2]
    try:
        return Path(path).resolve().relative_to(root).as_posix()
    except ValueError:
        return Path(path).name


# --------------------------------------------------------------------------- provider reconciliation
RECONCILIATION = "provider_reconciliation.json"
_RFIELDS = ("uncached_input_tokens", "cache_write_5m_tokens", "cache_write_1h_tokens", "cache_read_input_tokens",
            "output_tokens")


def _ts(s: str) -> datetime:
    s = s.strip().replace("Z", "+0000")
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M%z"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    raise ValueError(f"unrecognised time {s!r}")


def call_times(events: list[dict]) -> list[datetime | None]:
    """When each model_call's response arrived: its ts when logged, otherwise run_start + elapsed call seconds."""
    start = next((e.get("started_at") for e in events if e.get("type") == "run_start"), None)
    cur = _ts(start) if start else None
    out = []
    for e in events:
        if e.get("type") != "model_call":
            continue
        if e.get("ts"):
            cur = _ts(e["ts"])
        elif cur is not None:
            cur = cur + timedelta(seconds=e.get("seconds") or 0)
        out.append(cur)
    return out


def _as_raw(row: dict) -> dict:
    """A reconciliation row in the Messages API usage shape, so it is priced like any call."""
    return {"input_tokens": row["uncached_input_tokens"],
            "cache_creation_input_tokens": row["cache_write_5m_tokens"] + row["cache_write_1h_tokens"],
            "cache_creation": {"ephemeral_5m_input_tokens": row["cache_write_5m_tokens"],
                               "ephemeral_1h_input_tokens": row["cache_write_1h_tokens"]},
            "cache_read_input_tokens": row["cache_read_input_tokens"], "output_tokens": row["output_tokens"]}


def reconcile(path: Path, run_id: str | None, timed_calls: list[tuple], unknown_calls: list[dict]) -> dict:
    """Apply a provider reconciliation file. Returns {problems, notes, rows, by_model, resolved}."""
    rec = _json(path)
    problems, notes = [], []
    if rec.get("run_id") != run_id:
        return {"problems": [f"{path.name} is for run {rec.get('run_id')!r}, not {run_id!r}"], "notes": [],
                "rows": [], "by_model": {}, "resolved": {}, "source": rec.get("source")}
    rows = rec.get("unrecorded_billed") or []
    for r in rows + (rec.get("provider_minutes") or []):
        missing = [f for f in ("minute", "model", "requests") + _RFIELDS if r.get(f) is None]
        if missing:
            problems.append(f"{path.name}: a row for {r.get('minute')} lacks {missing}")
    if problems:
        return {"problems": problems, "notes": notes, "rows": [], "by_model": {}, "resolved": {}, "source": rec.get("source")}
    # Each check window must balance exactly: provider = recorded calls in the window + unrecorded rows.
    for lo, hi in rec.get("check_windows") or []:
        lo_t, hi_t = _ts(lo), _ts(hi)
        inside = lambda m: lo_t <= _ts(m) < hi_t
        prov = {f: sum(r[f] for r in rec["provider_minutes"] if inside(r["minute"])) for f in ("requests",) + _RFIELDS}
        unrec = {f: sum(r[f] for r in rows if inside(r["minute"])) for f in ("requests",) + _RFIELDS}
        recd = dict.fromkeys(("requests",) + _RFIELDS, 0)
        for t, raw, *_ in timed_calls:
            if t is not None and lo_t <= t < hi_t:
                writes, _ = pricing.split_cache_writes(raw)
                recd["requests"] += 1
                recd["uncached_input_tokens"] += raw.get("input_tokens") or 0
                recd["cache_write_5m_tokens"] += writes["5m"]
                recd["cache_write_1h_tokens"] += writes["1h"]
                recd["cache_read_input_tokens"] += raw.get("cache_read_input_tokens") or 0
                recd["output_tokens"] += raw.get("output_tokens") or 0
        off = {f: prov[f] - recd[f] - unrec[f] for f in prov if prov[f] - recd[f] - unrec[f]}
        if off:
            problems.append(f"{path.name}: window {lo} to {hi} does not balance (provider - recorded - unrecorded = {off})")
        else:
            notes.append(f"provider usage {lo} to {hi} balances: {prov['requests']} provider requests = "
                         f"{recd['requests']} recorded + {unrec['requests']} unrecorded, every token field equal")
    # Attributions must add up, and must name attempts of this run.
    resolved = {}
    for r in rows:
        n = sum(a.get("requests") or 0 for a in r.get("attributed_to") or [])
        if n != r["requests"]:
            problems.append(f"{path.name}: {r['minute']} has {r['requests']} requests but attributes {n}")
        for a in r.get("attributed_to") or []:
            key = (a["case_id"], a["attempt"])
            resolved.setdefault(key, []).append({"minute": r["minute"], "requests": a["requests"], "what": a.get("what", "")})
    known = {(x[2], x[3]) for x in timed_calls}
    for key in resolved:
        if key not in known:
            problems.append(f"{path.name}: attributes requests to {key[0]}/{key[1]}, which is not an attempt of this run")
    by_model = {}
    for r in rows:
        cost, why = pricing.call_cost(r["model"], _as_raw(r))
        if cost is None:
            problems.extend(f"{path.name} {r['minute']}: {w}" for w in why)
        acc = by_model.setdefault(r["model"], _zero())
        _add(acc, _as_raw(r), cost)
        acc["model_calls"] += r["requests"] - 1  # _add counts one call per row; a row holds several requests
        r["estimated_cost_usd"] = None if cost is None else round(cost, 6)
    return {"problems": problems, "notes": notes, "rows": rows, "by_model": {k: _finish(v) for k, v in by_model.items()},
            "resolved": resolved, "source": rec.get("source"), "per_call_split": rec.get("per_call_split")}


def collect(selection_path: Path, data_dir: Path | None = None) -> dict:
    mem = membership(selection_path)
    problems, notes = list(mem["problems"]), ([mem["legacy_note"]] if mem["legacy_note"] else [])
    seen_ids, by_model, overall, attempts, unknown_calls = set(), {}, _zero(), [], []
    timed_calls = []  # (response time, raw usage, case_id, attempt) for every counted call
    data_dir = Path(data_dir) if data_dir else Path(__file__).resolve().parents[2] / "dataset"
    for m in mem["members"]:
        d, label = m["dir"], f"{m['case_id']}/{Path(m['dir']).name}"
        att = _zero()
        trace = d / "trace.jsonl"
        info = {"case_id": m["case_id"], "dir": str(d), "role": m["role"],
                "status": (m["attempt"] or {}).get("status", "legacy (no attempt.json)")}
        if not trace.is_file():
            problems.append(f"{label}: no trace.jsonl, so its model calls are unknown")
            attempts.append(dict(info, usage=None))
            continue
        events = [json.loads(l) for l in trace.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not any(e.get("type") == "run_end" for e in events):
            problems.append(f"{label}: trace has no run_end; the attempt was interrupted and a call may be missing")
        lost = lost_call(events, data_dir)
        if lost:
            unknown_calls.append(dict(lost, case_id=m["case_id"], attempt=Path(d).name, role=m["role"], label=label))
        times = iter(call_times(events))
        for e in (e for e in events if e.get("type") == "model_call"):
            t = next(times, None)
            raw = e.get("usage") or {}
            rid = e.get("request_id")
            if rid and rid in seen_ids:
                notes.append(f"{label}: request_id {rid} already counted in another attempt; counted once")
                continue
            if rid:
                seen_ids.add(rid)
            timed_calls.append((t, e.get("usage") or {}, m["case_id"], Path(d).name))
            if any(raw.get(k) is None for k in TOKEN_FIELDS):
                problems.append(f"{label}: model call {rid} lacks usage fields "
                                f"{[k for k in TOKEN_FIELDS if raw.get(k) is None]}")
            model = e.get("model") or "unknown"
            cost, why = pricing.call_cost(model, raw)
            if cost is None:
                problems.extend(f"{label}: {w}" for w in why)
            else:
                notes.extend(f"{label}: {w}" for w in why)
            for acc in (att, by_model.setdefault(model, _zero()), overall):
                _add(acc, raw, cost)
        usage_json = d / "usage.json"
        if usage_json.is_file():
            u = _json(usage_json)
            mine = {"model_calls": att["model_calls"], "input_tokens": att["input_tokens"],
                    "cache_creation_input_tokens": att["cache_write_5m_tokens"] + att["cache_write_1h_tokens"],
                    "cache_read_input_tokens": att["cache_read_input_tokens"], "output_tokens": att["output_tokens"]}
            diff = {k: (u.get(k), v) for k, v in mine.items() if u.get(k) != v}
            if diff:
                problems.append(f"{label}: usage.json disagrees with the trace {diff}")
        else:
            notes.append(f"{label}: no usage.json; counted from the trace")
        attempts.append(dict(info, usage=_finish(att)))

    # Requests the traces could not account for: resolved from the provider's records when the run has them.
    rec_path = Path(mem["selection"]).parent / RECONCILIATION
    rec = reconcile(rec_path, mem["run_id"], timed_calls, unknown_calls) if rec_path.is_file() else None
    if rec:
        problems += rec["problems"]
        notes += rec["notes"]
    for c in unknown_calls:
        sends = (rec or {}).get("resolved", {}).get((c["case_id"], c["attempt"])) if rec and not rec["problems"] else None
        if sends:
            c.update(status="billed (provider-confirmed)", provider_requests=sum(x["requests"] for x in sends),
                     provider_minutes=[x["minute"] for x in sends])
            continue
        c["status"] = "unknown"
        b = c["bound"]
        problems.append(f"{c['label']}: a request was sent but its response never arrived ({c['error'][:60]}); "
                        "its tokens and cost are unknown and not in the recorded totals"
                        + (f" (upper-bound exposure {_usd(b['cost_usd_max'])})" if b else
                           f" (no upper bound: {c['bound_note']})"))

    cases = sorted({m["case_id"] for m in mem["members"]})
    expected = None
    if mem["requests"]:
        if not Path(mem["requests"]).is_file():
            problems.append(f"requests file {mem['requests']} not found")
        else:
            with Path(mem["requests"]).open(newline="", encoding="utf-8") as fh:
                expected = [r["case_id"] for r in csv.DictReader(fh)]
            missing = [c for c in expected if c not in cases]
            if missing:
                problems.append(f"{len(missing)} request(s) have no attempt in this run: {missing[:10]}"
                                + (" ..." if len(missing) > 10 else ""))
    n_requests = len(expected) if expected is not None else len(cases)
    overall = _finish(overall)
    by_model = {k: _finish(v) for k, v in sorted(by_model.items())}
    per_request = None
    if n_requests:
        per_request = {k: round(overall[k] / n_requests, 2) for k in
                       ("model_calls", "input_tokens", "output_tokens", "total_tokens")}
        per_request["estimated_cost_usd"] = (None if overall["estimated_cost_usd"] is None
                                             else round(overall["estimated_cost_usd"] / n_requests, 6))
    unresolved = [c for c in unknown_calls if c["status"] == "unknown"]
    bounds = [c["bound"]["cost_usd_max"] if c["bound"] else None for c in unresolved]
    exposure = None if None in bounds else round(sum(bounds), 4)
    recorded = overall["estimated_cost_usd"]
    confirmed = None
    if rec and rec["rows"] and not rec["problems"]:
        acc = _zero()
        for v in rec["by_model"].values():
            for k in acc:
                if k == "estimated_cost_usd":
                    acc[k] = None if v[k] is None or acc[k] is None else acc[k] + v[k]
                else:
                    acc[k] += v[k]
        confirmed = _finish(acc)
    billed = None
    if confirmed is not None:
        billed = {k: (None if overall[k] is None or confirmed[k] is None else overall[k] + confirmed[k])
                  for k in overall}
        if billed["estimated_cost_usd"] is not None:
            billed["estimated_cost_usd"] = round(billed["estimated_cost_usd"], 6)
    base = billed["estimated_cost_usd"] if billed else recorded
    if per_request is not None and billed is not None:
        per_request["billed_cost_usd"] = (None if billed["estimated_cost_usd"] is None
                                          else round(billed["estimated_cost_usd"] / n_requests, 6))
        per_request["billed_model_calls"] = round(billed["model_calls"] / n_requests, 2)
    return {"unknown_calls": unknown_calls, "unknown_exposure_usd_max": exposure,
            "potential_total_usd_max": (None if exposure is None or base is None else round(base + exposure, 4)),
            "reconciliation": None if rec is None else {
                "file": RECONCILIATION, "source": rec["source"], "rows": rec["rows"], "by_model": rec["by_model"],
                "confirmed": confirmed, "per_call_split": rec.get("per_call_split"),
                "resolved": {f"{k[0]}/{k[1]}": v for k, v in rec["resolved"].items()}},
            "billed_total": billed,
            "selection": mem["selection"], "run_id": mem["run_id"], "kind": mem["kind"],
            "provider": PROVIDER, "prices_as_of": pricing.PRICES_AS_OF,
            "prices": {m: p for m, p in pricing.PRICES.items() if m in by_model},  # models that answered
            "requests_in_run": n_requests, "requests_source": _rel(mem["requests"]) if mem["requests"] else
            "distinct case IDs among the run's attempts",
            "attempts": attempts, "final_attempts": len(mem["final"]),
            "superseded_attempts": sum(a["role"] != "final" for a in attempts),
            "by_model": by_model, "overall": overall, "per_request": per_request,
            "excluded": mem["excluded"], "problems": problems, "notes": notes, "complete": not problems}


def _n(v):
    return "missing" if v is None else f"{v:,}"


def _usd(v, digits=4):
    return "**missing (incomplete)**" if v is None else f"${v:,.{digits}f}"


def render(u: dict, label: str, command: str, meta: dict) -> str:
    o = u["overall"]
    out = [f"# Usage report: {label}", ""]
    if label.upper() != "SCORED":
        out += [f"> **{label} report.** This is not the scored run's usage report. It covers the runs in "
                f"`{Path(u['selection']).name}`.", ""]
    out += [f"Generated by `{command}` from saved traces. No model calls were made to produce it.", "",
            f"- **Status:** {('complete for the listed attempts only (legacy selection; see Notes)' if not u['run_id'] else 'complete') if u['complete'] else '**INCOMPLETE**: see Problems'}",
            f"- **Run:** {u['run_id'] or 'legacy selection (explicit list, no attempt ledger)'}; kind {u['kind']}",
            f"- **Provider:** {u['provider']}",
            f"- **Requests in the run:** {u['requests_in_run']} ({u['requests_source']})",
            f"- **Attempts counted:** {len(u['attempts'])} ({u['final_attempts']} final, "
            f"{u['superseded_attempts']} superseded or failed)",
            f"- **Prices:** USD per million tokens as of {u['prices_as_of']}: "
            + "; ".join(f"{m}: input ${p['input']}, output ${p['output']}, 5-minute cache write "
                        f"${p['cache_write_5m']}, cache read ${p['cache_read']}" for m, p in u["prices"].items()),
            "", "## Totals by model", "",
            "Recorded calls only: calls whose response arrived with usage. "
            + ("See *Billed requests missing from the traces* for the rest and the run's total billed usage."
               if (u.get("reconciliation") or {}).get("rows") else "See *Calls with unknown usage* for the rest."), "",
            "| provider | model | calls | uncached input | cache write | cache read | total input | output | total tokens | recorded est. cost |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    rows = list(u["by_model"].items()) + [("**all models**", o)]
    for name, m in rows:
        out.append(f"| Anthropic | {name} | {_n(m['model_calls'])} | {_n(m['input_tokens'])} | "
                   f"{_n(m['cache_write_5m_tokens'] + m['cache_write_1h_tokens'])} | {_n(m['cache_read_input_tokens'])} | "
                   f"{_n(m['total_input_tokens'])} | {_n(m['output_tokens'])} | {_n(m['total_tokens'])} | "
                   f"{_usd(m['estimated_cost_usd'])} |")
    rc, unresolved = u.get("reconciliation"), [c for c in u.get("unknown_calls") or [] if c.get("status") != "billed (provider-confirmed)"]
    resolved = [c for c in u.get("unknown_calls") or [] if c.get("status") == "billed (provider-confirmed)"]
    if rc and rc.get("rows"):
        cf, bt = rc["confirmed"], u["billed_total"]
        src = rc.get("source") or {}
        out += ["", "## Billed requests missing from the traces (provider-confirmed)", "",
                "Some requests reached the provider and were billed, but no response reached the agent (the machine "
                "slept mid-run; the SDK timed out and retried during brief network wakes). The traces cannot show "
                "them. They are taken from the provider's usage records in "
                f"`{rc['file']}` ({src.get('endpoint', 'provider usage API')}, 1-minute buckets, data refreshed "
                f"{src.get('data_refreshed_at', 'unknown')}). Cost is computed here from their tokens at the prices above.", "",
                "| minute (UTC) | model | requests | uncached input | cache write | cache read | output | est. cost | attempts |",
                "|---|---|---|---|---|---|---|---|---|"]
        for r in rc["rows"]:
            who = "; ".join(f"{a['case_id']}/{a['attempt']}: {a.get('what', '')}" for a in r.get("attributed_to") or [])
            out.append(f"| {r['minute']} | {r['model']} | {r['requests']} | {_n(r['uncached_input_tokens'])} | "
                       f"{_n(r['cache_write_5m_tokens'] + r['cache_write_1h_tokens'])} | {_n(r['cache_read_input_tokens'])} | "
                       f"{_n(r['output_tokens'])} | {_usd(r.get('estimated_cost_usd'))} | {who} |")
        out += [f"| **total** | | {_n(cf['model_calls'])} | {_n(cf['input_tokens'])} | "
                f"{_n(cf['cache_write_5m_tokens'] + cf['cache_write_1h_tokens'])} | {_n(cf['cache_read_input_tokens'])} | "
                f"{_n(cf['output_tokens'])} | {_usd(cf['estimated_cost_usd'])} | |", "",
                f"- **Recorded calls (traces):** {_n(o['model_calls'])} calls, {_usd(o['estimated_cost_usd'])}",
                f"- **Provider-confirmed, not in traces:** {_n(cf['model_calls'])} requests, {_usd(cf['estimated_cost_usd'])}",
                f"- **Total billed usage for the run:** {_n(bt['model_calls'])} requests, {_n(bt['total_tokens'])} tokens, "
                f"**{_usd(bt['estimated_cost_usd'])}** estimated at list prices",
                "- Check: in every reconciled window the provider's per-minute usage equals the recorded calls "
                "(placed by when their responses arrived) plus the rows above, request for request and token for "
                "token (see Notes). The report would be incomplete if any window did not balance.",
                f"- {rc.get('per_call_split') or ''}"]
        if resolved:
            out += ["", "Requests the traces showed as sent without a response, now resolved:", "",
                    "| case | attempt | role | trace error | provider status | billed sends |", "|---|---|---|---|---|---|"]
            for c in resolved:
                out.append(f"| {c['case_id']} | {c['attempt']} | {c['role']} | {c['error'][:40]} | {c['status']} | "
                           f"{c['provider_requests']} ({', '.join(c['provider_minutes'])}) |")
    if unresolved:
        exp = u["unknown_exposure_usd_max"]
        out += ["", "## Calls with unknown usage", "",
                f"{len(unresolved)} request(s) were sent but their responses never arrived. The provider may "
                "or may not have processed and billed them. Their tokens and cost are **unknown** and are **not** in "
                "the recorded totals above.", "",
                "| case | attempt | role | error | tokens | actual cost | max input/request | max output/request | max requests | upper-bound exposure |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for c in unresolved:
            b = c["bound"]
            out.append(f"| {c['case_id']} | {c['attempt']} | {c['role']} | {c['error'][:40]} | unknown | unknown | "
                       + (f"{_n(b['input_tokens_max_per_request'])} | {_n(b['output_tokens_max_per_request'])} | "
                          f"{b['requests_max']} | {_usd(b['cost_usd_max'])} |" if b else
                          f"n/a | n/a | n/a | not bounded ({c['bound_note']}) |"))
        out += ["",
                f"- **Recorded estimated cost:** {_usd(o['estimated_cost_usd'])} (calls with usage only; not the exact total spend)",
                f"- **Upper-bound exposure of unknown calls:** {_usd(exp) if exp is not None else 'not bounded'}",
                f"- **Potential total, upper bound:** {_usd(u['potential_total_usd_max']) if u['potential_total_usd_max'] is not None else 'not bounded'}",
                "- How the bound is built: input ≤ the previous call's exact total input + its exact output + the "
                "new tool results (text ≤ its UTF-8 bytes + 20 per block; each image ≤ width × height ÷ 750 tokens); "
                f"output ≤ the request's max_tokens ({MAX_TOKENS:,}); up to {SDK_MAX_REQUESTS} requests (the SDK's "
                "default 2 retries); all input priced at the highest input rate. Actual spend is at least the "
                "recorded cost and at most the potential total."]
    pr = u["per_request"]
    if pr:
        out += ["", f"## Per request (÷ {u['requests_in_run']} requests)", "",
                f"- Model calls: {pr['model_calls']}",
                f"- Input tokens (uncached): {pr['input_tokens']:,}; output tokens: {pr['output_tokens']:,}; "
                f"total tokens (all input incl. cache + output): {pr['total_tokens']:,}",
                f"- Recorded estimated cost: {_usd(pr['estimated_cost_usd'], 6)}"
                + (" (excludes calls with unknown usage)" if unresolved else
                   " (traced calls only)" if pr.get("billed_cost_usd") is not None else "")]
        if pr.get("billed_cost_usd") is not None:
            out.append(f"- Total billed (traced + provider-confirmed): {pr['billed_model_calls']} requests, "
                       f"{_usd(pr['billed_cost_usd'], 6)}")
    out += ["", "## Attempts", "", "| case | attempt | role | status | calls | total tokens | est. cost |",
            "|---|---|---|---|---|---|---|"]
    for a in u["attempts"]:
        us = a["usage"]
        out.append(f"| {a['case_id']} | {Path(a['dir']).name} | {a['role']} | {a['status']} | "
                   f"{_n(us and us['model_calls'])} | {_n(us and us['total_tokens'])} | "
                   f"{_usd(us and us['estimated_cost_usd']) if us else '**missing**'} |")
    out += ["", "## How tokens and cost are counted", "",
            "- `input_tokens` is uncached input only. Cache writes (`cache_creation_input_tokens`) and cache "
            "reads (`cache_read_input_tokens`) are separate fields, each added once to total input. The TTL "
            "breakdown splits the cache-write count and is never added on top of it.",
            "- Total tokens = uncached input + cache writes + cache reads + output (thinking is billed as output).",
            "- Cost prices each field at its own rate. A call with no known price (another model, a 1-hour "
            "cache write, fast mode) leaves the cost **missing**, never zero.",
            "- Each model call is counted once from `trace.jsonl`, de-duplicated by `request_id`. "
            "`usage.json` must agree with the trace.",
            "- A call appears in the trace only when its response arrived. A request whose response never "
            "arrived (timeout or dropped connection) has unknown usage; it is listed separately with an "
            "upper-bound exposure and the report is marked incomplete. Retries the SDK makes before a "
            "successful response are not visible in the trace.",
            f"- When the run folder holds `{RECONCILIATION}` (provider usage records), such requests and any "
            "unseen retries are resolved from it: each window it covers must balance exactly against the traced "
            "calls, and only then are those requests counted as billed and the unknown entries cleared."]
    if u["problems"]:
        out += ["", "## Problems (report incomplete)", ""] + [f"- {p}" for p in u["problems"]]
    if u["notes"]:
        out += ["", "## Notes", ""] + [f"- {n}" for n in sorted(set(u["notes"]))]
    if u["excluded"]:
        out += ["", "## Excluded from this run", ""] + [f"- `{e['dir']}`: {e['why']}" for e in u["excluded"]]
    out += ["", report_meta(dict(meta, report="usage", complete=u["complete"]))]
    return "\n".join(out) + "\n"


META_PREFIX = "<!-- report-meta: "


def report_meta(meta: dict) -> str:
    return META_PREFIX + json.dumps(meta, sort_keys=True) + " -->"


def read_meta(text: str) -> dict | None:
    for line in reversed(text.splitlines()):
        if line.startswith(META_PREFIX) and line.endswith("-->"):
            return json.loads(line[len(META_PREFIX):-3].strip())
    return None
