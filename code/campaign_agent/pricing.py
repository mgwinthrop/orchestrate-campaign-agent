"""Model prices used for cost estimates (USD per million tokens). No SDK import.

Source: Anthropic first-party API list prices (cached 2026-11-03):
  Claude Opus 5.5    input $4, output $20, cache reads $0.20; 5-minute cache writes at 1.25x input = $5
  Claude Sonnet 5.5  input $2, output $10, cache reads $0.10; 5-minute cache writes at 1.25x input = $2.50
Only models whose prices are known are listed. A call served by any other model, a 1-hour cache write, or a fast-mode
call has no price here, and reports show its cost as missing, not zero.

How the Messages API usage fields combine (they do not overlap):
    input_tokens                 uncached input only
    cache_creation_input_tokens  input written to the cache (= sum of the cache_creation TTL breakdown)
    cache_read_input_tokens      input read from the cache
    output_tokens                output, thinking included
    total input  = input_tokens + cache_creation_input_tokens + cache_read_input_tokens
    total tokens = total input + output_tokens
"""

from __future__ import annotations

PRICES_AS_OF = "2026-11-03"
PRICES = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_write_5m": 5.00, "cache_read": 0.20},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_write_5m": 2.50, "cache_read": 0.10},
}


def split_cache_writes(usage: dict) -> tuple[dict, list[str]]:
    """Cache-write tokens by TTL, and notes about assumptions made.

    The breakdown (usage.cache_creation) is used when present. Older traces only kept the
    total. The agent asks for the default 5-minute cache, so that total is treated as
    5-minute writes and noted.
    """
    total = usage.get("cache_creation_input_tokens") or 0
    breakdown = usage.get("cache_creation") or None
    if breakdown:
        w5 = breakdown.get("ephemeral_5m_input_tokens") or 0
        w1 = breakdown.get("ephemeral_1h_input_tokens") or 0
        notes = [] if w5 + w1 == total else [f"cache_creation breakdown {w5}+{w1} != total {total}"]
        return {"5m": w5, "1h": w1}, notes
    return {"5m": total, "1h": 0}, (["cache-write TTL not recorded; counted as 5-minute writes"] if total else [])


def call_cost(model: str, usage: dict) -> tuple[float | None, list[str]]:
    """Estimated USD for one call, or (None, reasons) when a needed price is missing."""
    price = PRICES.get(model)
    missing = []
    if price is None:
        return None, [f"no price for model {model}"]
    if usage.get("speed") not in (None, "standard"):
        return None, [f"no price for speed={usage.get('speed')} on {model}"]
    writes, notes = split_cache_writes(usage)
    if writes["1h"] and "cache_write_1h" not in price:
        missing.append(f"no 1-hour cache-write price for {model}")
    if missing:
        return None, missing
    cost = ((usage.get("input_tokens") or 0) * price["input"]
            + (usage.get("output_tokens") or 0) * price["output"]
            + writes["5m"] * price["cache_write_5m"]
            + writes["1h"] * price.get("cache_write_1h", 0)
            + (usage.get("cache_read_input_tokens") or 0) * price["cache_read"]) / 1e6
    return cost, notes
