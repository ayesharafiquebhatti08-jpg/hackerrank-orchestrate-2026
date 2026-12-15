"""Secondary metrics (the limit the client wants to protect), at the cutoff.

Each report gives ``numerator / denominator`` plus a review window
(``window_days``) that starts on the delivery date.

Status rules for the newest snapshot visible at ``as_of``:
  numerator NULL + settles_on        -> pending
  denominator 0                      -> unavailable (a rate of 0/0 is undefined)
  reported before window has ended   -> partial_window
  otherwise                          -> confirmed
  no snapshot visible                -> unavailable
"""

from __future__ import annotations

from collections import defaultdict

from .db import placeholders, query
from .status import CONFIRMED, PARTIAL_WINDOW, PENDING, UNAVAILABLE, add_days, latest_visible, to_date


def rate_pct(numerator, denominator) -> float | None:
    if numerator is None or not denominator:
        return None
    return round(numerator / denominator * 100, 2)


def meets_limit(value, operator: str, limit) -> bool | None:
    """True/False when the value is known, None when the evidence can't say."""
    if value is None or limit is None:
        return None
    if operator == "<=":
        return value <= limit
    if operator == ">=":
        return value >= limit
    if operator == "<":
        return value < limit
    if operator == ">":
        return value > limit
    raise ValueError(f"Unknown operator {operator!r}")


def resolve_secondary(snapshots: list[dict], delivery_date, as_of) -> dict:
    snap = latest_visible(snapshots, as_of)
    if snap is None:
        return {"value": None, "status": UNAVAILABLE, "source_id": None, "numerator": None,
                "denominator": None, "window_days": None, "reported_on": None, "settles_on": None,
                "window_ends_on": None, "superseded_ids": []}
    window_end = add_days(delivery_date, snap["window_days"]) if delivery_date else None
    if snap["numerator"] is None:
        status = PENDING
    elif not snap["denominator"]:
        status = UNAVAILABLE
    elif window_end and to_date(snap["reported_on"]) < window_end:
        status = PARTIAL_WINDOW
    else:
        status = CONFIRMED
    return {
        "value": rate_pct(snap["numerator"], snap["denominator"]) if status != UNAVAILABLE else None,
        "status": status,
        "source_id": snap["report_id"],
        "numerator": snap["numerator"],
        "denominator": snap["denominator"],
        "window_days": snap["window_days"],
        "reported_on": snap["reported_on"],
        "settles_on": snap["settles_on"],
        "window_ends_on": window_end.isoformat() if window_end else None,
        "superseded_ids": [s["report_id"] for s in snapshots if s["reported_on"] < snap["reported_on"]],
    }


def get_secondary(deliveries: list[dict], as_of, metric: str) -> dict[str, dict]:
    """Return ``{delivery_id: resolved secondary metric}`` for one metric name.

    ``deliveries`` are rows from the delivery tools (we need delivery_date
    to work out whether the review window has finished).
    """
    ids = [d["delivery_id"] for d in deliveries]
    rows = query(
        "secondary_reports",
        f"SELECT * FROM secondary_reports WHERE metric = ? AND delivery_id IN ({placeholders(ids)}) "
        "ORDER BY reported_on, report_id",
        [metric, *ids],
    )
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["delivery_id"]].append(r)
    return {
        d["delivery_id"]: {**resolve_secondary(grouped.get(d["delivery_id"], []), d["delivery_date"], as_of), "metric": metric}
        for d in deliveries
    }


def available_metric_names(delivery_ids) -> list[str]:
    """Secondary metric names recorded for these deliveries (any date)."""
    ids = list(delivery_ids)
    rows = query("secondary_reports", f"SELECT DISTINCT metric FROM secondary_reports WHERE delivery_id IN ({placeholders(ids)})", ids)
    return sorted(r["metric"] for r in rows)
