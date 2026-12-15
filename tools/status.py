"""The evidence cutoff (``as_of``) and the five result statuses.

Beginner note -- why this file matters most:
    Each request is a decision made on a past date (``as_of``). The dataset
    also contains reports published *after* that date. Using them would be
    "looking into the future", so every tool filters through ``visible()``.

Status meanings (from dataset/output_json.md):
    confirmed       settled by the cutoff, safe to rely on
    pending         a report says the value is still being reviewed
    unavailable     no usable value at the cutoff (missing report, zero denominator)
    partial_window  the value covers only part of its measurement window
    projected       the value is a forecast, not an observation
"""

from __future__ import annotations

from datetime import date, timedelta

CONFIRMED = "confirmed"
PENDING = "pending"
UNAVAILABLE = "unavailable"
PARTIAL_WINDOW = "partial_window"
PROJECTED = "projected"
ALL_STATUSES = (CONFIRMED, PENDING, UNAVAILABLE, PARTIAL_WINDOW, PROJECTED)

# When several values are combined (e.g. two deliveries of one ad), the
# combined status is the *weakest* one. Higher number = weaker evidence.
_WEAKNESS = {CONFIRMED: 0, PROJECTED: 1, PARTIAL_WINDOW: 2, PENDING: 3, UNAVAILABLE: 4}


def to_date(value) -> date | None:
    """Parse 'YYYY-MM-DD' (or a date) into a date. Empty -> None."""
    if value in (None, ""):
        return None
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value).strip()[:10])


def visible(published_on, as_of) -> bool:
    """True when something published on ``published_on`` was known by ``as_of``."""
    pub, cutoff = to_date(published_on), to_date(as_of)
    return pub is not None and cutoff is not None and pub <= cutoff


def add_days(day, days: int) -> date:
    return to_date(day) + timedelta(days=int(days))


def weakest(statuses) -> str:
    """Combine statuses: the result is only as strong as its weakest part."""
    statuses = [s for s in statuses if s]
    if not statuses:
        return UNAVAILABLE
    return max(statuses, key=lambda s: _WEAKNESS[s])


def latest_visible(rows: list[dict], as_of, date_field: str = "reported_on") -> dict | None:
    """Among report snapshots, return the newest one published by ``as_of``.

    Later snapshots *replace* earlier ones in this dataset (e.g. a signed
    review replacing a cumulative count), so only the newest visible one counts.
    """
    seen = [r for r in rows if visible(r[date_field], as_of)]
    if not seen:
        return None
    return max(seen, key=lambda r: (r[date_field], r.get("report_id", "")))


def projected(value, basis: str) -> dict:
    """Wrap a forecast so it can never be mistaken for an observed result."""
    return {"value": value, "status": PROJECTED, "basis": basis}
