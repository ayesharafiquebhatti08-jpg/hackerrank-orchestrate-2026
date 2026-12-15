"""Qualifying outcomes and funnel counts, resolved at the cutoff.

Each (delivery, event) can have several snapshots over time:
  * a pending snapshot: ``count`` is NULL and ``settles_on`` says when it settles
  * a cumulative snapshot that a later "signed review" replaces (often lower!)
  * a final reconciled snapshot

Rule: use the newest snapshot published by ``as_of``. Then
  count present             -> confirmed
  count NULL + settles_on   -> pending   (keep settles_on so the agent can
                                          say "arrives on <date>")
  no snapshot visible       -> unavailable
"""

from __future__ import annotations

from collections import defaultdict

from .db import placeholders, query
from .status import CONFIRMED, PENDING, UNAVAILABLE, latest_visible


def _all_reports(delivery_ids) -> list[dict]:
    ids = list(delivery_ids)
    return query(
        "outcome_reports",
        f"SELECT * FROM outcome_reports WHERE delivery_id IN ({placeholders(ids)}) ORDER BY reported_on, report_id",
        ids,
    )


def resolve_snapshot(snapshots: list[dict], as_of) -> dict:
    """Pick the snapshot that applies at ``as_of`` and label its status."""
    snap = latest_visible(snapshots, as_of)
    if snap is None:
        return {"count": None, "status": UNAVAILABLE, "source_id": None, "reported_on": None,
                "settles_on": None, "measurement_definition": None, "superseded_ids": []}
    status = PENDING if snap["count"] is None else CONFIRMED
    older = [s["report_id"] for s in snapshots if s["reported_on"] < snap["reported_on"]]
    return {
        "count": snap["count"],
        "status": status,
        "source_id": snap["report_id"],
        "reported_on": snap["reported_on"],
        "settles_on": snap["settles_on"],
        "stage": snap["stage"],
        "measurement_definition": snap["measurement_definition"],
        "superseded_ids": older,
    }


def get_outcomes(delivery_ids, as_of, success_event: str | None = None) -> dict[str, dict]:
    """Return ``{delivery_id: {"success": {...}, "events": {event: {...}}}}``.

    ``success`` is the resolved snapshot for ``success_event`` (the request's
    qualifying outcome). ``events`` holds every funnel/outcome event so the
    agent can follow the funnel from first interaction to outcome.
    """
    grouped: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in _all_reports(delivery_ids):
        grouped[r["delivery_id"]][r["event"]].append(r)

    result = {}
    for did in delivery_ids:
        events = {ev: resolve_snapshot(snaps, as_of) for ev, snaps in grouped.get(did, {}).items()}
        events = {ev: v for ev, v in events.items() if v["status"] != UNAVAILABLE}
        success = None
        if success_event:
            success = events.get(success_event) or resolve_snapshot([], as_of)
            success = {**success, "event": success_event}
        result[did] = {"success": success, "events": events}
    return result
