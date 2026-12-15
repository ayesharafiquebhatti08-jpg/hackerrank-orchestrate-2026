"""Eligible scopes (markets/placements) and spending limits.

Two kinds of limits can apply to an allocation:

1. Scope cap   -> ``case_scopes.max_spend_usd``: total room in that scope.
2. Ad limit    -> ``ad_limits``: room for one ad inside one scope. Limits are
   published as snapshots. A snapshot can be *reported* before it becomes
   *effective* (e.g. "next release" of stock). At the cutoff we only use
   snapshots that were both reported and effective by ``as_of``; announced
   future limits are returned separately as ``upcoming`` so the agent can
   mention them without spending against them.
"""

from __future__ import annotations

from collections import defaultdict

from .db import placeholders, query
from .status import to_date, visible

SCOPE_DIMENSIONS = ("country", "region", "audience", "platform", "channel", "device", "os", "language", "age_band")


def get_case_scopes(case_id: str) -> list[dict]:
    """All scopes listed for a case, eligible or not, with their caps."""
    rows = query("case_scopes", "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id", (case_id,))
    for r in rows:
        r["eligible"] = bool(r["eligible"])
        r["source_id"] = r["scope_id"]
        # None means the dataset gives no scope-level cap (not "unlimited money":
        # the request budget and any ad limit still apply).
        r["cap_note"] = None if r["max_spend_usd"] is not None else "no scope cap recorded"
    return rows


def get_eligible_scopes(case_id: str) -> list[dict]:
    return [s for s in get_case_scopes(case_id) if s["eligible"]]


def get_scopes_by_id(scope_ids) -> dict[str, dict]:
    scope_ids = list(scope_ids)
    rows = query("case_scopes", f"SELECT * FROM case_scopes WHERE scope_id IN ({placeholders(scope_ids)})", scope_ids)
    return {r["scope_id"]: r for r in rows}


def get_ad_limits(scope_ids, as_of) -> list[dict]:
    """Ad limits for the given scopes, resolved to what applied at ``as_of``.

    Returns one record per (scope_id, ad_id) with:
      current   -> the snapshot in effect at as_of (or None)
      upcoming  -> visible snapshots that only take effect after as_of
      history   -> every visible snapshot, oldest first
    Snapshots reported after as_of are never returned.
    """
    scope_ids = list(scope_ids)
    rows = query(
        "ad_limits",
        f"SELECT * FROM ad_limits WHERE scope_id IN ({placeholders(scope_ids)}) ORDER BY reported_on, limit_id",
        scope_ids,
    )
    grouped: dict[tuple, list] = defaultdict(list)
    for r in rows:
        if visible(r["reported_on"], as_of):
            grouped[(r["scope_id"], r["ad_id"])].append(r)

    cutoff = to_date(as_of)
    result = []
    for (scope_id, ad_id), snaps in sorted(grouped.items()):
        in_effect = [s for s in snaps if to_date(s["effective_on"]) <= cutoff]
        current = max(in_effect, key=lambda s: (s["effective_on"], s["reported_on"]), default=None)
        result.append({
            "scope_id": scope_id,
            "ad_id": ad_id,
            "current": current,
            "max_spend_usd": current["max_spend_usd"] if current else None,
            "remaining_capacity": current["remaining_capacity"] if current else None,
            "upcoming": [s for s in snaps if to_date(s["effective_on"]) > cutoff],
            "history": snaps,
        })
    return result


def spend_room(case_id: str, as_of) -> list[dict]:
    """For every eligible scope: its cap plus the ad-level limits inside it.

    The usable room for an (ad, scope) pair is the smaller of the scope cap
    and the ad's max_spend_usd. ``remaining_capacity`` (units such as orders
    or stock) is reported too because it can also bind.
    """
    scopes = get_eligible_scopes(case_id)
    limits = get_ad_limits([s["scope_id"] for s in scopes], as_of)
    by_scope = defaultdict(list)
    for lim in limits:
        by_scope[lim["scope_id"]].append(lim)
    return [{"scope": s, "ad_limits": by_scope.get(s["scope_id"], [])} for s in scopes]
