"""Delivery performance: impressions, clicks, starts and spend per delivery.

How tables connect (verified against the data):
    case_scopes.scope_id  <- delivery_report.scope_id  (a scope belongs to one case)
    ads.ad_id             <- delivery_report.ad_id
    delivery_report.delivery_id -> outcome/secondary/video/ab_test reports

Client deliveries sit in scopes with a case_id. Peer (competitor)
deliveries sit in scopes whose case_id is NULL; ``ads.campaign_id`` on the
peer ad names the client campaign it is relevant to.
"""

from __future__ import annotations

from .db import placeholders, query
from .scopes import get_case_scopes, get_scopes_by_id
from .status import visible


def _ratio(num, den, scale=100.0):
    return round(num / den * scale, 2) if num is not None and den else None


def _enrich(rows: list[dict]) -> list[dict]:
    for r in rows:
        r["source_id"] = r["delivery_id"]
        r["ctr_pct"] = _ratio(r["clicks"], r["impressions"])
        r["cpc_usd"] = _ratio(r["spend_usd"], r["clicks"], 1.0)
        r["cpm_usd"] = _ratio(r["spend_usd"], r["impressions"], 1000.0)
    return rows


def get_deliveries_for_scopes(scope_ids, as_of) -> list[dict]:
    """Deliveries in these scopes that ran on or before ``as_of``."""
    scope_ids = list(scope_ids)
    rows = query(
        "delivery_report",
        f"SELECT * FROM delivery_report WHERE scope_id IN ({placeholders(scope_ids)}) ORDER BY delivery_date, delivery_id",
        scope_ids,
    )
    return _enrich([r for r in rows if visible(r["delivery_date"], as_of)])


def get_case_deliveries(case_id: str, as_of) -> list[dict]:
    """All client deliveries for a case (eligible and ineligible scopes) by ``as_of``.

    Ineligible-scope history is kept on purpose: it can explain *why* an ad
    looks good, even though no new money may go there.
    """
    scopes = {s["scope_id"]: s for s in get_case_scopes(case_id)}
    rows = get_deliveries_for_scopes(scopes, as_of)
    for r in rows:
        r["scope_eligible"] = scopes[r["scope_id"]]["eligible"]
    return rows


def get_peer_deliveries(campaign_id: str, as_of) -> list[dict]:
    """Competitor deliveries tied to a client campaign, with their scope details."""
    peer_ads = query("ads", "SELECT ad_id FROM ads WHERE campaign_id = ? AND ad_source = 'peer'", (campaign_id,))
    ad_ids = [a["ad_id"] for a in peer_ads]
    if not ad_ids:
        return []
    rows = query(
        "delivery_report",
        f"SELECT * FROM delivery_report WHERE ad_id IN ({placeholders(ad_ids)}) ORDER BY delivery_date",
        ad_ids,
    )
    rows = _enrich([r for r in rows if visible(r["delivery_date"], as_of)])
    scopes = get_scopes_by_id({r["scope_id"] for r in rows})
    for r in rows:
        r["scope"] = scopes.get(r["scope_id"])
    return rows


def get_deliveries_by_id(delivery_ids) -> dict[str, dict]:
    """Look up deliveries by ID with no date filter (callers apply the cutoff)."""
    ids = list(delivery_ids)
    rows = query("delivery_report", f"SELECT * FROM delivery_report WHERE delivery_id IN ({placeholders(ids)})", ids)
    return {r["delivery_id"]: r for r in _enrich(rows)}
