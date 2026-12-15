"""Turn raw reports into per (ad, scope) decision metrics with statuses.

This is plain arithmetic, done in code rather than by an AI model, so the
numbers are exact and repeatable:

    cost_per_outcome        = spend / qualifying outcomes           (USD)
    max_confirmed_outcomes  = qualifying outcomes                   (count)
    net_value               = outcomes * (value - incentive) - spend (USD)

If an ad ran more than once in a scope, spend and counts are summed. The
combined status is the weakest of its parts (see status.weakest).
"""

from __future__ import annotations

from collections import defaultdict

from .secondary import meets_limit, rate_pct
from .status import CONFIRMED, PENDING, UNAVAILABLE, weakest


def primary_value(objective: str, spend: float, outcomes, value_per_outcome=None, incentive_cost=None):
    """Compute the primary metric. Returns (name, value, unit) with value None if undefined."""
    if objective == "cost_per_outcome":
        return "cost_per_outcome", (round(spend / outcomes, 2) if outcomes else None), "USD"
    if objective == "max_confirmed_outcomes":
        return "max_confirmed_outcomes", outcomes, "count"
    if objective == "net_value":
        if outcomes is None or value_per_outcome is None:
            return "net_value", None, "USD"
        unit_margin = value_per_outcome - (incentive_cost or 0)
        return "net_value", round(outcomes * unit_margin - spend, 2), "USD"
    raise ValueError(f"Unknown objective {objective!r}")


def ad_scope_metrics(request: dict, deliveries: list[dict], outcomes: dict, secondary: dict,
                     value_per_outcome: dict | None = None) -> list[dict]:
    """One metric record per (ad, scope) that has deliveries by the cutoff.

    ``value_per_outcome`` optionally maps ad_id -> USD value per outcome, for
    net_value requests whose per-ad values come from the question text. When
    absent, the request's ``outcome_value_usd`` is used.
    """
    groups = defaultdict(list)
    for d in deliveries:
        groups[(d["ad_id"], d["scope_id"])].append(d)

    records = []
    for (ad_id, scope_id), ds in sorted(groups.items()):
        spend = round(sum(d["spend_usd"] for d in ds), 2)
        succ = [outcomes[d["delivery_id"]]["success"] for d in ds]
        sec = [secondary[d["delivery_id"]] for d in ds]

        out_status = weakest(s["status"] for s in succ)
        n_out = sum(s["count"] for s in succ) if all(s["count"] is not None for s in succ) else None

        value = (value_per_outcome or {}).get(ad_id, request.get("outcome_value_usd"))
        name, pvalue, unit = primary_value(request["objective"], spend, n_out, value, request.get("incentive_cost_usd"))
        p_status = out_status
        if pvalue is None and p_status == CONFIRMED:
            p_status = UNAVAILABLE  # e.g. cost per outcome with zero outcomes

        s_status = weakest(s["status"] for s in sec)
        num = sum(s["numerator"] for s in sec) if all(s["numerator"] is not None for s in sec) else None
        den = sum(s["denominator"] for s in sec) if all(s["denominator"] is not None for s in sec) else None
        s_value = rate_pct(num, den) if s_status not in (PENDING, UNAVAILABLE) else None
        limit = request.get("secondary_limit_pct")
        op = request.get("secondary_operator")

        records.append({
            "ad_variant_id": ad_id,
            "scope": {"scope_id": scope_id},
            "scope_eligible": ds[0].get("scope_eligible"),
            "delivery_ids": [d["delivery_id"] for d in ds],
            "spend_usd": spend,
            "impressions": sum(d["impressions"] for d in ds),
            "clicks": sum(d["clicks"] for d in ds),
            "qualifying_outcomes": n_out,
            "primary": {"name": name, "value": pvalue, "unit": unit, "status": p_status},
            "secondary": {
                "name": request.get("secondary_metric"),
                "value": s_value,
                "unit": "percent",
                "status": s_status,
                "operator": op,
                "limit": limit,
                "meets_limit": meets_limit(s_value, op, limit) if s_value is not None else None,
                "numerator": num,
                "denominator": den,
            },
            "source_ids": {
                "outcome_reports": [s["source_id"] for s in succ if s["source_id"]],
                "secondary_reports": [s["source_id"] for s in sec if s["source_id"]],
            },
            "settles_on": sorted({x["settles_on"] for x in succ + sec if x.get("settles_on")}),
        })
    return records
