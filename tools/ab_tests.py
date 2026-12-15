"""Completed A/B comparisons and the deliveries assigned to each arm.

A comparison is usable only if its ``reported_on`` date is on or before
``as_of``. An arm can contain several deliveries; we report each delivery
and a pooled total. Whether pooling is valid depends on how subjects were
assigned, so the arm's ``assignment_method`` text is returned for the agent
(or a human) to judge -- code does not silently decide that.

Beginner note on "isolation": a comparison only proves that a specific
element (e.g. the opening line) caused a difference if everything else was
held fixed. ``changed_element`` and ``held_fixed`` are returned verbatim.
"""

from __future__ import annotations

from collections import defaultdict

from .db import placeholders, query
from .delivery import get_deliveries_by_id
from .outcomes import get_outcomes
from .secondary import get_secondary, meets_limit, rate_pct
from .status import UNAVAILABLE, visible, weakest


def find_comparison_ids(delivery_ids, as_of) -> list[str]:
    ids = list(delivery_ids)
    rows = query(
        "ab_tests",
        f"SELECT DISTINCT comparison_id, reported_on FROM ab_tests WHERE delivery_id IN ({placeholders(ids)})",
        ids,
    )
    return sorted({r["comparison_id"] for r in rows if visible(r["reported_on"], as_of)})


def _pooled(arm_deliveries, outcomes, secondary, sec_operator, sec_limit):
    spend = sum(d["spend_usd"] for d in arm_deliveries)
    succ = [outcomes[d["delivery_id"]]["success"] for d in arm_deliveries]
    sec = [secondary[d["delivery_id"]] for d in arm_deliveries] if secondary else []
    out_status = weakest(s["status"] for s in succ)
    n_out = sum(s["count"] for s in succ) if all(s["count"] is not None for s in succ) else None
    sec_status = weakest(s["status"] for s in sec) if sec else UNAVAILABLE
    num = sum(s["numerator"] for s in sec) if sec and all(s["numerator"] is not None for s in sec) else None
    den = sum(s["denominator"] for s in sec) if sec and all(s["denominator"] is not None for s in sec) else None
    sec_value = rate_pct(num, den)
    return {
        "spend_usd": round(spend, 2),
        "impressions": sum(d["impressions"] for d in arm_deliveries),
        "clicks": sum(d["clicks"] for d in arm_deliveries),
        "qualifying_outcomes": n_out,
        "outcome_status": out_status,
        "cost_per_outcome_usd": round(spend / n_out, 2) if n_out else None,
        "secondary_numerator": num,
        "secondary_denominator": den,
        "secondary_value_pct": sec_value,
        "secondary_status": sec_status,
        "meets_limit": meets_limit(sec_value, sec_operator, sec_limit) if sec_status not in ("pending", UNAVAILABLE) else None,
    }


def get_comparison(comparison_id: str, as_of, success_event: str, secondary_metric: str | None,
                   sec_operator: str | None = None, sec_limit: float | None = None) -> dict | None:
    """Return one comparison with per-arm, per-delivery and pooled results."""
    rows = query("ab_tests", "SELECT * FROM ab_tests WHERE comparison_id = ? ORDER BY arm_id, delivery_id", (comparison_id,))
    rows = [r for r in rows if visible(r["reported_on"], as_of)]
    if not rows:
        return None
    deliveries = get_deliveries_by_id(r["delivery_id"] for r in rows)
    dlist = [deliveries[r["delivery_id"]] for r in rows]
    outcomes = get_outcomes([d["delivery_id"] for d in dlist], as_of, success_event)
    secondary = get_secondary(dlist, as_of, secondary_metric) if secondary_metric else {}

    arms = defaultdict(list)
    for r in rows:
        arms[r["arm_id"]].append(r)
    arm_out = []
    for arm_id, arm_rows in arms.items():
        arm_deliveries = [deliveries[r["delivery_id"]] for r in arm_rows]
        arm_out.append({
            "arm_id": arm_id,
            "delivery_ids": [r["delivery_id"] for r in arm_rows],
            "ad_ids": sorted({d["ad_id"] for d in arm_deliveries}),
            "scope_ids": sorted({d["scope_id"] for d in arm_deliveries}),
            "changed_element": arm_rows[0]["changed_element"],
            "assignment_method": [r["assignment_method"] for r in arm_rows],
            "per_delivery": [{
                "delivery_id": d["delivery_id"],
                "spend_usd": d["spend_usd"],
                "outcome": outcomes[d["delivery_id"]]["success"],
                "secondary": secondary.get(d["delivery_id"]),
            } for d in arm_deliveries],
            "pooled": _pooled(arm_deliveries, outcomes, secondary, sec_operator, sec_limit),
        })
    return {
        "comparison_id": comparison_id,
        "source_id": comparison_id,
        "reported_on": rows[0]["reported_on"],
        "held_fixed": rows[0]["held_fixed"],
        "arms": arm_out,
    }


def get_case_comparisons(case_delivery_ids, as_of, success_event, secondary_metric,
                         sec_operator=None, sec_limit=None) -> list[dict]:
    """All comparisons touching the case's deliveries that were reported by ``as_of``."""
    out = []
    for cid in find_comparison_ids(case_delivery_ids, as_of):
        comp = get_comparison(cid, as_of, success_event, secondary_metric, sec_operator, sec_limit)
        if comp:
            out.append(comp)
    return out
