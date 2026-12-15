"""Affordability and timing of a *proposed* A/B test.

Kept separate from the rollout on purpose (official output contract):
``unallocated_budget_usd`` comes from rollout allocations only. The test is
judged against the money left *after* the rollout:

    estimated_cost_usd     = total quote, or media per arm x arms + one-time fees
    available_for_test_usd = budget - rollout allocations
    fits_budget            = estimated cost <= available
    fits_deadline          = result date <= result deadline (only if a deadline is given)

Timing ("the start date is day zero"):
    delivery_days = ceil(sample needed per arm / people assigned per arm per day)
    result_date   = start + delivery_days + review_days
"""

from __future__ import annotations

import math

from tools.status import add_days

from .interpretation import TestOption


def assess_test(option: TestOption, budget: float, rollout_total: float) -> dict:
    available = round(budget - rollout_total, 2)
    if option.total_cost_usd is not None:
        cost = option.total_cost_usd + (option.setup_fee_usd or 0)
    elif option.media_per_arm_usd is not None:
        cost = option.media_per_arm_usd * option.arms + (option.setup_fee_usd or 0)
    else:
        cost = None
    out = {
        "option": option.name,
        "estimated_cost_usd": _clean(cost),
        "available_for_test_usd": _clean(available),
        "fits_budget": None if cost is None else cost <= available + 1e-9,
        "affordable_media_per_arm_usd": _clean(max(0.0, (available - (option.setup_fee_usd or 0)) / option.arms)),
        "shortfall_usd": None if cost is None else _clean(max(0.0, cost - available)),
        "source": option.source.origin if option.source else None,
    }
    if option.sample_per_arm and option.available_per_arm is not None:
        out["sample_feasible"] = option.available_per_arm >= option.sample_per_arm
    if option.start_date and option.sample_per_arm and option.assign_per_arm_per_day:
        delivery_days = math.ceil(option.sample_per_arm / option.assign_per_arm_per_day)
        result = add_days(option.start_date, delivery_days + (option.review_days or 0))
        out.update({"start_date": option.start_date, "delivery_days": delivery_days,
                    "review_days": option.review_days, "result_date": result.isoformat()})
        if option.result_deadline:
            out["result_deadline"] = option.result_deadline
            out["fits_deadline"] = result.isoformat() <= option.result_deadline
    elif option.result_deadline:
        out["result_deadline"] = option.result_deadline
        out["fits_deadline"] = None  # deadline given but timing inputs missing -> unknown, not a pass
    return out


def _clean(x):
    if x is None:
        return None
    x = round(x, 2)
    return int(x) if float(x).is_integer() else x
