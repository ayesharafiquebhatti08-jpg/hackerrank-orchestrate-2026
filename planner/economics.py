"""Money math for the planner: efficiency, projections and net value.

Beginner note -- how each objective ranks options:
    cost_per_outcome        lower spend per qualifying outcome is better
    max_confirmed_outcomes  more qualifying outcomes per dollar is better
    net_value               more net contribution per dollar is better, and an
                            option must return more than it costs (net > 0)

All rankings use *rates* (per dollar), not totals, because a scope that
happened to get more historical spend would otherwise look better simply
for being bigger.
"""

from __future__ import annotations

import math


def unit_margin(value_usd: float | None, incentive_usd: float, before_incentive: bool = True) -> float | None:
    """Contribution kept per outcome after the per-outcome incentive."""
    if value_usd is None:
        return None
    return value_usd - (incentive_usd if before_incentive else 0.0)


def outcomes_per_dollar(outcomes, spend) -> float | None:
    if outcomes is None or not spend:
        return None
    return outcomes / spend


def efficiency(objective: str, outcomes, spend, margin=None) -> float | None:
    """A single 'higher is better' score used to rank candidates.

    cost_per_outcome and max_confirmed_outcomes both reduce to outcomes per
    dollar (1 / CPO). net_value uses net contribution per dollar of spend.
    """
    opd = outcomes_per_dollar(outcomes, spend)
    if opd is None:
        return None
    if objective in ("cost_per_outcome", "max_confirmed_outcomes"):
        return opd if outcomes > 0 else None
    if objective == "net_value":
        if margin is None:
            return None
        return (outcomes * margin - spend) / spend
    raise ValueError(f"unknown objective {objective!r}")


def project_outcomes(budget_usd: float, hist_outcomes, hist_spend, rounding: str = "none") -> float | None:
    """Expected outcomes from new spend at the historical rate.

    "For each block, divide its quoted budget by the historical spend on that ad
    and multiply by the qualifying outcomes" -- with optional rounding down to
    whole outcomes. The result is a forecast (status ``projected``).
    """
    if hist_outcomes is None or not hist_spend:
        return None
    raw = budget_usd * hist_outcomes / hist_spend
    if rounding == "floor":
        return math.floor(raw + 1e-9)
    return round(raw, 2)


def projected_net(projected, margin, cost_usd, fixed_fees=0.0) -> float | None:
    if projected is None or margin is None:
        return None
    return round(projected * margin - cost_usd - fixed_fees, 2)


def floor_cents(x: float) -> float:
    """Round money *down* to whole cents so we never exceed a cap by rounding."""
    return math.floor(x * 100 + 1e-6) / 100
