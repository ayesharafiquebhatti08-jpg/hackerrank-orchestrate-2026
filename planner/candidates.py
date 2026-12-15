"""Turn evidence + interpretation into fundable candidates, with reasons.

A *candidate* is one (ad, scope) pair the client could fund. Every candidate
goes through the same gates in a fixed order, and the first failure is
recorded as its ``status`` with a plain-language reason. Nothing is dropped
silently, so the trace can explain every option that was not funded.

Gate order (first failure wins):
  1. scope_ineligible        scope not approved for this request
  2. scope_closed            scope cap is $0
  3. ad_limit_zero           an ad-specific limit in effect is $0
  4. excluded                interpretation excluded the ad (e.g. wrong creative)
  5. primary_pending / primary_unavailable   outcome result not settled or missing
  6. below_min_outcomes      fewer confirmed outcomes than the request requires
  7. secondary_pending / secondary_unavailable / secondary_partial_window
                             the limit metric is not established -> NOT a pass
  8. secondary_fails         settled value breaks the client's limit
  9. creative_not_cleared    a mandatory clearance condition was checked and is NOT met
 10. creative_unverified     a mandatory clearance condition has not been verified
                             (no model, model said "unknown", or call failed) -> NOT a pass
 11. value_unavailable       net_value request with no usable value per outcome
 12. not_economic            net value would be <= 0
 13. fundable
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tools.status import CONFIRMED, PENDING, UNAVAILABLE

from .economics import efficiency, project_outcomes, projected_net, unit_margin
from .interpretation import RequestInterpretation


@dataclass
class Candidate:
    ad_id: str
    scope_id: str
    spend_usd: float
    outcomes: int | None
    primary: dict
    secondary: dict
    metric_record: dict
    scope_cap_usd: float | None
    ad_limit_usd: float | None = None
    ad_limit_id: str | None = None
    capacity_units: int | None = None
    capacity_usd: float | None = None
    unit_value_usd: float | None = None
    unit_value_source: str | None = None
    margin_usd: float | None = None
    score: float | None = None            # higher = better (see economics.efficiency)
    status: str = "fundable"
    reason: str = ""
    block_price_usd: float | None = None
    projected_outcomes: float | None = None
    projected_net_usd: float | None = None
    creative_conditions: list[str] = field(default_factory=list)       # applicable conditions NOT yet satisfied
    creative_checks: list[dict] = field(default_factory=list)          # every applicable condition + verdict

    @property
    def key(self):
        return (self.ad_id, self.scope_id)

    def summary(self) -> dict:
        return {
            "ad_id": self.ad_id, "scope_id": self.scope_id, "status": self.status, "reason": self.reason,
            "spend_usd": self.spend_usd, "outcomes": self.outcomes,
            "primary": {k: self.primary.get(k) for k in ("name", "value", "status")},
            "secondary": {k: self.secondary.get(k) for k in ("value", "status", "meets_limit")},
            "score": None if self.score is None else round(self.score, 6),
            "scope_cap_usd": self.scope_cap_usd, "ad_limit_usd": self.ad_limit_usd, "ad_limit_id": self.ad_limit_id,
            "capacity_usd": self.capacity_usd, "unit_value_usd": self.unit_value_usd, "margin_usd": self.margin_usd,
            "block_price_usd": self.block_price_usd, "projected_outcomes": self.projected_outcomes,
            "projected_net_usd": self.projected_net_usd, "creative_conditions": self.creative_conditions,
            "creative_checks": self.creative_checks,
        }


def _unit_value(interp: RequestInterpretation, ad_id: str, scope_id: str):
    """Most specific value wins: ad+scope, then ad, then the request default."""
    for uv in interp.unit_values:
        if uv.ad_id == ad_id and uv.scope_id == scope_id:
            return uv.value_usd, uv.before_incentive, uv.source.origin if uv.source else "interpretation"
    for uv in interp.unit_values:
        if uv.ad_id == ad_id and uv.scope_id is None:
            return uv.value_usd, uv.before_incentive, uv.source.origin if uv.source else "interpretation"
    if interp.default_unit_value_usd is not None:
        return interp.default_unit_value_usd, True, "request_csv:outcome_value_usd"
    return None, True, None


def build_candidates(evidence: dict, interp: RequestInterpretation) -> list[Candidate]:
    req = evidence["request"]
    objective = req["objective"]
    scopes = {s["scope_id"]: s for s in evidence["scopes"]}
    limits = {(l["scope_id"], l["ad_id"]): l for sr in evidence["spend_room"] for l in sr["ad_limits"]}
    blocks = {(b.ad_id, b.scope_id): b for b in interp.blocks}
    conditions = interp.creative_conditions

    out = []
    for m in evidence["metrics"]:
        ad, sid = m["ad_variant_id"], m["scope"]["scope_id"]
        scope = scopes.get(sid)
        if scope is None:
            continue
        lim = limits.get((sid, ad))
        c = Candidate(
            ad_id=ad, scope_id=sid, spend_usd=m["spend_usd"], outcomes=m["qualifying_outcomes"],
            primary=m["primary"], secondary=m["secondary"], metric_record=m, scope_cap_usd=scope["max_spend_usd"],
            ad_limit_usd=lim["max_spend_usd"] if lim and lim["current"] else None,
            ad_limit_id=lim["current"]["limit_id"] if lim and lim["current"] else None,
            capacity_units=lim["remaining_capacity"] if lim and lim["current"] else None,
        )
        # Unit capacity (orders/stock) -> dollars at the historical cost per outcome.
        if c.capacity_units is not None and c.outcomes:
            c.capacity_usd = round(c.capacity_units * c.spend_usd / c.outcomes, 2)
        applicable = [cc for cc in conditions if (cc.scope_id in (None, sid)) and (cc.ad_id in (None, ad))]
        c.creative_conditions = [cc.text for cc in applicable if cc.satisfied is not True]
        c.creative_checks = [{"text": cc.text, "satisfied": cc.satisfied, "evidence": cc.evidence,
                              "reference": cc.reference, "verified_by": cc.verified_by,
                              "source": cc.source.origin if cc.source else None} for cc in applicable]

        value, before_inc, vsrc = _unit_value(interp, ad, sid)
        c.unit_value_usd, c.unit_value_source = value, vsrc
        c.margin_usd = unit_margin(value, interp.incentive_per_outcome_usd, before_inc)
        c.score = efficiency(objective, c.outcomes, c.spend_usd, c.margin_usd)

        # Block price for this candidate, if the booking is indivisible.
        blk = blocks.get((ad, sid)) or blocks.get((ad, None)) or blocks.get((None, sid))
        if blk:
            c.block_price_usd = blk.price_usd
        elif interp.booking_mode == "single_block" and interp.block_price_usd is not None:
            c.block_price_usd = interp.block_price_usd
        if c.block_price_usd is not None:
            c.projected_outcomes = project_outcomes(c.block_price_usd, c.outcomes, c.spend_usd, interp.projection_rounding)
            c.projected_net_usd = projected_net(c.projected_outcomes, c.margin_usd, c.block_price_usd, interp.rollout_fixed_fees_usd)

        _gate(c, scope, interp, objective)
        out.append(c)
    return out


def _gate(c: Candidate, scope: dict, interp: RequestInterpretation, objective: str) -> None:
    def fail(status, reason):
        c.status, c.reason = status, reason

    sec = c.secondary
    if not scope["eligible"]:
        return fail("scope_ineligible", "scope is not approved for this request (history only)")
    if scope["max_spend_usd"] == 0:
        return fail("scope_closed", "scope cap is $0")
    if c.ad_limit_usd == 0:
        return fail("ad_limit_zero", f"ad-specific limit {c.ad_limit_id} is $0")
    if c.ad_id in interp.excluded_ads:
        return fail("excluded", interp.excluded_ads[c.ad_id])
    if c.primary["status"] == PENDING:
        return fail("primary_pending", "qualifying outcomes not settled at cutoff")
    if c.outcomes is None or c.primary["status"] == UNAVAILABLE and objective != "net_value":
        return fail("primary_unavailable", "no usable qualifying-outcome result at cutoff (missing or zero outcomes)")
    if c.primary["status"] not in (CONFIRMED, UNAVAILABLE):
        return fail("primary_" + c.primary["status"], f"primary result is {c.primary['status']}")
    if c.outcomes == 0:
        return fail("primary_unavailable", "zero confirmed qualifying outcomes")
    if interp.min_confirmed_outcomes is not None and c.outcomes < interp.min_confirmed_outcomes:
        return fail("below_min_outcomes", f"{c.outcomes} confirmed outcomes < required {interp.min_confirmed_outcomes}")
    if sec["status"] != CONFIRMED:
        return fail("secondary_" + sec["status"], f"secondary limit not established at cutoff ({sec['status']})")
    if sec["meets_limit"] is not True:
        return fail("secondary_fails", f"{sec['name']} {sec['value']}% breaks {sec['operator']} {sec['limit']}%")
    failed = [ck for ck in c.creative_checks if ck["satisfied"] is False]
    if failed:
        return fail("creative_not_cleared", f"clearance not met: {failed[0]['text']}")
    unverified = [ck for ck in c.creative_checks if ck["satisfied"] is None]
    if unverified:
        return fail("creative_unverified", f"clearance not verified: {unverified[0]['text']}")
    if objective == "net_value":
        if c.margin_usd is None:
            return fail("value_unavailable", "no value per qualifying outcome available for this ad")
        if c.block_price_usd is not None:
            if c.projected_net_usd is None or (interp.require_positive_net and c.projected_net_usd <= 0):
                return fail("not_economic", f"projected net ${c.projected_net_usd} is not positive")
        elif c.score is None or c.score <= 0:
            return fail("not_economic", "observed net contribution is not positive")
    if c.score is None:
        return fail("primary_unavailable", "efficiency cannot be computed")
    c.status, c.reason = "fundable", "passes all gates"
