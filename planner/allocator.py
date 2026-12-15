"""Decide how much money each fundable candidate gets.

Two modes, chosen by the interpretation:

flexible (default)
    "Greedy fill": sort fundable candidates best-first and give each one as
    much as it can take, i.e. the smallest of
        budget left, scope room left, ad limit left, unit-capacity dollars,
        and the room left in any shared cap covering the ad.
    Several ads may share one scope; they draw down the same scope cap.
    Beginner note: greedy is optimal here because every candidate's value is
    a constant rate per dollar, so the best-rate dollar should always be
    spent first.

single_block
    Signed indivisible bookings: pick at most ONE block and fund its full
    price, or fund nothing. A block that does not fit the budget or a cap is
    rejected whole -- it is never partially funded.

Every step is written to the trace, including which limit stopped each
candidate ("binding constraint").
"""

from __future__ import annotations

import math

from .candidates import Candidate
from .economics import floor_cents
from .interpretation import RequestInterpretation

INF = math.inf


class Room:
    """Tracks remaining room in every kind of cap as money is assigned."""

    def __init__(self, budget: float, candidates: list[Candidate], interp: RequestInterpretation):
        self.budget = budget
        self.scope = {}
        self.ad = {}
        for c in candidates:
            self.scope.setdefault(c.scope_id, INF if c.scope_cap_usd is None else c.scope_cap_usd)
            caps = [x for x in (c.ad_limit_usd, c.capacity_usd) if x is not None]
            self.ad.setdefault(c.key, min(caps) if caps else INF)
        self.shared = [{"ad_ids": set(s.ad_ids), "scope_id": s.scope_id, "left": s.amount_usd, "cap": s} for s in interp.shared_caps]

    def _shared_for(self, c: Candidate):
        return [s for s in self.shared if c.ad_id in s["ad_ids"] and s["scope_id"] in (None, c.scope_id)]

    def available(self, c: Candidate) -> tuple[float, str]:
        options = [(self.budget, "budget"), (self.scope[c.scope_id], f"scope cap {c.scope_id}"),
                   (self.ad[c.key], f"ad limit {c.ad_limit_id or 'capacity'}")]
        for s in self._shared_for(c):
            options.append((s["left"], f"shared cap {sorted(s['ad_ids'])}"))
        amount, binding = min(options, key=lambda x: x[0])
        return (0.0 if amount == INF else max(0.0, amount)), binding

    def take(self, c: Candidate, amount: float) -> None:
        self.budget -= amount
        self.scope[c.scope_id] -= amount
        self.ad[c.key] -= amount
        for s in self._shared_for(c):
            s["left"] -= amount


def rank(candidates: list[Candidate]) -> list[Candidate]:
    """Best first; ties broken by more confirmed outcomes, then IDs (deterministic)."""
    return sorted(candidates, key=lambda c: (-c.score, -(c.outcomes or 0), c.ad_id, c.scope_id))


def allocate_flexible(candidates, budget, interp, trace) -> list[dict]:
    fundable = rank([c for c in candidates if c.status == "fundable"])
    room = Room(budget, candidates, interp)
    allocations = []
    for c in fundable:
        avail, binding = room.available(c)
        if avail == INF:  # no cap of any kind except an infinite budget -> impossible, guard anyway
            avail = room.budget
        amount = floor_cents(avail)
        if amount <= 0:
            trace.step("skip", f"{c.ad_id}@{c.scope_id}: no room left ({binding})", ad=c.ad_id, scope=c.scope_id)
            continue
        room.take(c, amount)
        allocations.append({"ad_variant_id": c.ad_id, "scope": {"scope_id": c.scope_id}, "allocation_usd": _clean(amount)})
        trace.step("fund", f"{c.ad_id}@{c.scope_id}: ${_clean(amount)} (stopped by {binding})",
                   ad=c.ad_id, scope=c.scope_id, amount=_clean(amount), binding=binding, score=c.score)
    return allocations


def block_key(objective: str, c: Candidate):
    """Sort key for blocks, best first."""
    if objective == "net_value":
        primary = c.projected_net_usd
    elif objective == "max_confirmed_outcomes":
        primary = c.projected_outcomes
    else:  # cost_per_outcome: lowest price per projected outcome
        primary = (c.projected_outcomes / c.block_price_usd) if c.projected_outcomes else None
    return (-(primary if primary is not None else -INF), -(c.score or 0), c.block_price_usd, c.ad_id, c.scope_id)


def allocate_single_block(candidates, budget, interp, objective, trace) -> list[dict]:
    room = Room(budget, candidates, interp)
    priced = [c for c in candidates if c.status == "fundable" and c.block_price_usd is not None]
    for c in sorted(priced, key=lambda c: block_key(objective, c)):
        avail, binding = room.available(c)
        if c.block_price_usd > avail + 1e-9:
            c.status, c.reason = "block_does_not_fit", f"block ${c.block_price_usd} exceeds room ${avail} ({binding})"
            trace.step("reject_block", f"{c.ad_id}@{c.scope_id}: {c.reason}", ad=c.ad_id, scope=c.scope_id)
            continue
        if c.projected_outcomes is not None and c.projected_outcomes <= 0:
            c.status, c.reason = "not_economic", "block projects zero qualifying outcomes"
            trace.step("reject_block", f"{c.ad_id}@{c.scope_id}: {c.reason}", ad=c.ad_id, scope=c.scope_id)
            continue
        trace.step("fund_block", f"{c.ad_id}@{c.scope_id}: full block ${c.block_price_usd} "
                   f"(projected outcomes {c.projected_outcomes}, projected net {c.projected_net_usd})",
                   ad=c.ad_id, scope=c.scope_id, amount=c.block_price_usd)
        return [{"ad_variant_id": c.ad_id, "scope": {"scope_id": c.scope_id}, "allocation_usd": _clean(c.block_price_usd)}]
    trace.step("no_block", "no block passes all gates and fits; budget left unallocated")
    return []


def _clean(x: float):
    """Show whole dollars as ints (55 not 55.0), keep cents otherwise."""
    x = round(x, 2)
    return int(x) if float(x).is_integer() else x
