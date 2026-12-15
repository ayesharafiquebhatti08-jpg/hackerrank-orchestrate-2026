"""Structured interpretation of a request: the constraints written in words.

Beginner note -- why this layer exists:
    Some rules live in CSV columns (budget, objective, limit). Others are only
    written in sentences, either in the question ("No partial blocks", "the
    shared cap covers ad_135 and ad_136") or in signed records ("Contribution
    is $28.00 per qualifying order"). The planner must never read raw text.
    It reads a ``RequestInterpretation`` object instead.

    Anything can fill that object: today a rule-based reader
    (``rule_interpreter.py``), later an LLM (``LLMInterpreter`` below). Both
    produce the same shape, and ``validate_interpretation`` checks the result
    against the evidence (do the ad IDs exist? are amounts sane?) before the
    planner trusts it.

Every extracted value carries a ``Source`` saying where it came from, so
the decision trace can show *why* the planner believed a constraint.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Callable, Protocol


@dataclass
class Source:
    origin: str            # "request_csv" | "question_text" | "ad_limit:<limit_id>" | "llm"
    method: str            # "structured" | "pattern" | "llm" | "default"
    text: str | None = None  # the exact snippet relied on, when there is one


@dataclass
class UnitValue:
    ad_id: str
    value_usd: float
    before_incentive: bool = True     # subtract the request's incentive?
    effective_on: str | None = None
    scope_id: str | None = None        # None = applies to the ad in every scope
    source: Source | None = None


@dataclass
class Block:
    """A signed, indivisible booking: all of ``price_usd`` or nothing."""
    ad_id: str | None                  # None = any ad may fill it
    scope_id: str | None               # None = any eligible scope
    price_usd: float
    source: Source | None = None


@dataclass
class SharedCap:
    ad_ids: list[str]
    amount_usd: float
    effective_on: str | None = None
    scope_id: str | None = None
    source: Source | None = None


@dataclass
class TestOption:
    """Pricing and timing for a proposed A/B test (never part of rollout)."""
    name: str = "test"
    arms: int = 2
    media_per_arm_usd: float | None = None
    total_cost_usd: float | None = None     # when a quote gives one all-in price
    setup_fee_usd: float = 0.0
    sample_per_arm: int | None = None
    available_per_arm: int | None = None
    assign_per_arm_per_day: int | None = None
    review_days: int | None = None
    start_date: str | None = None
    result_deadline: str | None = None
    source: Source | None = None


@dataclass
class CreativeCondition:
    """A clearance rule about what the creative must show (needs media review)."""
    text: str
    scope_id: str | None = None
    ad_id: str | None = None
    satisfied: bool | None = None     # None = not yet checked (rule reader can't see media)
    source: Source | None = None
    # Filled by a clearance verifier (agent/clearance.py); None until verified.
    evidence: str | None = None       # what the verifier saw
    reference: str | None = None      # frame time, image label or copy line it relied on
    verified_by: str | None = None    # "provider:model" of the verifier, e.g. "ollama:qwen3-vl:4b-instruct"


@dataclass
class RequestInterpretation:
    case_id: str
    booking_mode: str = "flexible"                  # "flexible" | "single_block"
    blocks: list[Block] = field(default_factory=list)
    block_price_usd: float | None = None            # one price for "a $X block" of any ad
    require_positive_net: bool = False
    projection_rounding: str = "none"               # "floor" | "none"
    default_unit_value_usd: float | None = None
    incentive_per_outcome_usd: float = 0.0
    unit_values: list[UnitValue] = field(default_factory=list)
    rollout_fixed_fees_usd: float = 0.0
    min_confirmed_outcomes: int | None = None
    shared_caps: list[SharedCap] = field(default_factory=list)
    excluded_ads: dict[str, str] = field(default_factory=dict)   # ad_id -> reason
    creative_conditions: list[CreativeCondition] = field(default_factory=list)
    test_options: list[TestOption] = field(default_factory=list)
    reference_delivery_ids: list[str] = field(default_factory=list)
    provenance: dict[str, list[Source]] = field(default_factory=dict)
    unresolved: list[str] = field(default_factory=list)
    interpreter: str = "unknown"

    def note(self, field_name: str, source: Source) -> None:
        self.provenance.setdefault(field_name, []).append(source)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- validation

def validate_interpretation(interp: RequestInterpretation, evidence: dict) -> list[str]:
    """Check an interpretation against the evidence. Returns problems found.

    Problems are also appended to ``interp.unresolved`` and invalid items are
    dropped, so a bad extraction (human, regex or LLM) cannot silently steer
    the plan.
    """
    problems: list[str] = []
    known_ads = {a["ad_id"] for a in evidence["campaign_ads"]}
    known_scopes = {s["scope_id"] for s in evidence["scopes"]}
    budget = evidence["request"]["budget_usd"] or 0

    def bad(msg):
        problems.append(msg)

    keep = []
    for uv in interp.unit_values:
        if uv.ad_id not in known_ads:
            bad(f"unit value for unknown ad {uv.ad_id} dropped")
        elif uv.value_usd < 0:
            bad(f"negative unit value for {uv.ad_id} dropped")
        else:
            keep.append(uv)
    interp.unit_values = keep

    keep = []
    for cap in interp.shared_caps:
        unknown = [a for a in cap.ad_ids if a not in known_ads]
        if unknown or cap.amount_usd < 0 or not cap.ad_ids:
            bad(f"shared cap {cap.ad_ids} ${cap.amount_usd} dropped (unknown ads {unknown})")
        else:
            keep.append(cap)
    interp.shared_caps = keep

    keep = []
    for blk in interp.blocks:
        if (blk.ad_id and blk.ad_id not in known_ads) or (blk.scope_id and blk.scope_id not in known_scopes) or blk.price_usd <= 0:
            bad(f"block {blk.ad_id}@{blk.scope_id} ${blk.price_usd} dropped")
        else:
            keep.append(blk)
    interp.blocks = keep

    if interp.block_price_usd is not None and interp.block_price_usd > budget:
        bad(f"block price ${interp.block_price_usd} exceeds budget ${budget}")
    if interp.min_confirmed_outcomes is not None and interp.min_confirmed_outcomes < 0:
        bad("negative minimum outcomes ignored")
        interp.min_confirmed_outcomes = None
    if interp.booking_mode not in ("flexible", "single_block"):
        bad(f"unknown booking mode {interp.booking_mode!r}; using flexible")
        interp.booking_mode = "flexible"
    for ad in list(interp.excluded_ads):
        if ad not in known_ads:
            bad(f"exclusion for unknown ad {ad} dropped")
            interp.excluded_ads.pop(ad)

    interp.unresolved.extend(problems)
    return problems


# ----------------------------------------------------------- pluggable readers

class Interpreter(Protocol):
    """Anything with ``interpret(evidence) -> RequestInterpretation``."""

    def interpret(self, evidence: dict) -> RequestInterpretation: ...


# JSON shape an LLM must return. Kept small and flat on purpose: fewer
# fields means fewer ways for a model to go wrong.
INTERPRETATION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "booking_mode": {"enum": ["flexible", "single_block"]},
        "block_price_usd": {"type": ["number", "null"]},
        "require_positive_net": {"type": "boolean"},
        "projection_rounding": {"enum": ["floor", "none"]},
        "min_confirmed_outcomes": {"type": ["integer", "null"]},
        "unit_values": {"type": "array", "items": {"type": "object", "required": ["ad_id", "value_usd"],
                        "properties": {"ad_id": {"type": "string"}, "value_usd": {"type": "number"},
                                       "before_incentive": {"type": "boolean"}, "effective_on": {"type": ["string", "null"]},
                                       "quote": {"type": "string"}}}},
        "shared_caps": {"type": "array", "items": {"type": "object", "required": ["ad_ids", "amount_usd"],
                        "properties": {"ad_ids": {"type": "array", "items": {"type": "string"}},
                                       "amount_usd": {"type": "number"}, "effective_on": {"type": ["string", "null"]},
                                       "quote": {"type": "string"}}}},
        "excluded_ads": {"type": "object", "additionalProperties": {"type": "string"}},
        "creative_conditions": {"type": "array", "items": {"type": "object", "required": ["text"],
                                "properties": {"text": {"type": "string"}, "ad_id": {"type": ["string", "null"]},
                                               "scope_id": {"type": ["string", "null"]},
                                               "satisfied": {"type": ["boolean", "null"]}}}},
        "test_options": {"type": "array", "items": {"type": "object"}},
        "notes": {"type": "array", "items": {"type": "string"}},
    },
}


class LLMInterpreter:
    """Adapter for a future model call. No model is chosen or called here.

    ``complete`` is any function ``prompt -> JSON text`` (for example a thin
    wrapper around an API client, added in the next phase). The adapter:
      1. starts from the rule-based reading (``base``), so structured CSV
         fields always win and the model only fills gaps;
      2. asks the model for JSON matching ``INTERPRETATION_JSON_SCHEMA``;
      3. merges the answer and runs ``validate_interpretation``.
    """

    def __init__(self, complete: Callable[[str], str], base: Interpreter):
        self.complete = complete
        self.base = base

    def build_prompt(self, evidence: dict) -> str:
        req = evidence["request"]
        reasons = [
            {"limit_id": l["current"]["limit_id"], "scope_id": l["scope_id"], "ad_id": l["ad_id"], "reason": l["current"]["reason"]}
            for sr in evidence["spend_room"] for l in sr["ad_limits"] if l["current"]
        ]
        return (
            "Extract the booking constraints from this marketing request. Reply with JSON only, "
            f"matching this schema: {json.dumps(INTERPRETATION_JSON_SCHEMA)}\n"
            "Quote the exact words you relied on in each 'quote' field. Use null when unsure.\n"
            f"as_of: {req['as_of']}\nquestion: {req['question']}\n"
            f"signed records: {json.dumps(reasons, ensure_ascii=False)}"
        )

    # Scalar fields and the "nothing read" default of each; the model may only fill a field
    # the rule reader left at its default. A disagreement is recorded, never applied.
    _SCALARS = {"booking_mode": "flexible", "block_price_usd": None, "require_positive_net": False,
                "projection_rounding": "none", "min_confirmed_outcomes": None}

    def interpret(self, evidence: dict) -> RequestInterpretation:
        interp = self.base.interpret(evidence)
        raw = json.loads(self.complete(self.build_prompt(evidence)))
        return self.merge(interp, raw, evidence)

    def merge(self, interp: RequestInterpretation, raw: dict, evidence: dict) -> RequestInterpretation:
        as_of = evidence["request"]["as_of"]
        src = Source("llm", "llm")
        for key, default in self._SCALARS.items():
            if key not in raw:
                continue
            val, current = raw[key], getattr(interp, key)
            if val == current or (val is None and current == default):
                continue
            if current == default and val is not None:
                setattr(interp, key, val)
                interp.note(key, src)
                # Not a conflict, but the model changed a decision input the rules did not see: surface it.
                interp.unresolved.append(f"llm filled {key}={val!r} where the rule reader found nothing")
            else:
                interp.unresolved.append(f"llm disagrees on {key}: rule={current!r}, llm={val!r} (rule kept)")
        have_uv = {(u.ad_id, u.scope_id) for u in interp.unit_values}
        rule_val = {u.ad_id: u.value_usd for u in interp.unit_values}
        for uv in raw.get("unit_values") or []:
            if uv.get("effective_on") and str(uv["effective_on"]) > as_of:
                continue                                   # not in effect at the cutoff
            if uv["ad_id"] in rule_val:                    # rule reading already has a value for this ad
                if abs(float(uv["value_usd"]) - rule_val[uv["ad_id"]]) > 0.005:
                    interp.unresolved.append(f"llm disagrees on unit_value {uv['ad_id']}: rule={rule_val[uv['ad_id']]!r}, "
                                             f"llm={float(uv['value_usd'])!r} (rule kept)")
                continue
            if (uv["ad_id"], None) in have_uv:
                continue
            interp.unresolved.append(f"llm filled unit_value {uv['ad_id']}={float(uv['value_usd'])!r} "
                                     "where the rule reader found nothing")
            interp.unit_values.append(UnitValue(uv["ad_id"], float(uv["value_usd"]), uv.get("before_incentive", True),
                                                uv.get("effective_on"), source=Source("llm", "llm", uv.get("quote"))))
        caps = [c for c in raw.get("shared_caps") or [] if not c.get("effective_on") or str(c["effective_on"]) <= as_of]
        groups = {}
        for c in caps:                                     # latest effective cap per ad group
            k = tuple(sorted(c["ad_ids"]))
            if k not in groups or str(c.get("effective_on") or "") >= str(groups[k].get("effective_on") or ""):
                groups[k] = c
        if interp.shared_caps:
            rule_caps = {tuple(sorted(c.ad_ids)): c.amount_usd for c in interp.shared_caps}
            for k, c in groups.items():
                if k in rule_caps and abs(float(c["amount_usd"]) - rule_caps[k]) > 0.005:
                    interp.unresolved.append(f"llm disagrees on shared_cap {list(k)}: rule={rule_caps[k]!r}, "
                                             f"llm={float(c['amount_usd'])!r} (rule kept)")
                elif k not in rule_caps:
                    interp.unresolved.append(f"llm disagrees on shared_cap: llm found {list(k)} ${c['amount_usd']} "
                                             "that the rule reader did not (rule kept)")
        else:
            for c in groups.values():
                interp.unresolved.append(f"llm filled shared_cap {sorted(c['ad_ids'])} ${c['amount_usd']} "
                                         "where the rule reader found nothing")
                interp.shared_caps.append(SharedCap(c["ad_ids"], float(c["amount_usd"]), c.get("effective_on"),
                                                    source=Source("llm", "llm", c.get("quote"))))
        for ad, why in (raw.get("excluded_ads") or {}).items():
            if ad not in interp.excluded_ads:
                interp.excluded_ads[ad] = f"llm: {why}"
                interp.unresolved.append(f"llm filled excluded_ads {ad} where the rule reader found nothing")
        known_text = {c.text for c in interp.creative_conditions}
        for cc in raw.get("creative_conditions") or []:
            if cc.get("text") and cc["text"] not in known_text:
                # A text-only reader has not seen the media: a condition it finds is always unverified.
                interp.creative_conditions.append(CreativeCondition(cc["text"], cc.get("scope_id"), cc.get("ad_id"),
                                                                    None, Source("llm", "llm", cc["text"])))
                interp.unresolved.append(f"llm filled creative condition the rule reader did not find: {cc['text'][:100]}")
        interp.unresolved.extend(f"llm note: {n}" for n in raw.get("notes") or [])
        interp.interpreter = f"{interp.interpreter}+llm"
        validate_interpretation(interp, evidence)
        return interp
