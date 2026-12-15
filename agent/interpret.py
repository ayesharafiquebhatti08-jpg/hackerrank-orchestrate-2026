"""Model-checked request interpretation, used only where it can matter.

The rule-based reader runs first on every request. The model is asked as well
only when the request is *complex*: it carries money terms beyond the budget,
dated revisions, blocks, per-ad values, shared caps, test terms or minimum
outcome rules, or the rule reader reported something unresolved. Simple
requests (budget + metric limit already in the CSV columns) cost no model call.

Merging follows ``LLMInterpreter.merge``: the model fills only gaps, and every
disagreement with the rule reading is recorded in ``unresolved`` (rule kept).
Answers are cached per (question, signed records, model, prompt version).
"""

from __future__ import annotations

import re

from planner.interpretation import INTERPRETATION_JSON_SCHEMA, LLMInterpreter, RequestInterpretation
from planner.rule_interpreter import RuleBasedInterpreter

from . import prompts
from .cache import JsonCache, make_key
from .llm import ModelUnavailable, UsageLedger, usage_of

_MONEY = re.compile(r"\$\s?\d")


def is_complex(evidence: dict, interp: RequestInterpretation) -> bool:
    q = evidence["request"]["question"] or ""
    reasons = [l["current"]["reason"] or "" for sr in evidence["spend_room"] for l in sr["ad_limits"] if l["current"]]
    return bool(
        interp.unresolved or interp.blocks or interp.unit_values or interp.shared_caps or interp.test_options
        or interp.min_confirmed_outcomes is not None or interp.booking_mode != "flexible"
        or len(_MONEY.findall(q)) > 1 or re.search(r"effective|revis|per arm|block|contribution|incentive", q, re.I)
        or any(re.search(r"contribution|booking|per arm|quote", r, re.I) for r in reasons)
    )


class ModelCheckedInterpreter:
    def __init__(self, client, cache: JsonCache, ledger: UsageLedger, base=None):
        self.client, self.cache, self.ledger = client, cache, ledger
        self.base = base or RuleBasedInterpreter()
        self.last_info: dict = {}

    def interpret(self, evidence: dict) -> RequestInterpretation:
        interp = self.base.interpret(evidence)
        case_id = evidence["request"]["case_id"]
        if not is_complex(evidence, interp):
            self.last_info = {"model_used": False, "why": "simple request"}
            return interp
        adapter = LLMInterpreter(lambda p: "", self.base)
        prompt = adapter.build_prompt(evidence)
        key = make_key("interpret", prompt, getattr(self.client, "model", ""), prompts.PROMPT_VERSION)
        hit = self.cache.get(key)
        if hit is not None:
            self.ledger.record_cache_hit("interpretation", hit["provider"], hit["model"], case_id, hit["is_mock"],
                                         key, hit.get("usage"))
            raw, meta = hit["raw"], hit
        else:
            try:
                reply = self.client.chat(prompts.INTERPRETATION_SYSTEM, prompt, None, INTERPRETATION_JSON_SCHEMA, 800)
            except ModelUnavailable as e:
                self.last_info = {"model_used": False, "why": f"model call failed: {e}"}
                return interp
            try:
                raw, ok = reply.json(), True
            except ValueError:
                raw, ok = {}, False
            self.ledger.record_reply(reply, "interpretation", case_id, ok, key=key)
            meta = {"provider": reply.provider, "model": reply.model, "is_mock": reply.is_mock, "usage": usage_of(reply)}
            if not ok:
                self.last_info = {"model_used": False, "why": "model reply was not valid JSON"}
                return interp
            self.cache.put(key, meta | {"raw": raw})
        before = len(interp.unresolved)
        interp = adapter.merge(interp, raw, evidence)
        self.last_info = {"model_used": True, "provider": meta["provider"], "is_mock": meta["is_mock"],
                          "new_notes": interp.unresolved[before:]}
        return interp
