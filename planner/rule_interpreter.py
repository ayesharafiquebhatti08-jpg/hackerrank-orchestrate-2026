"""Rule-based interpreter: fills a RequestInterpretation without any AI model.

It reads three sources, in order of trust:
  1. Structured CSV columns (objective, outcome value, incentive) -> always used.
  2. Signed records in ``ad_limits`` that are in effect at ``as_of``
     (block prices, contribution terms, test quotes, creative clearances).
  3. The question text, using small phrase patterns.

Beginner note on limits of this approach:
    Patterns catch the phrasings seen in this dataset; they will miss new
    wording. That is why every pattern hit is recorded with the exact text,
    unknown phrasing is reported in ``unresolved``, and the LLM adapter can
    later fill the gaps through the same interface. Creative clearance rules
    ("the image must show X") are *captured* here but cannot be *checked*
    without looking at the media, so they stay ``satisfied=None``.
"""

from __future__ import annotations

import re
from datetime import date

from tools.status import to_date

from .interpretation import (
    Block, CreativeCondition, RequestInterpretation, SharedCap, Source, TestOption, UnitValue, validate_interpretation,
)

_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], start=1)}
_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}
_MONEY = r"\$(\d+(?:,\d{3})*(?:\.\d+)?)"
_DATE_ISO = r"(20\d\d-\d\d-\d\d)"
_DATE_WORDS = r"((?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2})"


def _num(text: str) -> float:
    return float(text.replace(",", ""))


def _int_word(text: str) -> int:
    return _WORDS.get(text.lower(), None) or int(text)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.?!])\s+", text or "") if s.strip()]


def resolve_date(text: str | None, as_of) -> str | None:
    """'2026-12-10' or 'January 28' -> ISO date. Month-day takes as_of's year
    (or the next year if that would be more than ~6 months in the past)."""
    if not text:
        return None
    if re.fullmatch(_DATE_ISO, text):
        return text
    month, day = text.split()
    ref = to_date(as_of)
    guess = date(ref.year, _MONTHS[month.lower()], int(day))
    if (ref - guess).days > 180:
        guess = date(ref.year + 1, guess.month, guess.day)
    return guess.isoformat()


# ------------------------------------------------------------------ patterns

_BLOCK_PHRASES = re.compile(
    r"no partial blocks?|at most one complete block|full-budget alternatives|use at most one|indivisible|no partial placement",
    re.I)
_ONE_BLOCK_PRICE = re.compile(r"one (?:more )?" + _MONEY + r" (?:media )?block", re.I)
_POSITIVE_NET = re.compile(r"positive net value|pay for itself", re.I)
_ROUND_DOWN = re.compile(r"round(?:ing)?\b[^.]*\bdown|whole (?:qualifying )?outcome", re.I)
_MIN_OUTCOMES = re.compile(r"at least (\d+) confirmed (?:qualifying )?outcomes", re.I)
_UNIT_VALUE_Q = re.compile(_MONEY + r"(?: per qualifying (?:unit|order))? for (ad_\d+)", re.I)
_EFFECTIVE = re.compile(r"(?:published and )?effective on " + _DATE_ISO, re.I)
_ALREADY_NET = re.compile(r"already reflect", re.I)
_SHARED_COVERS = re.compile(r"shared cap covers ((?:ad_\d+(?:,\s*|\s+and\s+|\s*))+)together", re.I)
_SHARED_AMOUNT = re.compile(r"shared cap (?:published and )?effective on " + _DATE_ISO + r" (?:was|is) " + _MONEY, re.I)
_CONTRIBUTION_REC = re.compile(r"[Cc]ontribution is " + _MONEY + r" per qualifying", re.I)
_FULL_BOOKING_REC = re.compile(r"(?:indivisible booking|for this full " + _MONEY + r" booking|full block price)", re.I)
_NOT_CURRENT = re.compile(r"not approved for the current|too late to use|superseded|provisional", re.I)
_CREATIVE_RULE = re.compile(
    r"\b(must|requires?|required|needs|only if|cleared only|cleared for|is the version cleared|excluded|cannot (?:be used|fill|substitute)"
    r"|not approved|outside (?:this|its|the) (?:slot|booking|placement|clearance)|keep [^.]* visible|only approved|reserve only)\b",
    re.I)
_RATE_RULE = re.compile(r"rate must be|at least \d+%|limit|ceiling|cap\b", re.I)
# A clearance condition is about what viewers see or hear; test-scheduling
# sentences ("each arm must book 15 recipients") are not creative conditions.
_CREATIVE_NOUN = re.compile(
    r"\b(artwork|creative|footage|caption|image|imagery|video|copy|headline|label|logo|show(?:s|n|ing)?|display(?:ed|s)?"
    r"|visible|version|scene|photo|picture|wording|language|text|cut|opening|frame|shot|still|card|carousel|design)\b", re.I)
_TEST_SENTENCE = re.compile(r"\b(each arm|per arm|recipients|assigned per|sample size|review days?)\b", re.I)


def _is_creative_condition(sent: str) -> bool:
    return bool(_CREATIVE_RULE.search(sent) and _CREATIVE_NOUN.search(sent)
                and not _RATE_RULE.search(sent) and not _TEST_SENTENCE.search(sent) and "$" not in sent)
_DELIVERY_REF = re.compile(r"\b(delivery_\d+)\b")

# test pricing/timing phrases (question text or signed test quotes)
_MEDIA_PER_ARM = re.compile(r"(?:" + _MONEY + r"(?: of media)?[ -](?:for each|per)[ -]arm|media floor is " + _MONEY
                            + r" for each arm|[Mm]edia is " + _MONEY + r" per arm)", re.I)
_SETUP = re.compile(r"(?:one-time " + _MONEY + r" setup fee|setup is " + _MONEY + r" once|setup (?:fee|charge) of " + _MONEY + r")", re.I)
_NO_SETUP = re.compile(r"no setup (?:charge|fee)", re.I)
_TOTAL_OPTION = re.compile(r"\b([A-Z][a-z]+) costs " + _MONEY + r" total", re.I)
_SAMPLE = re.compile(r"(?:book|takes|needs) (\d+) (?:distinct |unique |assigned )?(?:eligible )?(?:recipients|people|users)?\s*per arm|must book (\d+) distinct", re.I)
_AVAILABLE = re.compile(r"(\d+) (?:approved unique users |available )per arm|with (\d+) available per arm", re.I)
_PER_DAY = re.compile(r"(\d+) (?:assigned )?per arm (?:per|each) day|assign (\d+) per arm each day|deliver(?:s)? (\d+) per arm per day", re.I)
_REVIEW_DAYS = re.compile(r"[Aa]llow (\w+) (?:more )?days? after delivery", re.I)
_START = re.compile(r"(?:test slot is|[Ss]tart|begins) (" + _DATE_WORDS[1:-1] + r"|20\d\d-\d\d-\d\d)", re.I)
_RESULT_DEADLINE = re.compile(r"(?:" + _DATE_WORDS + r" result deadline|settle by " + _DATE_WORDS + r"|result (?:by|before) " + _DATE_WORDS
                              + r"|review date (?:of|is) " + _DATE_WORDS + r")", re.I)


def _first(m: re.Match | None) -> str | None:
    if not m:
        return None
    return next((g for g in m.groups() if g), None)


class RuleBasedInterpreter:
    name = "rule_based_v1"

    def interpret(self, evidence: dict) -> RequestInterpretation:
        req = evidence["request"]
        q = req["question"] or ""
        as_of = req["as_of"]
        it = RequestInterpretation(case_id=req["case_id"], interpreter=self.name)

        # 1) structured columns ----------------------------------------
        if req.get("outcome_value_usd") is not None:
            it.default_unit_value_usd = req["outcome_value_usd"]
            it.note("default_unit_value_usd", Source("request_csv", "structured", "outcome_value_usd"))
        if req.get("incentive_cost_usd") is not None:
            it.incentive_per_outcome_usd = req["incentive_cost_usd"]
            it.note("incentive_per_outcome_usd", Source("request_csv", "structured", "incentive_cost_usd"))

        # 2) signed records in effect at as_of ------------------------------
        current_limits = [l for sr in evidence["spend_room"] for l in sr["ad_limits"] if l["current"]]
        for lim in current_limits:
            rec = lim["current"]
            reason = rec["reason"] or ""
            src = Source(f"ad_limit:{rec['limit_id']}", "pattern", reason[:240])
            if _FULL_BOOKING_REC.search(reason) and not _NOT_CURRENT.search(reason) and rec["max_spend_usd"]:
                it.blocks.append(Block(lim["ad_id"], lim["scope_id"], rec["max_spend_usd"], src))
                it.note("blocks", src)
            m = _CONTRIBUTION_REC.search(reason)
            if m and not _NOT_CURRENT.search(reason):
                it.unit_values.append(UnitValue(lim["ad_id"], _num(m.group(1)),
                                                before_incentive="before the per-order incentive" in reason,
                                                effective_on=rec["effective_on"], scope_id=lim["scope_id"], source=src))
            self._test_terms(reason, as_of, src, it)
            for sent in _sentences(reason):
                if _is_creative_condition(sent):
                    it.creative_conditions.append(CreativeCondition(sent, lim["scope_id"], lim["ad_id"], None, src))

        # 3) question text -------------------------------------------------
        qsrc = lambda snippet: Source("question_text", "pattern", snippet)  # noqa: E731
        if _BLOCK_PHRASES.search(q) or it.blocks:
            it.booking_mode = "single_block"
            it.note("booking_mode", qsrc(_BLOCK_PHRASES.search(q).group(0)) if _BLOCK_PHRASES.search(q)
                    else Source("ad_limit", "pattern", "signed indivisible booking record"))
        m = _ONE_BLOCK_PRICE.search(q)
        if m:
            it.booking_mode = "single_block"
            it.block_price_usd = _num(m.group(1))
            it.note("block_price_usd", qsrc(m.group(0)))
        if _POSITIVE_NET.search(q) or (it.booking_mode == "single_block" and req["objective"] == "net_value"):
            it.require_positive_net = True
            it.note("require_positive_net", qsrc(_POSITIVE_NET.search(q).group(0)) if _POSITIVE_NET.search(q)
                    else Source("default", "default", "net-value block must pay for itself"))
        if _ROUND_DOWN.search(q):
            it.projection_rounding = "floor"
            it.note("projection_rounding", qsrc(_ROUND_DOWN.search(q).group(0)))
        m = _MIN_OUTCOMES.search(q)
        if m:
            it.min_confirmed_outcomes = int(m.group(1))
            it.note("min_confirmed_outcomes", qsrc(m.group(0)))

        eff = _EFFECTIVE.search(q)
        already_net = bool(_ALREADY_NET.search(q))
        for sent in _sentences(q):
            if "shared cap" in sent.lower():
                continue
            for m in _UNIT_VALUE_Q.finditer(sent):
                it.unit_values.append(UnitValue(m.group(2), _num(m.group(1)), before_incentive=not already_net,
                                                effective_on=eff.group(1) if eff else None, source=qsrc(sent)))

        covers = _SHARED_COVERS.search(q)
        if covers:
            ads = re.findall(r"ad_\d+", covers.group(1))
            for m in _SHARED_AMOUNT.finditer(q):
                it.shared_caps.append(SharedCap(ads, _num(m.group(2)), m.group(1), source=qsrc(m.group(0))))
            if not _SHARED_AMOUNT.search(q):
                it.unresolved.append("shared cap mentioned but no amount/date could be read")

        self._test_terms(q, as_of, qsrc(q[:200]), it, question=True)
        it.reference_delivery_ids = sorted(set(_DELIVERY_REF.findall(q)))
        for sent in _sentences(q):
            # "Check the clearance and say what must be displayed" is an instruction to
            # report, not a new condition; the condition itself lives in the signed record.
            if re.match(r"\s*(check|say|explain|state|report|tell|describe)\b", sent, re.I):
                continue
            if re.search(r"(placement|approval|clearance|creative)[^.]*\b(requires?|must)\b", sent, re.I) and not _RATE_RULE.search(sent):
                it.creative_conditions.append(CreativeCondition(sent, None, None, None, qsrc(sent)))

        self._resolve_effective(it, as_of)
        if it.booking_mode == "single_block" and not it.blocks and it.block_price_usd is None:
            it.unresolved.append("block booking requested but no block price found; falling back to flexible")
            it.booking_mode = "flexible"
        if it.creative_conditions:
            it.unresolved.append(f"{len(it.creative_conditions)} creative clearance condition(s) need media review")
        validate_interpretation(it, evidence)
        return it

    # ----------------------------------------------------------- helpers

    def _test_terms(self, text: str, as_of, src: Source, it: RequestInterpretation, question: bool = False) -> None:
        """Read test pricing/timing. Several 'X costs $N total' options are kept separately."""
        options = []
        for sent in _sentences(text):
            m = _TOTAL_OPTION.search(sent)
            if m:
                options.append(TestOption(
                    name=m.group(1).lower(), total_cost_usd=_num(m.group(2)),
                    sample_per_arm=_int_or_none(_first(_SAMPLE.search(sent))),
                    available_per_arm=_int_or_none(_first(_AVAILABLE.search(sent))),
                    assign_per_arm_per_day=_int_or_none(_first(_PER_DAY.search(sent))), source=src))
        media = _MEDIA_PER_ARM.search(text)
        if media and not options:
            options.append(TestOption(
                media_per_arm_usd=_num(_first(media)),
                sample_per_arm=_int_or_none(_first(_SAMPLE.search(text))),
                available_per_arm=_int_or_none(_first(_AVAILABLE.search(text))),
                assign_per_arm_per_day=_int_or_none(_first(_PER_DAY.search(text))), source=src))
        setup = _SETUP.search(text)
        review = _REVIEW_DAYS.search(text)
        start = _START.search(text)
        deadline = _RESULT_DEADLINE.search(text)
        for opt in options:
            opt.setup_fee_usd = _num(_first(setup)) if setup else 0.0
            opt.review_days = _int_word(review.group(1)) if review else None
            opt.start_date = resolve_date(start.group(1), as_of) if start else None
            opt.result_deadline = resolve_date(_first(deadline), as_of) if deadline else None
        if options:
            it.test_options.extend(options)
            it.note("test_options", src)
        # The question can add a deadline or fee to a quote found in a signed record.
        if question and deadline and it.test_options:
            for opt in it.test_options:
                opt.result_deadline = opt.result_deadline or resolve_date(_first(deadline), as_of)
        if question and setup and it.test_options:
            for opt in it.test_options:
                opt.setup_fee_usd = opt.setup_fee_usd or _num(_first(setup))
        if _NO_SETUP.search(text):
            for opt in it.test_options:
                opt.setup_fee_usd = 0.0

    def _resolve_effective(self, it: RequestInterpretation, as_of) -> None:
        """Keep only terms in effect at as_of; for shared caps keep the latest effective one."""
        cutoff = to_date(as_of)
        kept = []
        for uv in it.unit_values:
            if uv.effective_on and to_date(uv.effective_on) > cutoff:
                it.unresolved.append(f"unit value for {uv.ad_id} effective {uv.effective_on} ignored (after as_of)")
            else:
                kept.append(uv)
        it.unit_values = kept
        by_group: dict[tuple, SharedCap] = {}
        for cap in it.shared_caps:
            if cap.effective_on and to_date(cap.effective_on) > cutoff:
                it.unresolved.append(f"shared cap ${cap.amount_usd} effective {cap.effective_on} ignored (after as_of)")
                continue
            key = (tuple(sorted(cap.ad_ids)), cap.scope_id)
            if key not in by_group or (cap.effective_on or "") > (by_group[key].effective_on or ""):
                by_group[key] = cap
        it.shared_caps = list(by_group.values())


def _int_or_none(text):
    return int(text) if text not in (None, "") else None
