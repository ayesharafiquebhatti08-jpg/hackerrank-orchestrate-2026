"""Versioned prompt templates and the JSON schemas the model must return.

Change ``PROMPT_VERSION`` whenever a template changes: the cache key includes
it, so stale answers are never reused with a new prompt.

Design rules for every prompt:
* The model reports what it SEES or READS, with a reference (timestamp,
  image detail or exact copy line). It never computes budgets or metrics.
* "unknown" is always an allowed answer, and the planner treats it as not
  passing. A small model saying "unknown" is better than a confident guess.
* Answers are short JSON objects validated against a schema (Ollama's
  ``format`` parameter enforces the schema at decode time).
"""

from __future__ import annotations

import json

PROMPT_VERSION = "p3c-v1"

# ----------------------------------------------------------- creative analysis

CREATIVE_ANALYSIS_SYSTEM = (
    "You inspect advertising creatives. Describe only what is visible or readable. "
    "Quote on-screen text exactly as written. If something is unreadable, say so. Do not guess brands or claims."
)

CREATIVE_ANALYSIS_SCHEMA = {
    "type": "object",
    "required": ["frames", "summary"],
    "properties": {
        "frames": {"type": "array", "items": {"type": "object", "required": ["ref", "visible_text", "description"],
                   "properties": {"ref": {"type": "string"}, "visible_text": {"type": "array", "items": {"type": "string"}},
                                  "description": {"type": "string"}, "people": {"type": "string"},
                                  "product": {"type": "string"}}}},
        "summary": {"type": "string"},
        "call_to_action_seen": {"type": ["string", "null"]},
    },
}


def creative_analysis_prompt(kind: str, refs: list[str]) -> str:
    """refs: one label per attached image, e.g. "00:03" for a video frame or "image 2"."""
    return (
        f"These {len(refs)} image(s) come from one {kind} advertisement, in order. Labels: {', '.join(refs)}.\n"
        "For each image return: ref (the label), visible_text (every readable line, exact), description "
        "(scene, objects, colours, layout in one or two sentences), people (who is visible and what they do, or ''), "
        "product (product or packaging visible, or ''). Then a one-sentence summary of the whole creative and the "
        "call to action you can see (or null). Return JSON only."
    )


# ------------------------------------------------------- clearance verification

CLEARANCE_SYSTEM = (
    "You check whether an advertisement satisfies a placement clearance condition. Use only the ad copy and the "
    "attached images. Answer \"yes\" only if the evidence clearly shows the condition is met, \"no\" only if it "
    "clearly shows it is not met, otherwise \"unknown\". Cite the exact image label or copy line you relied on."
)

CLEARANCE_SCHEMA = {
    "type": "object",
    "required": ["cleared", "evidence", "reference"],
    "properties": {
        "cleared": {"enum": ["yes", "no", "unknown"]},
        "evidence": {"type": "string"},
        "reference": {"type": ["string", "null"]},
        "required_display": {"type": ["string", "null"]},
    },
}


def clearance_prompt(condition: str, ad: dict, refs: list[str], analysis_summary: str | None) -> str:
    lines = [
        f"Clearance condition: \"{condition}\"",
        f"Ad {ad['ad_id']} ({ad.get('format')}). Copy: \"{ad.get('ad_copy') or ''}\". Button: \"{ad.get('cta') or ''}\".",
    ]
    if refs:
        lines.append(f"Attached images, in order: {', '.join(refs)}.")
    else:
        lines.append("No images are attached: this ad is text only.")
    if analysis_summary:
        lines.append(f"Earlier description of the media (may be incomplete): {analysis_summary}")
    lines.append(
        "Does this ad, as it would be shipped, satisfy the condition? A condition that EXCLUDES something is met "
        "when the excluded thing is absent. Return JSON: cleared (yes/no/unknown), evidence (one sentence), "
        "reference (image label such as 00:03 or 'image 1', or the exact copy line), required_display "
        "(what must be visible for clearance, in a few words)."
    )
    return "\n".join(lines)


# ---------------------------------------------------- request interpretation

INTERPRETATION_SYSTEM = (
    "You turn a marketing request into structured constraints. Only report values written in the text. "
    "Use null when a value is not stated. Never compute allocations."
)


def interpretation_prompt(question: str, as_of: str, limit_reasons: list[str], schema: dict) -> str:
    return (
        f"Evidence cutoff (as_of): {as_of}\nRequest: {question}\n"
        f"Signed limit records in effect: {json.dumps(limit_reasons, ensure_ascii=False)}\n"
        f"Return JSON matching this schema: {json.dumps(schema)}"
    )


# ------------------------------------------- creative + A/B test recommendation

RECOMMENDATION_SYSTEM = (
    "You are a performance-marketing analyst. Suggest at most one creative change and one A/B test that would "
    "answer the client's open question. Ground every suggestion in the supplied facts and cite their ids. "
    "Do not invent numbers; the budget figures are already computed."
)

RECOMMENDATION_SCHEMA = {
    "type": "object",
    "required": ["creative_recommendations", "proposed_test", "comparison_findings"],
    "properties": {
        "comparison_findings": {"type": "array", "items": {
            "type": "object", "required": ["comparison_id", "interpretation"],
            "properties": {"comparison_id": {"type": "string"}, "interpretation": {"type": "string"},
                           "isolates_single_element": {"type": "boolean"}}}},
        "creative_recommendations": {"type": "array", "maxItems": 2, "items": {
            "type": "object", "required": ["ad_variant_id", "element", "proposed_change", "reason", "source_id"],
            "properties": {"ad_variant_id": {"type": ["string", "null"]}, "element": {"type": "string"},
                           "proposed_change": {"type": "string"}, "reference": {"type": ["string", "null"]},
                           "reason": {"type": "string"}, "source_id": {"type": "string"}}}},
        "proposed_test": {"type": ["object", "null"], "required": ["arms", "varied", "held_fixed", "decision_rule"],
                          "properties": {"arms": {"type": "array", "items": {"type": "string"}},
                                         "varied": {"type": "array", "items": {"type": "string"}},
                                         "held_fixed": {"type": "array", "items": {"type": "string"}},
                                         "decision_rule": {"type": "string"}}},
    },
}


def recommendation_prompt(facts: dict) -> str:
    return (
        "Facts (JSON, all ids are citable):\n" + json.dumps(facts, ensure_ascii=False, default=str) +
        "\nReturn JSON with three parts:\n"
        "1. comparison_findings: for each completed comparison, one or two sentences on what changed between the "
        "arms, how the primary metric and the secondary limit moved (use the given numbers only), whether the test "
        "isolates a single element (only then credit that element), and whether it changes the plan.\n"
        "2. creative_recommendations: keep/edit/make; element, proposed_change, reference (video timestamp, exact "
        "copy line or image detail), reason, source_id.\n"
        "3. proposed_test: arms, varied, held_fixed, decision_rule naming the primary metric and the secondary "
        "limit; or null if no test would change the decision."
    )
