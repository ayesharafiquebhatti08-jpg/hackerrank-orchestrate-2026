"""Connects creative clearance verification to the planner.

``ClearanceVerifier.apply(evidence, interp)`` is the hook ``plan_case`` calls.
It turns every clearance condition into per-ad checks:

* a condition from a signed ad_limits record already names its ad and scope;
* a question-level condition ("placement approval requires the shipped
  creative to use X") applies to every ad that could be funded in the case,
  so it is copied once per candidate ad.

Each check gets ``satisfied`` = True / False / None from the CreativeService.
Mocked verdicts are only accepted when ``allow_mock=True`` (unit tests); in any
real run a mock verdict is downgraded to None (unverified), so it can never
unlock spending.
"""

from __future__ import annotations

from dataclasses import replace

from planner.interpretation import CreativeCondition, RequestInterpretation

from .creative import CreativeService


def segments_by_ad(evidence: dict) -> dict[str, list[tuple[int, int]]]:
    ad_of = {d["delivery_id"]: d["ad_id"] for d in evidence["deliveries"]}
    out: dict[str, set] = {}
    for did, segs in evidence.get("video_segments", {}).items():
        for s in segs:
            out.setdefault(ad_of.get(did), set()).add((s["segment_start_ms"], s["segment_end_ms"]))
    return {k: sorted(v) for k, v in out.items() if k}


class ClearanceVerifier:
    def __init__(self, service: CreativeService, allow_mock: bool = False):
        self.service = service
        self.allow_mock = allow_mock
        self.verdicts: list[dict] = []

    def apply(self, evidence: dict, interp: RequestInterpretation) -> list[dict]:
        case_id = evidence["request"]["case_id"]
        ads = {a["ad_id"]: a for a in evidence["campaign_ads"]}
        eligible = {s["scope_id"] for s in evidence["scopes"] if s["eligible"]}
        candidate_ads = sorted({m["ad_variant_id"] for m in evidence["metrics"] if m["scope"]["scope_id"] in eligible})
        segs = segments_by_ad(evidence)

        expanded: list[CreativeCondition] = []
        for cc in interp.creative_conditions:
            targets = [cc.ad_id] if cc.ad_id else candidate_ads
            for ad_id in targets:
                expanded.append(replace(cc, ad_id=ad_id))

        out = []
        for cc in expanded:
            ad = ads.get(cc.ad_id)
            if ad is None:
                v = {"condition": cc.text, "ad_id": cc.ad_id, "satisfied": None, "cleared": "unknown",
                     "evidence": "ad not found in catalog", "reference": None, "provider": "none", "model": "none",
                     "is_mock": False, "cache_hit": False}
            else:
                v = self.service.verify(cc.text, ad, segs.get(cc.ad_id), case_id)
            if v.get("is_mock") and not self.allow_mock:
                v = dict(v, satisfied=None, cleared="unknown", evidence="mock verdict ignored outside tests")
            cc.satisfied = v["satisfied"]
            cc.evidence = v.get("evidence")
            cc.reference = v.get("reference")
            cc.verified_by = f"{v.get('provider')}:{v.get('model')}" if v["satisfied"] is not None else None
            v["scope_id"] = cc.scope_id
            v["source"] = cc.source.origin if cc.source else None
            out.append(v)
        interp.creative_conditions = expanded
        self.verdicts.extend(out)
        return out
