"""One call that gathers all evidence for a case, already cut off at ``as_of``.

The future agent (rules or an AI model) should receive this bundle instead of
raw database access. That keeps the cutoff rule in one place and makes every
claim traceable to a ``source_id``.

Command-line use (prints JSON)::

    python code/tools/evidence.py case_01 --file sample
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow "python code/tools/evidence.py"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "tools"

from .ab_tests import get_case_comparisons  # noqa: E402
from .briefs import get_brief  # noqa: E402
from .creatives import get_ads, get_campaign_ads, get_video_segments  # noqa: E402
from .delivery import get_case_deliveries, get_peer_deliveries  # noqa: E402
from .metrics import ad_scope_metrics  # noqa: E402
from .outcomes import get_outcomes  # noqa: E402
from .requests_tool import get_request  # noqa: E402
from .scopes import get_case_scopes, spend_room  # noqa: E402
from .secondary import get_secondary  # noqa: E402


def gather_case_evidence(case_id: str, request_file: str | None = None, value_per_outcome: dict | None = None) -> dict:
    req = get_request(case_id, request_file)
    as_of = req["as_of"]

    deliveries = get_case_deliveries(case_id, as_of)
    delivery_ids = [d["delivery_id"] for d in deliveries]
    outcomes = get_outcomes(delivery_ids, as_of, req["success_event"])
    secondary = get_secondary(deliveries, as_of, req["secondary_metric"])
    for d in deliveries:
        d["funnel"] = outcomes[d["delivery_id"]]["events"]

    peers = get_peer_deliveries(req["campaign_id"], as_of)
    peer_outcomes = get_outcomes([p["delivery_id"] for p in peers], as_of)
    for p in peers:
        p["funnel"] = peer_outcomes[p["delivery_id"]]["events"]

    ads_used = get_ads({d["ad_id"] for d in deliveries})
    return {
        "request": req,
        "as_of": as_of,
        "brief": get_brief(req["campaign_id"]),
        "scopes": get_case_scopes(case_id),
        "spend_room": spend_room(case_id, as_of),
        "deliveries": deliveries,
        "metrics": ad_scope_metrics(req, deliveries, outcomes, secondary, value_per_outcome),
        "comparisons": get_case_comparisons(delivery_ids, as_of, req["success_event"], req["secondary_metric"],
                                            req["secondary_operator"], req["secondary_limit_pct"]),
        "creatives": list(ads_used.values()),
        "campaign_ads": get_campaign_ads(req["campaign_id"]),
        "video_segments": get_video_segments(delivery_ids, as_of),
        "peer_deliveries": peers,
    }


def summarize(bundle: dict) -> dict:
    """A short, human-readable digest of a bundle (useful for logs and tests)."""
    return {
        "case_id": bundle["request"]["case_id"],
        "as_of": bundle["as_of"],
        "budget_usd": bundle["request"]["budget_usd"],
        "objective": bundle["request"]["objective"],
        "eligible_scopes": [s["scope_id"] for s in bundle["scopes"] if s["eligible"]],
        "deliveries": len(bundle["deliveries"]),
        "metrics": [
            f'{m["ad_variant_id"]}@{m["scope"]["scope_id"]}: {m["primary"]["name"]}={m["primary"]["value"]} '
            f'({m["primary"]["status"]}), {m["secondary"]["name"]}={m["secondary"]["value"]} '
            f'({m["secondary"]["status"]}, meets={m["secondary"]["meets_limit"]})'
            for m in bundle["metrics"]
        ],
        "comparisons": [c["comparison_id"] for c in bundle["comparisons"]],
        "video_segment_deliveries": sorted(bundle["video_segments"]),
        "peer_deliveries": len(bundle["peer_deliveries"]),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Print the evidence bundle for one case.")
    ap.add_argument("case_id")
    ap.add_argument("--file", choices=["scored", "sample"], default=None)
    ap.add_argument("--summary", action="store_true", help="print a short digest instead of the full bundle")
    args = ap.parse_args()
    b = gather_case_evidence(args.case_id, args.file)
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(summarize(b) if args.summary else b, indent=2, ensure_ascii=False, default=str))
