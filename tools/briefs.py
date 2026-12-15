"""Campaign briefs: read dataset/campaign_briefs/*.md and pull out key fields.

Briefs are short markdown files. We keep the full text (an AI model can read
it later) and also extract the few fields code needs: total budget, testing
allowance, primary metric and qualifying outcome.
"""

from __future__ import annotations

import re
from functools import lru_cache

from .db import dataset_dir

_CAMPAIGN_ID = re.compile(r"Campaign ID\*\*\s*`(campaign_\d+)`")
_BULLET = re.compile(r"^- \*\*(.+?)\*\*\s*(.*)$")
_MONEY = re.compile(r"USD\s*([\d,]+(?:\.\d+)?)")


def _money(text: str | None) -> float | None:
    m = _MONEY.search(text or "")
    return float(m.group(1).replace(",", "")) if m else None


@lru_cache(maxsize=None)
def _index() -> dict[str, str]:
    """Map campaign_id -> brief file name by reading the ID inside each file."""
    index = {}
    for path in sorted((dataset_dir() / "campaign_briefs").glob("*.md")):
        m = _CAMPAIGN_ID.search(path.read_text(encoding="utf-8"))
        if m:
            index[m.group(1)] = path.name
    return index


def list_briefs() -> dict[str, str]:
    return dict(_index())


@lru_cache(maxsize=None)
def get_brief(campaign_id: str) -> dict:
    """Return the parsed brief for a campaign, or raise KeyError."""
    name = _index().get(campaign_id)
    if name is None:
        raise KeyError(f"No brief found for {campaign_id}")
    text = (dataset_dir() / "campaign_briefs" / name).read_text(encoding="utf-8")
    lines = text.splitlines()
    fields, sections, current = {}, {}, None
    for line in lines:
        if line.startswith("## "):
            current = line[3:].strip()
            sections[current] = []
            continue
        m = _BULLET.match(line.strip())
        if m:
            fields[m.group(1).strip()] = m.group(2).strip()
        if current is not None and line.strip():
            sections[current].append(line.strip())
    return {
        "source_id": f"brief:{name}",
        "campaign_id": campaign_id,
        "title": lines[0].lstrip("# ").strip() if lines else "",
        "about": " ".join(sections.get("What the campaign is about", [])),
        "primary_metric": fields.get("Primary metric"),
        "qualifying_outcome": fields.get("Qualifying outcome"),
        "total_budget_usd": _money(fields.get("Total budget")),
        "testing_allowance_usd": _money(fields.get("Testing allowance")),
        "decision_deadline": fields.get("Decision deadline"),
        "fields": fields,
        "text": text,
    }
