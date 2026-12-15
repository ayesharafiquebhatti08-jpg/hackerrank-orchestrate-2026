"""Creative details: ad copy, CTA, media files, peer ads and video segments.

Data quirk found during inspection: ``ads.media_path`` can hold several
paths separated by new lines (carousel images). We split them into a list
and check each file exists.

Video segment timestamps are milliseconds from the start of the linked
original video; ``mmss()`` turns them into "00:03" style labels for citing.
"""

from __future__ import annotations

from .db import dataset_dir, placeholders, query
from .status import visible

VIDEO_EXT = {".mp4", ".mov", ".webm"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


def mmss(ms: int) -> str:
    seconds = int(ms) // 1000
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _media(media_path: str) -> list[dict]:
    files = []
    for raw in (media_path or "").splitlines():
        rel = raw.strip()
        if not rel:
            continue
        path = dataset_dir() / rel
        ext = path.suffix.lower()
        files.append({
            "path": rel,
            "kind": "video" if ext in VIDEO_EXT else "image" if ext in IMAGE_EXT else "other",
            "exists": path.exists(),
        })
    return files


def _format_ad(row: dict) -> dict:
    media = _media(row["media_path"])
    kinds = {m["kind"] for m in media}
    row = dict(row)
    row["source_id"] = row["ad_id"]
    row["media"] = media
    row["format"] = ("text_only" if not media else "video" if "video" in kinds
                     else "carousel" if len(media) > 1 else "image")
    return row


def get_ads(ad_ids) -> dict[str, dict]:
    ids = list(ad_ids)
    rows = query("ads", f"SELECT * FROM ads WHERE ad_id IN ({placeholders(ids)})", ids)
    return {r["ad_id"]: _format_ad(r) for r in rows}


def get_campaign_ads(campaign_id: str, include_peers: bool = True) -> list[dict]:
    sql = "SELECT * FROM ads WHERE campaign_id = ?" + ("" if include_peers else " AND ad_source = 'campaign'")
    return [_format_ad(r) for r in query("ads", sql + " ORDER BY ad_source, ad_id", (campaign_id,))]


def get_video_segments(delivery_ids, as_of) -> dict[str, list[dict]]:
    """Segment engagement per delivery, reported by ``as_of``, in time order.

    Adds simple derived numbers for each segment:
      retention_pct  -> share of playbacks still going at the segment end
      drop_off       -> playbacks lost inside the segment
    """
    ids = list(delivery_ids)
    rows = query(
        "video_segment_metrics",
        f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({placeholders(ids)}) "
        "ORDER BY delivery_id, segment_start_ms",
        ids,
    )
    out: dict[str, list[dict]] = {}
    for r in rows:
        if not visible(r["reported_on"], as_of):
            continue
        r["source_id"] = r["segment_report_id"]
        r["window"] = f"{mmss(r['segment_start_ms'])}–{mmss(r['segment_end_ms'])}"
        r["drop_off"] = r["playbacks_at_start"] - r["playbacks_at_end"]
        r["retention_pct"] = round(r["playbacks_at_end"] / r["playbacks_at_start"] * 100, 2) if r["playbacks_at_start"] else None
        out.setdefault(r["delivery_id"], []).append(r)
    return out
