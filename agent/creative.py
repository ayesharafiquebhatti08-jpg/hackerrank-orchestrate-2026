"""Creative analysis and clearance verification, cached and resumable.

``CreativeService`` is the only place a model looks at media.

* ``analyze_ad(ad)``  -> what each image / video frame shows (cached per file).
* ``verify(condition, ad)`` -> a clearance verdict: cleared yes / no / unknown,
  with the evidence sentence and a reference (frame time, image label or copy
  line). Cached per (condition, ad copy, media bytes, model, prompt version).

Failure policy: if no model is available, the call fails, or the reply is not
valid JSON, the verdict is ``unknown`` (``satisfied=None``) and is NOT cached,
so a later run with a working model retries it. The planner never treats
``unknown`` as passing.
"""

from __future__ import annotations

import time
from pathlib import Path

from tools.db import dataset_dir

from . import prompts
from .cache import DEFAULT_CACHE_DIR, JsonCache, file_sha256, make_key
from .llm import ModelUnavailable, UsageLedger, usage_of
from .media import FFmpegUnavailable, extract_frames, plan_timestamps, video_duration

FRAME_SETTINGS = {"every_s": 3.0, "max_frames": 10, "width": 768}
MAX_IMAGES_PER_CALL = 8


class CreativeService:
    def __init__(self, client=None, cache_root: Path = DEFAULT_CACHE_DIR, ledger: UsageLedger | None = None,
                 frame_settings: dict | None = None):
        self.client = client
        self.cache_root = Path(cache_root)
        self.analysis_cache = JsonCache(cache_root, "creative_analysis")
        self.verdict_cache = JsonCache(cache_root, "clearance")
        self.ledger = ledger or UsageLedger()
        self.frames = dict(FRAME_SETTINGS, **(frame_settings or {}))
        self._available = None

    # ----------------------------------------------------------- helpers
    @property
    def model_name(self) -> str:
        return getattr(self.client, "model", "none")

    @property
    def provider(self) -> str:
        return getattr(self.client, "provider", "none")

    def available(self) -> bool:
        if self._available is None:
            self._available = bool(self.client) and self.client.is_available()
        return self._available

    def media_inputs(self, ad: dict, segments_ms: list[tuple[int, int]] | None = None) -> list[dict]:
        """Images the model will see for this ad: [{"ref", "path", "file", "t"}]."""
        items, n_img = [], 0
        for m in ad.get("media", []):
            path = dataset_dir() / m["path"]
            if not path.exists():
                continue
            if m["kind"] == "image":
                n_img += 1
                items.append({"ref": f"image {n_img}", "path": path, "file": m["path"], "t": None})
            elif m["kind"] == "video":
                ts = plan_timestamps(video_duration(path) or 0, segments_ms, self.frames["every_s"], self.frames["max_frames"])
                for fr in extract_frames(path, ts, self.cache_root, self.frames["width"]):
                    if fr["path"] is None:          # frame could not be decoded; skip, do not guess
                        continue
                    items.append({"ref": fr["ref"], "path": fr["path"], "file": m["path"], "t": fr["t"]})
        return items

    def _media_fingerprint(self, ad: dict) -> list[str]:
        return [file_sha256(dataset_dir() / m["path"]) for m in ad.get("media", []) if (dataset_dir() / m["path"]).exists()]

    def _call(self, purpose, case_id, system, user, images, schema, max_out=700, key=None):
        reply = self.client.chat(system, user, [i["path"] for i in images], schema, max_out)
        try:
            data = reply.json()
            ok = True
        except (ValueError, TypeError) as e:
            data, ok = {"_error": f"invalid JSON: {e}"}, False
        self.ledger.record_reply(reply, purpose, case_id, ok, key=key)
        return reply, data, ok

    # ---------------------------------------------------------- analysis
    def analyze_ad(self, ad: dict, segments_ms=None, case_id: str | None = None) -> dict:
        """Describe every media file of the ad. Text-only ads need no model call."""
        if not ad.get("media"):
            return {"ad_id": ad["ad_id"], "status": "text_only", "files": []}
        if not self.available():
            return {"ad_id": ad["ad_id"], "status": "unavailable", "reason": "no vision model available", "files": []}
        files = []
        try:
            items = self.media_inputs(ad, segments_ms)
        except FFmpegUnavailable as e:
            return {"ad_id": ad["ad_id"], "status": "unavailable", "reason": str(e), "files": []}
        by_file = {}
        for it in items:
            by_file.setdefault(it["file"], []).append(it)
        for rel, imgs in by_file.items():
            kind = "video" if imgs[0]["t"] is not None else ("carousel" if len(by_file) > 1 else "image")
            key = make_key("analysis", file_sha256(dataset_dir() / rel), [i["ref"] for i in imgs], self.model_name,
                           prompts.PROMPT_VERSION, self.frames)
            hit = self.analysis_cache.get(key)
            if hit is not None:
                self.ledger.record_cache_hit("creative_analysis", hit["provider"], hit["model"], case_id, hit["is_mock"],
                                             key, hit.get("usage"))
                files.append(hit)
                continue
            try:
                reply, data, ok = self._call("creative_analysis", case_id, prompts.CREATIVE_ANALYSIS_SYSTEM,
                                             prompts.creative_analysis_prompt(kind, [i["ref"] for i in imgs[:MAX_IMAGES_PER_CALL]]),
                                             imgs[:MAX_IMAGES_PER_CALL], prompts.CREATIVE_ANALYSIS_SCHEMA, 900, key)
            except ModelUnavailable as e:
                files.append({"file": rel, "status": "unavailable", "reason": str(e)})
                continue
            entry = {"file": rel, "kind": kind, "refs": [i["ref"] for i in imgs], "status": "ok" if ok else "invalid",
                     "result": data, "provider": reply.provider, "model": reply.model, "is_mock": reply.is_mock,
                     "prompt_version": prompts.PROMPT_VERSION, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                     "usage": usage_of(reply)}
            if ok:
                self.analysis_cache.put(key, entry)
            files.append(entry)
        status = "ok" if files and all(f.get("status") == "ok" for f in files) else "partial"
        return {"ad_id": ad["ad_id"], "status": status, "files": files}

    # --------------------------------------------------------- clearance
    def verify(self, condition: str, ad: dict, segments_ms=None, case_id: str | None = None,
               analysis_summary: str | None = None) -> dict:
        base = {"condition": condition, "ad_id": ad["ad_id"], "satisfied": None, "cleared": "unknown",
                "evidence": "", "reference": None, "provider": self.provider, "model": self.model_name,
                "is_mock": getattr(self.client, "provider", "") == "mock", "cache_hit": False}
        if not self.available():
            return base | {"evidence": "not verified: no vision model available"}
        key = make_key("clearance", condition, ad.get("ad_copy"), ad.get("cta"), self._media_fingerprint(ad),
                       self.model_name, prompts.PROMPT_VERSION, self.frames)
        hit = self.verdict_cache.get(key)
        if hit is not None:
            self.ledger.record_cache_hit("clearance", hit["provider"], hit["model"], case_id, hit["is_mock"],
                                         key, hit.get("usage"))
            return hit | {"cache_hit": True}
        try:
            images = self.media_inputs(ad, segments_ms)[:MAX_IMAGES_PER_CALL]
        except FFmpegUnavailable as e:
            return base | {"evidence": f"not verified: {e}"}
        try:
            reply, data, ok = self._call("clearance", case_id, prompts.CLEARANCE_SYSTEM,
                                         prompts.clearance_prompt(condition, ad, [i["ref"] for i in images], analysis_summary),
                                         images, prompts.CLEARANCE_SCHEMA, 300, key)
        except ModelUnavailable as e:
            return base | {"evidence": f"not verified: {e}"}
        if not ok or data.get("cleared") not in ("yes", "no", "unknown"):
            return base | {"evidence": "not verified: model reply was not valid", "provider": reply.provider,
                           "model": reply.model, "is_mock": reply.is_mock}
        verdict = base | {
            "cleared": data["cleared"], "satisfied": {"yes": True, "no": False}.get(data["cleared"]),
            "evidence": data.get("evidence", ""), "reference": data.get("reference"),
            "required_display": data.get("required_display"), "provider": reply.provider, "model": reply.model,
            "is_mock": reply.is_mock, "media_refs": [i["ref"] for i in images],
            "media_files": sorted({i["file"] for i in images}), "prompt_version": prompts.PROMPT_VERSION,
            "usage": usage_of(reply),
        }
        self.verdict_cache.put(key, verdict)
        return verdict
