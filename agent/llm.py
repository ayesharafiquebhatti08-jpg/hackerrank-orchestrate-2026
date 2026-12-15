"""Model clients and the usage ledger.

Two clients share one tiny interface, ``chat(...) -> ModelReply``:

* ``OllamaClient`` talks to a local Ollama server over HTTP (stdlib urllib,
  no extra packages). Token counts come from Ollama's own response fields
  (``prompt_eval_count`` / ``eval_count``) -- never estimated.
* ``MockClient`` returns canned JSON for tests. Every reply it makes is
  marked ``provider="mock"`` and ``is_mock=True`` so that mocked output can be
  detected and refused anywhere it matters (clearance gate, scored run,
  evaluator).

``UsageLedger`` records one line per model call (or cache hit) so the usage
report is built from what actually happened in the run.
"""

from __future__ import annotations

import base64
import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
DEFAULT_VISION_MODEL = os.environ.get("CAMPAIGN_VISION_MODEL", "qwen3-vl:4b-instruct")


class ModelUnavailable(RuntimeError):
    """The model server or the model itself is not reachable/installed."""


@dataclass
class ModelReply:
    text: str
    provider: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    seconds: float
    is_mock: bool = False
    raw: dict = field(default_factory=dict, repr=False)

    def json(self) -> dict:
        return parse_json_reply(self.text)


def parse_json_reply(text: str) -> dict:
    """Parse a model's JSON answer, tolerating code fences around it."""
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("{"):] if "{" in t else t
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"model reply is not JSON: {text[:120]!r}")
    return json.loads(t[start:end + 1])


# --------------------------------------------------------------------- Ollama

class OllamaClient:
    provider = "ollama"

    def __init__(self, model: str = DEFAULT_VISION_MODEL, host: str = DEFAULT_HOST, timeout: float = 600,
                 temperature: float = 0.0, seed: int = 7, num_ctx: int = 8192):
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout
        self.options = {"temperature": temperature, "seed": seed, "num_ctx": num_ctx}

    # -- discovery -------------------------------------------------------
    def _get(self, path: str) -> dict:
        try:
            with urllib.request.urlopen(self.host + path, timeout=5) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise ModelUnavailable(f"Ollama server not reachable at {self.host}: {e}") from e

    def installed_models(self) -> list[str]:
        return [m["name"] for m in self._get("/api/tags").get("models", [])]

    def is_available(self) -> bool:
        try:
            names = self.installed_models()
        except ModelUnavailable:
            return False
        want = self.model if ":" in self.model else self.model + ":latest"
        return want in names

    def server_version(self) -> str | None:
        try:
            return self._get("/api/version").get("version")
        except ModelUnavailable:
            return None

    # -- inference -------------------------------------------------------
    def chat(self, system: str, user: str, images: list[Path] | None = None, schema: dict | None = None,
             max_output_tokens: int = 700) -> ModelReply:
        msg = {"role": "user", "content": user}
        if images:
            msg["images"] = [base64.b64encode(Path(p).read_bytes()).decode("ascii") for p in images]
        body = {"model": self.model, "stream": False, "messages": [{"role": "system", "content": system}, msg],
                "options": dict(self.options, num_predict=max_output_tokens), "keep_alive": "30m"}
        if schema:
            body["format"] = schema          # Ollama structured outputs (JSON schema)
        req = urllib.request.Request(self.host + "/api/chat", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise ModelUnavailable(f"Ollama error {e.code}: {e.read()[:300]!r}") from e
        except (urllib.error.URLError, OSError) as e:
            raise ModelUnavailable(f"Ollama call failed: {e}") from e
        return ModelReply(text=data.get("message", {}).get("content", ""), provider=self.provider, model=self.model,
                          input_tokens=data.get("prompt_eval_count"), output_tokens=data.get("eval_count"),
                          seconds=round(time.perf_counter() - t0, 3), raw={k: data.get(k) for k in (
                              "total_duration", "load_duration", "prompt_eval_duration", "eval_duration")})


# ----------------------------------------------------------------------- Mock

class MockClient:
    """Deterministic stand-in for tests. NOT a model; its replies are labeled.

    ``responder(system, user, images, schema) -> dict`` produces the canned JSON.
    Token counts are reported as ``None`` (unknown) -- never invented.
    """

    provider = "mock"

    def __init__(self, responder: Callable[[str, str, list, dict | None], dict], model: str = "mock-model"):
        self.responder, self.model = responder, model
        self.calls: list[dict] = []

    def is_available(self) -> bool:
        return True

    def chat(self, system, user, images=None, schema=None, max_output_tokens=700) -> ModelReply:
        out = self.responder(system, user, list(images or []), schema)
        self.calls.append({"user": user, "images": [str(p) for p in images or []]})
        return ModelReply(json.dumps(out), "mock", self.model, None, None, 0.0, is_mock=True)


# --------------------------------------------------------------- usage ledger

@dataclass
class UsageRecord:
    purpose: str
    case_id: str | None
    provider: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    seconds: float
    cache_hit: bool
    is_mock: bool
    ok: bool = True
    note: str = ""
    cache_key: str | None = None          # which cached answer this call produced or reused
    origin_input_tokens: int | None = None   # for cache hits: tokens the answer cost when it was made
    origin_output_tokens: int | None = None
    origin_seconds: float | None = None


def usage_of(reply: "ModelReply") -> dict:
    """Measured cost of one reply, stored beside the cached answer."""
    return {"input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens, "seconds": reply.seconds}


class UsageLedger:
    """Collects usage records in memory and optionally appends them to JSONL."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else None
        self.records: list[UsageRecord] = []
        self._lock = threading.Lock()

    def add(self, rec: UsageRecord) -> None:
        with self._lock:
            self.records.append(rec)
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(asdict(rec)) + "\n")

    def record_reply(self, reply: ModelReply, purpose: str, case_id: str | None = None, ok: bool = True, note: str = "",
                     key: str | None = None):
        self.add(UsageRecord(purpose, case_id, reply.provider, reply.model, reply.input_tokens, reply.output_tokens,
                             reply.seconds, False, reply.is_mock, ok, note, key))

    def record_cache_hit(self, purpose: str, provider: str, model: str, case_id: str | None = None, is_mock=False,
                         key: str | None = None, origin: dict | None = None):
        o = origin or {}
        self.add(UsageRecord(purpose, case_id, provider, model, 0, 0, 0.0, True, is_mock, True, "", key,
                             o.get("input_tokens"), o.get("output_tokens"), o.get("seconds")))

    @classmethod
    def load(cls, path: Path) -> "UsageLedger":
        led = cls(None)
        if Path(path).exists():
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    led.records.append(UsageRecord(**json.loads(line)))
        return led

    def summary(self) -> dict:
        """Fresh calls of this run, plus answers reused from the cache.

        A reused answer was paid for when it was made (normally by the prefetch
        step of the same run). Its original measured tokens are counted once per
        unique answer, never once per reuse, and never if this run made it fresh.
        """
        per = {}
        fresh_keys = {r.cache_key for r in self.records if not r.cache_hit and r.cache_key}
        reused_seen = set()
        for r in self.records:
            k = (r.provider, r.model)
            s = per.setdefault(k, {"provider": r.provider, "model": r.model, "calls": 0, "cache_hits": 0,
                                   "failed_calls": 0, "input_tokens": 0, "output_tokens": 0,
                                   "calls_missing_token_counts": 0, "seconds": 0.0, "is_mock": r.is_mock,
                                   "by_purpose": {}, "reused_answers": 0, "reused_input_tokens": 0,
                                   "reused_output_tokens": 0, "reused_seconds": 0.0, "reused_missing_token_counts": 0,
                                   "reused_by_purpose": {}})
            s["is_mock"] = s["is_mock"] or r.is_mock
            if r.cache_hit:
                s["cache_hits"] += 1
                rk = r.cache_key or f"unkeyed:{len(reused_seen)}"
                if rk in fresh_keys or rk in reused_seen:
                    continue
                reused_seen.add(rk)
                s["reused_answers"] += 1
                s["reused_by_purpose"][r.purpose] = s["reused_by_purpose"].get(r.purpose, 0) + 1
                if r.origin_input_tokens is None or r.origin_output_tokens is None:
                    s["reused_missing_token_counts"] += 1
                s["reused_input_tokens"] += r.origin_input_tokens or 0
                s["reused_output_tokens"] += r.origin_output_tokens or 0
                s["reused_seconds"] = round(s["reused_seconds"] + (r.origin_seconds or 0.0), 3)
                continue
            s["calls"] += 1
            s["failed_calls"] += 0 if r.ok else 1
            s["seconds"] = round(s["seconds"] + r.seconds, 3)
            if r.input_tokens is None or r.output_tokens is None:
                s["calls_missing_token_counts"] += 1
            s["input_tokens"] += r.input_tokens or 0
            s["output_tokens"] += r.output_tokens or 0
            s["by_purpose"][r.purpose] = s["by_purpose"].get(r.purpose, 0) + 1
        return {"models": list(per.values()),
                "total_calls": sum(s["calls"] for s in per.values()),
                "total_input_tokens": sum(s["input_tokens"] for s in per.values()),
                "total_output_tokens": sum(s["output_tokens"] for s in per.values()),
                "reused_answers": sum(s["reused_answers"] for s in per.values()),
                "reused_input_tokens": sum(s["reused_input_tokens"] for s in per.values()),
                "reused_output_tokens": sum(s["reused_output_tokens"] for s in per.values()),
                "any_mock": any(s["is_mock"] for s in per.values())}
