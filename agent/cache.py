"""Content-addressed JSON cache for model work.

Keys are SHA-256 digests of everything that could change an answer: the media
bytes, the condition text, the model name, the prompt version and the frame
settings. Change any of them and the old entry is simply not found.

Writes are atomic (temp file + rename), so a crash or Ctrl+C never leaves a
half-written entry, and a rerun skips everything already done ("resumable").
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

DEFAULT_CACHE_DIR = Path(os.environ.get("CAMPAIGN_CACHE_DIR", Path(__file__).resolve().parents[1] / "cache"))


@lru_cache(maxsize=4096)
def _file_sha(path_str: str, size: int, mtime_ns: int) -> str:
    h = hashlib.sha256()
    with open(path_str, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_sha256(path: Path) -> str:
    st = Path(path).stat()
    return _file_sha(str(path), st.st_size, st.st_mtime_ns)


def make_key(*parts) -> str:
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class JsonCache:
    def __init__(self, root: Path = DEFAULT_CACHE_DIR, namespace: str = "default"):
        self.dir = Path(root) / namespace
        self.hits = 0
        self.misses = 0

    def _path(self, key: str) -> Path:
        return self.dir / key[:2] / f"{key}.json"

    def get(self, key: str):
        p = self._path(key)
        if p.exists():
            self.hits += 1
            return json.loads(p.read_text(encoding="utf-8"))
        self.misses += 1
        return None

    def put(self, key: str, value) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
        os.replace(tmp, p)

    def __contains__(self, key: str) -> bool:
        return self._path(key).exists()
