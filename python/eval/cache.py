from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


class VLMCache:
    def __init__(self, root: Path) -> None:
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)

    def key(self, *, model: str, system_prompt: str,
            frames: list[dict[str, Any]], additional_kwargs: dict) -> str:
        h = hashlib.sha256()
        h.update(model.encode())
        h.update(b"\0")
        h.update(system_prompt.encode())
        h.update(b"\0")
        h.update(json.dumps(additional_kwargs, sort_keys=True, default=str).encode())
        h.update(b"\0")
        for f in frames:
            seq = f.get("frame_seq", 0)
            offset = f.get("frame_offset_ms", 0)
            raw = f.get("frame_bytes", b"")
            if isinstance(raw, str):
                raw = raw.encode()
            inner = hashlib.sha256(raw).hexdigest()
            h.update(f"{seq}|{offset}|{inner}".encode())
            h.update(b"\0")
        return h.hexdigest()

    def _path_for(self, key: str) -> Path:
        sub = self._root / key[:2]
        sub.mkdir(parents=True, exist_ok=True)
        return sub / f"{key}.json"

    def get(self, key: str) -> list[dict] | None:
        p = self._path_for(key)
        if not p.exists():
            return None
        return json.loads(p.read_text())

    def put(self, key: str, value: list[dict]) -> None:
        p = self._path_for(key)
        with tempfile.NamedTemporaryFile("w", delete=False, dir=p.parent,
                                          encoding="utf-8") as tmp:
            json.dump(value, tmp, ensure_ascii=False)
            tmp_name = tmp.name
        os.replace(tmp_name, p)
