# ZW4RT HERMES MOD · powered by OMEG4MON
"""Portable on-disk session ledger for ACP ``session/load`` continuity."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator, Mapping

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

MAX_RECORDS = 32
_STORE_LOCK = threading.Lock()


@dataclass
class SessionRecord:
    session_id: str = ""
    toolset_fp: str = ""
    sent_hashes: list[str] = field(default_factory=list)


def hash_units(units: list[str]) -> list[str]:
    return [hashlib.sha256(u.encode("utf-8")).hexdigest()[:16] for u in units]


class SessionStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    @classmethod
    def default(cls, env: Mapping[str, str] | None = None) -> "SessionStore":
        src = env if env is not None else os.environ
        if src.get("HERMES_HOME"):
            home = Path(src["HERMES_HOME"]).expanduser()
        else:
            try:
                from hermes_constants import get_hermes_home
                home = Path(get_hermes_home())
            except Exception:
                home = Path.home() / ".hermes"
        return cls(home / "cache" / "agy-acp" / "sessions.json")

    def _read_all(self) -> dict[str, dict]:
        if not self.path.is_file():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write_all(self, data: dict[str, dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=self.path.parent, prefix=".sessions.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, separators=(",", ":"))
            os.replace(tmp_name, self.path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with _STORE_LOCK:
            if fcntl is None:
                yield
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self.path.with_suffix(".lock")
            with open(lock_path, "a+", encoding="utf-8") as lock_fh:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def load(self, key: str) -> SessionRecord | None:
        with self._locked():
            raw = self._read_all().get(key)
        if not isinstance(raw, dict):
            return None
        sid = str(raw.get("session_id") or "").strip()
        if not sid:
            return None
        return SessionRecord(
            session_id=sid,
            toolset_fp=str(raw.get("toolset_fp") or ""),
            sent_hashes=[str(h) for h in (raw.get("sent_hashes") or [])],
        )

    def save(self, key: str, record: SessionRecord) -> None:
        with self._locked():
            data = self._read_all()
            data.pop(key, None)
            data[key] = asdict(record)
            while len(data) > MAX_RECORDS:
                oldest = next(iter(data))
                data.pop(oldest, None)
            self._write_all(data)

    def delete(self, key: str) -> None:
        with self._locked():
            data = self._read_all()
            if key in data:
                data.pop(key, None)
                self._write_all(data)
