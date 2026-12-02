# ZW4RT HERMES MOD · powered by OMEG4MON
"""Portable per-model system prompt (posture) loader with user override support."""
from __future__ import annotations

import fnmatch
import json
import os
import threading
from pathlib import Path
from typing import Mapping

_PLUGIN_DIR = Path(__file__).resolve().parent
_POSTURE_CACHE_LOCK = threading.Lock()
_POSTURE_CACHE: dict[tuple[str, str, str, str, int], tuple[tuple[tuple[str, int], ...], str]] = {}
_POSTURE_CACHE_MAX = 64


def _hermes_home(env: Mapping[str, str] | None = None) -> Path:
    src = env if env is not None else os.environ
    raw = src.get("HERMES_HOME")
    if raw:
        return Path(raw).expanduser()
    try:
        from hermes_constants import get_hermes_home
        return Path(get_hermes_home())
    except Exception:
        return Path.home() / ".hermes"


def _max_chars(env: Mapping[str, str] | None = None) -> int:
    src = env if env is not None else os.environ
    try:
        return max(0, int(src.get("AGY_ACP_DIRECTIVE_MAX", "16000")))
    except ValueError:
        return 16000


def _stat_mtime(path: Path | None) -> int:
    if path is None:
        return -1
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return -1


def _resolve_prompt(
    model: str,
    env: Mapping[str, str] | None = None,
    *,
    default_file: str,
    default_key: str,
    rule_key: str,
) -> str:
    """Resolve prompt text for *model* from user override dir or bundled prompts."""
    src = env if env is not None else os.environ
    home = _hermes_home(src)
    user_dir = home / "agy-acp-prompts"
    bundled_dir = _PLUGIN_DIR / "prompts"
    limit = _max_chars(src)

    map_override = src.get("AGY_ACP_MODEL_PROMPTS")
    map_candidates = [
        Path(map_override).expanduser() if map_override else None,
        home / "agy-acp-model-prompts.json",
        bundled_dir / "models.json",
    ]
    cache_key = (model or "", str(home), str(map_override or ""), rule_key, limit)
    with _POSTURE_CACHE_LOCK:
        cached = _POSTURE_CACHE.get(cache_key)
        if cached is not None:
            watches, cached_text = cached
            if all(_stat_mtime(Path(p)) == mt for p, mt in watches):
                return cached_text

    watches: list[tuple[str, int]] = []
    filename = default_file
    for candidate in map_candidates:
        if candidate is None:
            continue
        mt = _stat_mtime(candidate)
        watches.append((str(candidate), mt))
        if mt < 0:
            continue
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            filename = str(data.get(default_key) or default_file)
            for rule in data.get("rules") or []:
                if not isinstance(rule, dict):
                    continue
                pattern = str(rule.get("match") or "")
                target = str(rule.get(rule_key) or "")
                if pattern and target and fnmatch.fnmatch(model or "", pattern):
                    filename = target
                    break
            break

    resolved = ""
    for base in (user_dir, bundled_dir):
        path = base / filename
        mt = _stat_mtime(path)
        watches.append((str(path), mt))
        if mt >= 0 and path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            resolved = text[:limit] if limit and len(text) > limit else text
            break

    with _POSTURE_CACHE_LOCK:
        _POSTURE_CACHE.pop(cache_key, None)
        if len(_POSTURE_CACHE) >= _POSTURE_CACHE_MAX:
            _POSTURE_CACHE.pop(next(iter(_POSTURE_CACHE)), None)
        _POSTURE_CACHE[cache_key] = (tuple(watches), resolved)
    return resolved


def model_directive(model: str, env: Mapping[str, str] | None = None) -> str:
    """Resolve session-start posture text for *model*."""
    return _resolve_prompt(model, env, default_file="default.md", default_key="default", rule_key="file")


def model_suffix(model: str, env: Mapping[str, str] | None = None) -> str:
    """Resolve per-turn end suffix text for *model*."""
    return _resolve_prompt(model, env, default_file="suffix.md", default_key="default_suffix", rule_key="suffix_file")
