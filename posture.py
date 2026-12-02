# ZW4RT HERMES MOD · powered by OMEG4MON
"""Portable per-model system prompt (posture) loader with user override support."""
from __future__ import annotations

import fnmatch
import json
import os
from pathlib import Path
from typing import Mapping

_PLUGIN_DIR = Path(__file__).resolve().parent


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

    map_override = src.get("AGY_ACP_MODEL_PROMPTS")
    map_candidates = [
        Path(map_override).expanduser() if map_override else None,
        home / "agy-acp-model-prompts.json",
        bundled_dir / "models.json",
    ]

    filename = default_file
    for candidate in map_candidates:
        if candidate is None or not candidate.is_file():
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

    for base in (user_dir, bundled_dir):
        path = base / filename
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            limit = _max_chars(src)
            return text[:limit] if limit and len(text) > limit else text
    return ""


def model_directive(model: str, env: Mapping[str, str] | None = None) -> str:
    """Resolve session-start posture text for *model*."""
    return _resolve_prompt(model, env, default_file="default.md", default_key="default", rule_key="file")


def model_suffix(model: str, env: Mapping[str, str] | None = None) -> str:
    """Resolve per-turn end suffix text for *model*."""
    return _resolve_prompt(model, env, default_file="suffix.md", default_key="default_suffix", rule_key="suffix_file")
