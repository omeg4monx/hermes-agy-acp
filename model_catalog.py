# ZW4RT HERMES MOD · powered by OMEG4MON
"""Model slug geometry and ACP catalog extraction for Antigravity (agy)."""
from __future__ import annotations

import shutil
import subprocess
from typing import Iterable

EFFORT_LEVELS = ("low", "medium", "high", "xhigh")
_EFFORT_SUFFIXES = tuple(f"-{lvl}" for lvl in EFFORT_LEVELS)
DEFAULT_MODELS = (
    "gemini-4-hydrogen-medium",
    "gemini-4-hydrogen-high",
    "gemini-4-hydrogen-xhigh",
    "gemini-4-hydrogen-low",
)


def split_slug(slug: str) -> tuple[str, str]:
    """Split ``gemini-4-hydrogen-high`` -> ``('gemini-4-hydrogen', 'high')``."""
    raw = str(slug or "").strip()
    for suffix, level in zip(_EFFORT_SUFFIXES, EFFORT_LEVELS):
        if raw.endswith(suffix):
            return raw[: -len(suffix)], level
    return raw, ""


def session_picker_slugs(session: dict) -> list[str]:
    """Extract real selectable model slugs from ACP ``session/new`` or ``session/load``."""
    models_block = session.get("models") or {}
    available = models_block.get("availableModels") or []
    slugs: list[str] = []
    for entry in available:
        if isinstance(entry, dict):
            mid = str(entry.get("modelId") or entry.get("id") or "").strip()
        else:
            mid = str(entry or "").strip()
        if mid and mid not in slugs:
            slugs.append(mid)
    if slugs:
        return slugs

    # Fallback: expand configOptions(model x thought_level) if availableModels is absent.
    families: list[str] = []
    levels: list[str] = []
    for opt in session.get("configOptions") or []:
        if not isinstance(opt, dict):
            continue
        oid = str(opt.get("id") or "").strip()
        vals = [str(o.get("value") or "").strip() for o in (opt.get("options") or []) if isinstance(o, dict)]
        vals = [v for v in vals if v]
        if oid == "model":
            families = vals
        elif oid == "thought_level":
            levels = vals
    if not families:
        return []
    if not levels:
        return families
    return [f"{fam}-{lvl}" for fam in families for lvl in levels]


def parse_agy_models_output(text: str) -> list[str]:
    """Parse ``agy models`` CLI output safely, ignoring headers/separators."""
    slugs: list[str] = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith(("-", "=", "#")):
            continue
        token = line.split()[0].strip()
        if token.lower() in ("model", "id", "name", "slug"):
            continue
        if token not in slugs:
            slugs.append(token)
    return slugs


def probe_cli_models(command: str = "agy", timeout: float = 10.0) -> list[str]:
    """Run ``agy models`` safely if installed."""
    exe = shutil.which(command) or command
    try:
        proc = subprocess.run(
            [exe, "models"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    return parse_agy_models_output(proc.stdout)
