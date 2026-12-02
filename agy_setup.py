# ZW4RT HERMES MOD · powered by OMEG4MON
"""Portable pre-flight diagnostics for Antigravity CLI (``agy acp``)."""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass

from model_catalog import parse_agy_models_output


@dataclass
class PreflightStatus:
    ok: bool
    binary: str
    version: str
    acp_supported: bool
    models: list[str]
    message: str


def check_agy(command: str = "agy", timeout: float = 10.0) -> PreflightStatus:
    exe = shutil.which(command)
    if not exe:
        return PreflightStatus(
            ok=False,
            binary="",
            version="",
            acp_supported=False,
            models=[],
            message="Binary `agy` not found in PATH. Install Antigravity CLI (1.5.x+) and sign in with `agy`.",
        )
    try:
        ver_proc = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=timeout, check=False)
        version = (ver_proc.stdout or ver_proc.stderr or "").strip().splitlines()[0] if (ver_proc.stdout or ver_proc.stderr) else ""
    except OSError as exc:
        return PreflightStatus(False, exe, "", False, [], f"Failed to run `{exe} --version`: {exc}")

    try:
        acp_proc = subprocess.run([exe, "acp", "--help"], capture_output=True, text=True, timeout=timeout, check=False)
        acp_ok = acp_proc.returncode == 0
    except OSError:
        acp_ok = False

    if not acp_ok:
        return PreflightStatus(
            ok=False,
            binary=exe,
            version=version,
            acp_supported=False,
            models=[],
            message=f"`{exe}` ({version or 'unknown'}) does not support `acp`. Upgrade to Antigravity CLI 1.5.x+.",
        )

    try:
        mod_proc = subprocess.run([exe, "models"], capture_output=True, text=True, timeout=timeout, check=False)
        models = parse_agy_models_output(mod_proc.stdout) if mod_proc.returncode == 0 else []
    except OSError:
        models = []

    if not models:
        return PreflightStatus(
            ok=False,
            binary=exe,
            version=version,
            acp_supported=True,
            models=[],
            message=f"`{exe} models` returned no models. Run `agy` once to sign in.",
        )

    return PreflightStatus(True, exe, version, True, models, "OK")
