# ZW4RT HERMES MOD · powered by OMEG4MON
"""Portable pre-flight diagnostics for Antigravity CLI (``agy acp``)."""
from __future__ import annotations

import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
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


def _run_probe(args: list[str], timeout: float) -> subprocess.CompletedProcess[str] | OSError | subprocess.SubprocessError:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return exc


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

    with ThreadPoolExecutor(max_workers=3) as pool:
        f_ver = pool.submit(_run_probe, [exe, "--version"], timeout)
        f_acp = pool.submit(_run_probe, [exe, "acp", "--help"], timeout)
        f_mod = pool.submit(_run_probe, [exe, "models"], timeout)
        ver_res = f_ver.result()
        acp_res = f_acp.result()
        mod_res = f_mod.result()

    if isinstance(ver_res, Exception):
        return PreflightStatus(False, exe, "", False, [], f"Failed to run `{exe} --version`: {ver_res}")
    raw_ver = (ver_res.stdout or ver_res.stderr or "").strip()
    version = raw_ver.splitlines()[0] if raw_ver else ""

    acp_ok = not isinstance(acp_res, Exception) and acp_res.returncode == 0
    if not acp_ok:
        return PreflightStatus(
            ok=False,
            binary=exe,
            version=version,
            acp_supported=False,
            models=[],
            message=f"`{exe}` ({version or 'unknown'}) does not support `acp`. Upgrade to Antigravity CLI 1.5.x+.",
        )

    models = parse_agy_models_output(mod_res.stdout) if (not isinstance(mod_res, Exception) and mod_res.returncode == 0) else []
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
