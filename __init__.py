# ZW4RT HERMES MOD · powered by OMEG4MON
"""Hermes model-provider plugin: clean-slate portable Antigravity ACP (``agy-acp``)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from acp_client import ACPProcessPool
from agy_setup import check_agy
from model_catalog import DEFAULT_MODELS, probe_cli_models
from provider_adapter import AgyACPClient

PROVIDER_ID = "agy-acp"
_WARM_POOL = ACPProcessPool()


def _build_profile():
    from providers.base import ProviderProfile

    class AgyACPProfile(ProviderProfile):
        def get_model_context_length(self, model: str) -> int:
            return 1_000_000

        def create_client(self, **client_kwargs):
            return AgyACPClient(pool=_WARM_POOL, **client_kwargs)

        def _cred_signature(self) -> tuple[tuple[str, int], ...]:
            sig: list[tuple[str, int]] = []
            for raw in self.catalog_credential_files:
                p = Path(raw).expanduser()
                try:
                    sig.append((str(p), p.stat().st_mtime_ns))
                except OSError:
                    sig.append((str(p), -1))
            return tuple(sig)

        def invalidate_catalog_cache(self) -> None:
            self._cached_models = None
            self._cached_cred_sig = None
            self._cached_cmd = None

        def discover_models(self, **kwargs):
            cmd = str(kwargs.get("command") or os.environ.get("AGY_ACP_COMMAND") or "agy")
            force_refresh = bool(kwargs.get("force_refresh", False))
            sig = self._cred_signature()
            if (
                not force_refresh
                and getattr(self, "_cached_models", None)
                and getattr(self, "_cached_cred_sig", None) == sig
                and getattr(self, "_cached_cmd", None) == cmd
            ):
                return [{"id": s, "label": s} for s in self._cached_models]
            slugs = probe_cli_models(command=cmd)
            if slugs:
                self._cached_models = list(slugs)
                self._cached_cred_sig = sig
                self._cached_cmd = cmd
            return [{"id": s, "label": s} for s in slugs]

        def fetch_models(self, **kwargs):
            rows = self.discover_models(**kwargs)
            return [row["id"] for row in rows] if rows else None

        def setup_status(self, **kwargs):
            st = check_agy(command=str(kwargs.get("command") or os.environ.get("AGY_ACP_COMMAND") or "agy"))
            return {"ok": st.ok, "version": st.version, "models": st.models, "message": st.message}

        def build_api_kwargs_extras(self, **_):
            return {}, {}

    catalog = DEFAULT_MODELS
    profile = AgyACPProfile(
        name=PROVIDER_ID,
        display_name="Antigravity ACP (v3)",
        description="Portable Antigravity (agy) over ACP — wire-only tool dispatch, selective MCP permissions, session/load",
        api_mode="chat_completions",
        auth_type="external_process",
        supports_health_check=False,
        env_vars=(),
        base_url=f"acp://{PROVIDER_ID}",
        process_command="agy",
        process_args=("acp", "--stdio"),
        process_command_env_vars=("AGY_ACP_COMMAND",),
        process_args_env_var="AGY_ACP_ARGS",
        default_aux_model=catalog[0],
        fallback_models=catalog,
        catalog_credential_files=(
            "~/.gemini/antigravity-cli/settings.json",
            "~/.gemini/antigravity-cli/credential-user-scope",
            "~/.config/antigravity/credential-user-scope",
        ),
    )
    profile.picker_catalog = lambda force_refresh=False: profile.fetch_models(force_refresh=force_refresh) or list(profile.fallback_models)
    return profile


def register(ctx=None) -> None:
    """Register the ``agy-acp`` model provider with Hermes."""
    try:
        from providers import register_provider
    except Exception:
        return
    register_provider(_build_profile())


register()
