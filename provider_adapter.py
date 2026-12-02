# ZW4RT HERMES MOD · powered by OMEG4MON
"""OpenAI-compatible provider adapter bridging Hermes ``AIAgent`` to ``ACPClient``."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

from acp_client import ACPClient, ACPProcessPool, SERVER_NAME
from model_catalog import session_picker_slugs, split_slug
from posture import _hermes_home, model_directive, model_suffix
from session_store import SessionRecord, SessionStore, hash_units

logger = logging.getLogger("agy_acp")

CONTINUE_MARKER = "[Continue: acknowledge receipt with 'OK' only.]"
DEFAULT_CHUNK_CHARS = 120_000


def _chunk_limit(env: Mapping[str, str]) -> int:
    try:
        return max(10_000, int(env.get("AGY_ACP_CHUNK_CHARS", str(DEFAULT_CHUNK_CHARS))))
    except ValueError:
        return DEFAULT_CHUNK_CHARS


def _split_chunks(text: str, limit: int) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + limit)
        if end < len(text):
            nl = text.rfind("\n", start, end)
            if nl > start + limit // 2:
                end = nl + 1
        chunks.append(text[start:end])
        start = end
    return chunks


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                kind = item.get("type")
                if kind == "text":
                    parts.append(str(item.get("text") or ""))
                elif kind in ("image_url", "input_image", "image"):
                    img = item.get("image_url")
                    url = img.get("url", "") if isinstance(img, dict) else str(img or item.get("url") or "")
                    label = "data-uri" if url.startswith("data:") else (url or "attached")
                    parts.append(f"[image: {label}]")
        return "\n".join(p for p in parts if p)
    return str(content or "")


def render_units(messages: list[dict[str, Any]]) -> list[str]:
    units: list[str] = []
    for msg in messages:
        role = str(msg.get("role") or "user").upper()
        body = _content_to_text(msg.get("content"))
        tool_calls = msg.get("tool_calls") or []
        if tool_calls and isinstance(tool_calls, list):
            tc_lines: list[str] = []
            for tc in tool_calls:
                if isinstance(tc, dict):
                    tc_id = tc.get("id", "")
                    fn = tc.get("function") or {}
                    fn_name = fn.get("name", "") if isinstance(fn, dict) else getattr(fn, "name", "")
                    fn_args = fn.get("arguments", "{}") if isinstance(fn, dict) else getattr(fn, "arguments", "{}")
                else:
                    tc_id = getattr(tc, "id", "")
                    fn = getattr(tc, "function", None)
                    fn_name = getattr(fn, "name", "") if fn is not None else ""
                    fn_args = getattr(fn, "arguments", "{}") if fn is not None else "{}"
                if tc_id or fn_name:
                    tc_lines.append(f"[tool_call id={tc_id} name={fn_name} args={fn_args}]")
            body = (body + "\n" + "\n".join(tc_lines)).strip()
        if role == "TOOL":
            cid = msg.get("tool_call_id") or ""
            units.append(f"[TOOL RESULT {cid}]\n{body}")
        else:
            units.append(f"[{role}]\n{body}")
    return units


def build_manifest(tools: Any, env: Mapping[str, str] | None = None) -> tuple[list[dict[str, Any]], set[str]]:
    from agent.acp_openai_bridge import tool_specs_from_openai_tools

    src = env if env is not None else os.environ
    try:
        desc_limit = max(0, int(src.get("AGY_ACP_TOOL_DESC_MAX", "1024")))
    except ValueError:
        desc_limit = 1024
    manifest: list[dict[str, Any]] = []
    names: set[str] = set()
    for spec in tool_specs_from_openai_tools(tools or []):
        name = str(spec.get("name") or "").strip()
        if not name or name in names:
            continue
        names.add(name)
        desc = str(spec.get("description") or "").strip()
        if desc_limit and len(desc) > desc_limit:
            desc = (desc[: desc_limit - 3] + "...") if desc_limit >= 4 else desc[:desc_limit]
        raw_schema = spec.get("parameters")
        schema = dict(raw_schema) if isinstance(raw_schema, dict) else {}
        schema.setdefault("type", "object")
        if schema.get("type") == "object" and not isinstance(schema.get("properties"), dict):
            schema["properties"] = {}
        manifest.append({
            "name": name,
            "description": desc,
            "inputSchema": schema,
        })
    return manifest, names


def _effective_tools(tools: Any, tool_choice: Any) -> Any:
    if isinstance(tool_choice, str) and tool_choice.strip().lower() == "none":
        return None
    return tools


def _tool_choice_hint(tool_choice: Any) -> str:
    if isinstance(tool_choice, str):
        val = tool_choice.strip().lower()
        if val == "required":
            return "[Tool choice: required — you must call at least one available tool.]"
        if val == "none":
            return "[Tool choice: none — do not call any tools.]"
        return ""
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            return f"[Tool choice: you must call the `{fn['name']}` tool.]"
        if tool_choice.get("name"):
            return f"[Tool choice: you must call the `{tool_choice['name']}` tool.]"
    return ""


def _resolve_timeout(timeout: Any, default: float = 300.0) -> float:
    if timeout is None:
        return default
    if isinstance(timeout, (int, float)):
        return float(timeout) if float(timeout) > 0 else default
    for attr in ("read", "connect", "write", "pool"):
        val = getattr(timeout, attr, None)
        if isinstance(val, (int, float)) and float(val) > 0:
            return float(val)
    return default


def _stream_data_chunk(
    model: str,
    *,
    content: str | None = None,
    reasoning: str | None = None,
    tool_calls: Any = None,
    finish_reason: str | None = None,
) -> SimpleNamespace:
    delta = SimpleNamespace(
        role="assistant",
        content=content,
        tool_calls=tool_calls,
        reasoning_content=reasoning,
        reasoning=reasoning,
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(index=0, delta=delta, finish_reason=finish_reason)],
        model=model,
        usage=None,
    )


_DATA_URI_RE = re.compile(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", re.DOTALL)


def _session_key(hashes: list[str], instance_id: str) -> str:
    if not hashes:
        return f"ephemeral-{instance_id}"
    if len(hashes) == 1:
        return f"conv-{hashes[0]}"
    digest = hashlib.sha256(f"{hashes[0]}:{hashes[1]}".encode("utf-8")).hexdigest()[:16]
    return f"conv-{digest}"


def _extract_images(messages: list[dict[str, Any]], start_idx: int) -> list[dict[str, str]]:
    images: list[dict[str, str]] = []
    for msg in messages[max(0, start_idx):]:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict) or item.get("type") not in ("image_url", "input_image", "image"):
                continue
            img = item.get("image_url")
            url = img.get("url", "") if isinstance(img, dict) else str(img or item.get("url") or "")
            m = _DATA_URI_RE.match(url.strip())
            if m:
                images.append({"mimeType": m.group(1), "data": "".join(m.group(2).split())})
    return images


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4) if text else 0


def _usage_namespace(
    prompt_chars: int,
    completion_chars: int,
    real_usage: dict[str, int] | None = None,
) -> SimpleNamespace:
    if real_usage:
        prompt_tok = int(real_usage.get("prompt_tokens", 0))
        comp_tok = int(real_usage.get("completion_tokens", 0))
        total_tok = int(real_usage.get("total_tokens", prompt_tok + comp_tok))
    else:
        prompt_tok = max(1, (prompt_chars + 3) // 4) if prompt_chars > 0 else 0
        comp_tok = max(1, (completion_chars + 3) // 4) if completion_chars > 0 else 0
        total_tok = prompt_tok + comp_tok
    return SimpleNamespace(
        prompt_tokens=prompt_tok,
        completion_tokens=comp_tok,
        total_tokens=total_tok,
    )


def _stream_usage_chunk(
    model: str,
    prompt_chars: int = 0,
    completion_chars: int = 0,
    real_usage: dict[str, int] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[],
        model=model,
        usage=_usage_namespace(prompt_chars, completion_chars, real_usage=real_usage),
    )


def _build_openai_tool_calls(calls: list[dict[str, Any]]) -> tuple[list[Any], int]:
    from agent.acp_openai_bridge import build_openai_tool_call

    built: list[Any] = []
    char_count = 0
    for call in calls:
        name = str(call["name"])
        call_args = json.dumps(call.get("arguments") or {}, ensure_ascii=False)
        char_count += len(name) + len(call_args)
        built.append(
            build_openai_tool_call(
                call_id=str(call.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                name=name,
                arguments=call_args,
            )
        )
    return built, char_count


class _ACPStreamResponse:
    """Live-streaming OpenAI-compatible response iterator with `.close()` cancellation."""

    def __init__(
        self,
        adapter: "AgyACPClient",
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: Any,
        tool_choice: Any = None,
        eff_timeout: float,
    ) -> None:
        self._adapter = adapter
        self._model = model
        self._messages = messages
        self._tools = _effective_tools(tools, tool_choice)
        self._tool_choice_none = isinstance(tool_choice, str) and tool_choice.strip().lower() == "none"
        self._tool_choice_hint = _tool_choice_hint(tool_choice)
        self._eff_timeout = eff_timeout
        self._closed = False
        self._cancel_event = threading.Event()
        self._active_gen: Any = None

    def close(self) -> None:
        self._closed = True
        self._cancel_event.set()
        gen = self._active_gen
        if gen is not None:
            try:
                gen.close()
            except ValueError:
                pass
            except Exception:
                pass

    def __iter__(self):
        return self._generate()

    def _generate(self):
        from agent.acp_openai_bridge import extract_tool_calls_from_text

        units = render_units(self._messages)
        hashes = hash_units(units)
        prompt_chars = sum(len(u) for u in units)
        completion_chars = 0
        session_key = _session_key(hashes, self._adapter._instance_id)
        out_model = self._model or self._adapter._current_model or self._adapter.placeholder_model

        with self._adapter._lock:
            if self._closed:
                return
            deadline = time.monotonic() + self._eff_timeout
            if self._model:
                self._adapter._current_model = str(self._model)
            self._adapter._apply_tools(self._tools)
            if self._closed:
                return
            self._adapter._ensure_session(deadline, session_key)
            if self._closed:
                return
            delta_text, start_idx = self._adapter._next_delta(units, hashes, deadline, session_key)
            if self._closed:
                return
            if self._model:
                self._adapter._select_model(str(self._model), deadline)
            if self._closed:
                return
            delta_images = _extract_images(self._messages, start_idx)
            chunks = _split_chunks(delta_text.strip() or "Continue.", _chunk_limit(self._adapter._env))
            suffix = model_suffix(self._adapter._current_model, self._adapter._env)
            tail_parts = [p for p in (self._tool_choice_hint, suffix) if p]
            tail_text = "\n\n".join(tail_parts)

            final_text = ""
            final_think = ""
            calls: list[dict[str, Any]] = []
            real_usage: dict[str, int] | None = None
            streamed_any = False

            try:
                for idx, chunk in enumerate(chunks):
                    if self._closed:
                        return
                    is_last = idx == len(chunks) - 1
                    if not is_last:
                        payload = f"{chunk}\n\n{CONTINUE_MARKER}"
                    elif tail_text:
                        payload = f"{chunk}\n\n{tail_text}"
                    else:
                        payload = chunk

                    gen = self._adapter._acp.prompt_stream(
                        self._adapter._session_id,
                        payload,
                        deadline,
                        cancel_on_tool=True,
                        images=delta_images if is_last else None,
                        cancel_event=self._cancel_event,
                    )
                    self._active_gen = gen
                    try:
                        for ev_kind, *rest in gen:
                            if self._closed:
                                return
                            if ev_kind == "thought" and is_last:
                                streamed_any = True
                                completion_chars += len(rest[0])
                                yield _stream_data_chunk(out_model, reasoning=rest[0])
                            elif ev_kind == "text" and is_last:
                                streamed_any = True
                                completion_chars += len(rest[0])
                                yield _stream_data_chunk(out_model, content=rest[0])
                            elif ev_kind == "done":
                                if is_last or rest[2]:
                                    final_text, final_think, calls = rest[0], rest[1], rest[2]
                                    real_usage = self._adapter._acp.last_usage
                    except Exception:
                        if idx > 0 and self._adapter._session_id:
                            self._adapter._acp.close_session(self._adapter._session_id, timeout=0.5)
                            self._adapter._session_id = ""
                            self._adapter._clear_applied_model()
                            self._adapter._sent_hashes = []
                            self._adapter._store.delete(session_key)
                        raise
                    finally:
                        self._active_gen = None
                        gen.close()
                    if self._closed:
                        return
                    if calls:
                        break

                self._adapter._sent_hashes = hashes
                if not self._tool_choice_none:
                    self._adapter._store.save(
                        session_key,
                        SessionRecord(self._adapter._session_id, self._adapter._toolset_fp, hashes),
                    )
            finally:
                self._active_gen = None

        if calls:
            built_calls, tc_chars = _build_openai_tool_calls(calls)
            tc_delta = [
                SimpleNamespace(
                    index=i,
                    id=tc.id,
                    type=tc.type,
                    function=SimpleNamespace(name=tc.function.name, arguments=tc.function.arguments),
                )
                for i, tc in enumerate(built_calls)
            ]
            yield _stream_data_chunk(out_model, tool_calls=tc_delta, finish_reason="tool_calls")
            yield _stream_usage_chunk(out_model, prompt_chars, completion_chars + tc_chars, real_usage=real_usage)
            return

        parsed_calls, cleaned_text = ([], final_text) if self._tool_choice_none else extract_tool_calls_from_text(final_text)
        if parsed_calls:
            tc_deltas = [
                SimpleNamespace(
                    index=i, id=getattr(tc, "id", None), type=getattr(tc, "type", "function"),
                    function=SimpleNamespace(
                        name=getattr(tc.function, "name", None),
                        arguments=getattr(tc.function, "arguments", None),
                    ),
                )
                for i, tc in enumerate(parsed_calls)
            ]
            yield _stream_data_chunk(
                out_model,
                content=None if streamed_any else (cleaned_text or None),
                reasoning=None if streamed_any else (final_think or None),
                tool_calls=tc_deltas,
                finish_reason="tool_calls",
            )
            yield _stream_usage_chunk(
                out_model,
                prompt_chars,
                completion_chars if streamed_any else (len(final_text) + len(final_think)),
                real_usage=real_usage,
            )
            return

        if not streamed_any:
            yield _stream_data_chunk(
                out_model, content=final_text or None, reasoning=final_think or None, finish_reason="stop",
            )
            yield _stream_usage_chunk(out_model, prompt_chars, len(final_text) + len(final_think), real_usage=real_usage)
            return

        yield _stream_data_chunk(out_model, finish_reason="stop")
        yield _stream_usage_chunk(out_model, prompt_chars, completion_chars, real_usage=real_usage)


def _cleanup_client(
    acp: ACPClient,
    manifest_path: Path,
    session_ref: list[str],
    pool: ACPProcessPool | None = None,
) -> None:
    try:
        sid = session_ref[0]
        closed_ok = True
        if sid:
            session_ref[0] = ""
            closed_ok = acp.close_session(sid, timeout=0.5)
        if closed_ok and pool is not None and acp.is_running():
            pool.release(acp)
        else:
            acp.close()
    finally:
        try:
            manifest_path.unlink(missing_ok=True)
        except OSError:
            pass


class AgyACPClient:
    """OpenAI ``client.chat.completions.create`` adapter backed by ``ACPClient``."""

    placeholder_model = "gemini-4-hydrogen-medium"

    def __init__(
        self,
        env: Mapping[str, str] | None = None,
        *,
        store: SessionStore | None = None,
        pool: ACPProcessPool | None = None,
        **_ignored: Any,
    ) -> None:
        self.api_key = str(_ignored.get("api_key") or "external-process")
        self.base_url = str(_ignored.get("base_url") or "acp://agy-acp")
        self._env = dict(env) if env is not None else dict(os.environ)
        self._instance_id = uuid.uuid4().hex[:10]
        self._lock = threading.Lock()
        self._pool = pool
        self._acp = pool.acquire(self._env, label="agy-acp") if pool is not None else ACPClient(self._env, label="agy-acp")
        self._store = store or SessionStore.default(self._env)
        self._session_ref: list[str] = [""]
        self._session_info: dict[str, Any] = {}
        self._acp_gen = 0
        self._applied_model = ""
        self._applied_family = ""
        self._applied_level = ""
        self._current_model = self.placeholder_model
        self._toolset_fp = ""
        self._tool_names: set[str] = set()
        self._sent_hashes: list[str] = []
        self._models: list[str] = []
        self._finalizer = weakref.finalize(
            self, _cleanup_client, self._acp, self._manifest_path(), self._session_ref, self._pool
        )
        self._sweep_stale_manifests()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat_completion))

    @property
    def _session_id(self) -> str:
        return self._session_ref[0]

    @_session_id.setter
    def _session_id(self, value: str) -> None:
        self._session_ref[0] = value

    def __enter__(self) -> "AgyACPClient":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _cache_dir(self) -> Path:
        root = _hermes_home(self._env) / "cache" / "agy-acp"
        (root / "workspace").mkdir(parents=True, exist_ok=True)
        return root

    def _sweep_stale_manifests(self, max_age_s: float = 86400.0) -> None:
        cutoff = time.time() - max_age_s
        try:
            for p in self._cache_dir().glob("manifest-*.json"):
                if p.name == f"manifest-{self._instance_id}.json":
                    continue
                try:
                    if p.stat().st_mtime < cutoff:
                        p.unlink(missing_ok=True)
                except OSError:
                    pass
        except OSError:
            pass

    def _manifest_path(self) -> Path:
        return self._cache_dir() / f"manifest-{self._instance_id}.json"

    def _mcp_servers(self) -> list[dict[str, Any]]:
        mpath = self._manifest_path()
        if not self._tool_names or not mpath.is_file():
            return []
        bridge = Path(__file__).resolve().with_name("mcp_bridge.py")
        return [{"name": SERVER_NAME, "command": sys.executable, "args": [str(bridge), str(mpath)]}]

    def _clear_applied_model(self) -> None:
        self._applied_model = ""
        self._applied_family = ""
        self._applied_level = ""

    def _apply_tools(self, tools: Any) -> None:
        manifest, names = build_manifest(tools, env=self._env)
        fp = hashlib.sha256(json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
        mpath = self._manifest_path()
        if fp == self._toolset_fp and mpath.is_file():
            return
        tmp_path = mpath.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, mpath)
        self._tool_names = names
        self._toolset_fp = fp
        if self._session_id:
            self._acp.close_session(self._session_id, timeout=1.0)
            self._session_id = ""
            self._clear_applied_model()
            self._sent_hashes = []

    def _ensure_session(self, deadline: float, session_key: str) -> None:
        self._acp.start(deadline)
        if self._session_id and self._acp.generation == self._acp_gen:
            return
        if self._acp.generation != self._acp_gen:
            self._session_id = ""
            self._clear_applied_model()
        cwd = self._cache_dir() / "workspace"
        mcp = self._mcp_servers()

        if self._acp.supports_load():
            saved = self._store.load(session_key)
            if saved and saved.toolset_fp == self._toolset_fp and saved.session_id:
                try:
                    info = self._acp.load_session(
                        session_id=saved.session_id,
                        cwd=cwd,
                        mcp_servers=mcp,
                        deadline=min(deadline, time.monotonic() + 30.0),
                    )
                    self._session_id = saved.session_id
                    self._session_info = info or {}
                    self._acp_gen = self._acp.generation
                    self._clear_applied_model()
                    self._sent_hashes = list(saved.sent_hashes)
                    self._models = session_picker_slugs(self._session_info) or self._models
                    return
                except Exception as exc:
                    logger.debug("agy-acp: session/load failed (%s); creating new session", exc)

        posture = model_directive(self._current_model, self._env)
        try:
            session = self._acp.new_session(
                cwd=cwd,
                mcp_servers=mcp,
                system_append=posture,
                deadline=min(deadline, time.monotonic() + 30.0),
            )
        except Exception:
            if self._acp.is_running():
                raise
            self._acp.start(deadline)
            session = self._acp.new_session(
                cwd=cwd,
                mcp_servers=mcp,
                system_append=posture,
                deadline=min(deadline, time.monotonic() + 30.0),
            )
        sid = str(session.get("sessionId") or "").strip()
        if not sid:
            raise RuntimeError("agy-acp did not return a sessionId")
        self._session_id = sid
        self._session_info = session
        self._acp_gen = self._acp.generation
        self._clear_applied_model()
        self._sent_hashes = []
        self._models = session_picker_slugs(session)

    def _select_model(self, model: str, deadline: float) -> None:
        requested = str(model or "").strip()
        if not requested or requested == self._applied_model:
            return
        if requested == self.placeholder_model and not self._session_info:
            return
        choices: dict[str, list[str]] = {}
        for entry in self._session_info.get("configOptions") or []:
            if isinstance(entry, dict) and entry.get("id"):
                choices[str(entry["id"])] = [str(o.get("value") or "") for o in (entry.get("options") or []) if isinstance(o, dict)]
        if not choices:
            if requested in self._models:
                self._acp.set_model(self._session_id, requested, deadline)
                self._applied_model = requested
            return
        family, level = split_slug(requested)
        families = choices.get("model") or []
        if not families:
            if requested in self._models:
                self._acp.set_model(self._session_id, requested, deadline)
                self._applied_model = requested
                return
        elif requested in families:
            family, level = requested, ""
        elif family not in families:
            return
        if family and family in families and family != self._applied_family:
            self._acp.set_config_option(self._session_id, "model", family, deadline)
            self._applied_family = family
        if level and level in (choices.get("thought_level") or []) and level != self._applied_level:
            self._acp.set_config_option(self._session_id, "thought_level", level, deadline)
            self._applied_level = level
        self._applied_model = requested

    def _next_delta(self, units: list[str], hashes: list[str], deadline: float, session_key: str) -> tuple[str, int]:
        n = len(self._sent_hashes)
        if self._session_id and n <= len(hashes) and hashes[:n] == self._sent_hashes:
            return "\n\n".join(units[n:]), n
        if self._session_id:
            self._acp.close_session(self._session_id, timeout=1.0)
            self._session_id = ""
            self._clear_applied_model()
            self._sent_hashes = []
            self._store.delete(session_key)
            self._ensure_session(deadline, session_key)
            if self._current_model:
                self._select_model(self._current_model, deadline)
        return "\n\n".join(units), 0

    def _tool_completion(
        self,
        calls: list[dict[str, Any]],
        reasoning: str,
        model: str,
        stream: bool,
        prompt_chars: int = 0,
        real_usage: dict[str, int] | None = None,
        content: str | None = None,
    ) -> Any:
        from agent.acp_openai_bridge import completion_to_stream_chunks

        built_calls, tc_chars = _build_openai_tool_calls(calls)
        message = SimpleNamespace(
            content=content or None,
            tool_calls=built_calls,
            reasoning=reasoning or None,
            reasoning_content=reasoning or None,
            reasoning_details=None,
        )
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
            usage=_usage_namespace(prompt_chars, len(content or "") + len(reasoning) + tc_chars, real_usage=real_usage),
            model=model or self.placeholder_model,
        )
        return completion_to_stream_chunks(completion) if stream else completion

    def _create_chat_completion(
        self,
        *,
        model: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        timeout: float | None = None,
        tools: Any = None,
        tool_choice: Any = None,
        stream: bool = False,
        **_ignored: Any,
    ) -> Any:
        from agent.acp_openai_bridge import completion_to_stream_chunks, extract_tool_calls_from_text

        msgs = [m for m in (messages or []) if isinstance(m, dict)]
        eff_timeout = _resolve_timeout(timeout)
        if stream:
            return _ACPStreamResponse(
                self,
                model=str(model or self._current_model or self.placeholder_model),
                messages=msgs,
                tools=tools,
                tool_choice=tool_choice,
                eff_timeout=eff_timeout,
            )
        units = render_units(msgs)
        hashes = hash_units(units)
        prompt_chars = sum(len(u) for u in units)
        session_key = _session_key(hashes, self._instance_id)
        eff_tools = _effective_tools(tools, tool_choice)
        tool_choice_none = isinstance(tool_choice, str) and tool_choice.strip().lower() == "none"
        choice_hint = _tool_choice_hint(tool_choice)

        with self._lock:
            deadline = time.monotonic() + eff_timeout
            if model:
                self._current_model = str(model)
            self._apply_tools(eff_tools)
            self._ensure_session(deadline, session_key)
            delta, start_idx = self._next_delta(units, hashes, deadline, session_key)
            if model:
                self._select_model(str(model), deadline)
            delta_images = _extract_images(msgs, start_idx)

            chunks = _split_chunks(delta.strip() or "Continue.", _chunk_limit(self._env))
            suffix = model_suffix(self._current_model, self._env)
            tail_parts = [p for p in (choice_hint, suffix) if p]
            tail_text = "\n\n".join(tail_parts)
            text_parts: list[str] = []
            think_parts: list[str] = []
            calls: list[dict[str, Any]] = []
            real_usage: dict[str, int] | None = None
            for idx, chunk in enumerate(chunks):
                is_last = idx == len(chunks) - 1
                if not is_last:
                    payload = f"{chunk}\n\n{CONTINUE_MARKER}"
                elif tail_text:
                    payload = f"{chunk}\n\n{tail_text}"
                else:
                    payload = chunk
                try:
                    body, think, found = self._acp.prompt(
                        self._session_id,
                        payload,
                        deadline,
                        cancel_on_tool=True,
                        images=delta_images if is_last else None,
                    )
                except Exception:
                    if idx > 0 and self._session_id:
                        self._acp.close_session(self._session_id, timeout=0.5)
                        self._session_id = ""
                        self._clear_applied_model()
                        self._sent_hashes = []
                        self._store.delete(session_key)
                    raise
                if is_last or found:
                    text_parts.append(body)
                    think_parts.append(think)
                    calls = found
                    real_usage = self._acp.last_usage
                    if found:
                        break

            self._sent_hashes = hashes
            if not tool_choice_none:
                self._store.save(session_key, SessionRecord(self._session_id, self._toolset_fp, hashes))

        text = "".join(text_parts).strip()
        reasoning = "".join(think_parts).strip()
        if calls:
            return self._tool_completion(
                calls,
                reasoning,
                model or self._current_model,
                stream,
                prompt_chars=prompt_chars,
                real_usage=real_usage,
                content=text or None,
            )

        parsed_calls, cleaned_text = ([], text) if tool_choice_none else extract_tool_calls_from_text(text)
        if parsed_calls:
            message = SimpleNamespace(
                content=cleaned_text or None,
                tool_calls=parsed_calls,
                reasoning=reasoning or None,
                reasoning_content=reasoning or None,
                reasoning_details=None,
            )
            completion = SimpleNamespace(
                choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
                usage=_usage_namespace(prompt_chars, len(text) + len(reasoning), real_usage=real_usage),
                model=model or self._current_model,
            )
            return completion_to_stream_chunks(completion) if stream else completion

        message = SimpleNamespace(
            content=text,
            tool_calls=None,
            reasoning=reasoning or None,
            reasoning_content=reasoning or None,
            reasoning_details=None,
        )
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=_usage_namespace(prompt_chars, len(text) + len(reasoning), real_usage=real_usage),
            model=model or self._current_model,
        )
        return completion_to_stream_chunks(completion) if stream else completion

    def close(self) -> None:
        self._finalizer()
