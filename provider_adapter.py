# ZW4RT HERMES MOD · powered by OMEG4MON
"""OpenAI-compatible provider adapter bridging Hermes ``AIAgent`` to ``ACPClient``."""
from __future__ import annotations

import json
import logging
import os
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
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                tc_lines.append(f"[tool_call id={tc.get('id', '')} name={fn.get('name', '')} args={fn.get('arguments', '{}')}]")
            body = (body + "\n" + "\n".join(tc_lines)).strip()
        if role == "TOOL":
            cid = msg.get("tool_call_id") or ""
            units.append(f"[TOOL RESULT {cid}]\n{body}")
        else:
            units.append(f"[{role}]\n{body}")
    return units


def build_manifest(tools: Any) -> tuple[list[dict[str, Any]], set[str]]:
    from agent.acp_openai_bridge import tool_specs_from_openai_tools

    try:
        desc_limit = max(0, int(os.environ.get("AGY_ACP_TOOL_DESC_MAX", "1024")))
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
            desc = desc[: desc_limit - 3] + "..."
        manifest.append({
            "name": name,
            "description": desc,
            "inputSchema": spec.get("parameters") or {"type": "object", "properties": {}},
        })
    return manifest, names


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


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4) if text else 0


def _usage_namespace(prompt_chars: int, completion_chars: int) -> SimpleNamespace:
    prompt_tok = max(1, (prompt_chars + 3) // 4) if prompt_chars > 0 else 0
    comp_tok = max(1, (completion_chars + 3) // 4) if completion_chars > 0 else 0
    return SimpleNamespace(
        prompt_tokens=prompt_tok,
        completion_tokens=comp_tok,
        total_tokens=prompt_tok + comp_tok,
    )


def _stream_usage_chunk(model: str, prompt_chars: int = 0, completion_chars: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[],
        model=model,
        usage=_usage_namespace(prompt_chars, completion_chars),
    )


class _ACPStreamResponse:
    """Live-streaming OpenAI-compatible response iterator with `.close()` cancellation."""

    def __init__(self, adapter: "AgyACPClient", *, model: str, messages: list[dict[str, Any]], tools: Any, eff_timeout: float) -> None:
        self._adapter = adapter
        self._model = model
        self._messages = messages
        self._tools = tools
        self._eff_timeout = eff_timeout
        self._closed = False
        self._active_gen: Any = None

    def close(self) -> None:
        self._closed = True
        gen = self._active_gen
        if gen is not None:
            try:
                gen.close()
            except Exception:
                pass

    def __iter__(self):
        return self._generate()

    def _generate(self):
        from agent.acp_openai_bridge import build_openai_tool_call, extract_tool_calls_from_text

        units = render_units(self._messages)
        hashes = hash_units(units)
        prompt_chars = sum(len(u) for u in units)
        completion_chars = 0
        session_key = f"conv-{hashes[0]}" if hashes else f"ephemeral-{self._adapter._instance_id}"
        out_model = self._model or self._adapter._current_model or self._adapter.placeholder_model

        with self._adapter._lock:
            if self._closed:
                return
            deadline = time.monotonic() + self._eff_timeout
            if self._model:
                self._adapter._current_model = str(self._model)
            self._adapter._apply_tools(self._tools)
            self._adapter._ensure_session(deadline, session_key)
            if self._model:
                self._adapter._select_model(str(self._model), deadline)

            delta_text = self._adapter._next_delta(units, hashes, deadline, session_key)
            chunks = _split_chunks(delta_text.strip() or "Continue.", _chunk_limit(self._adapter._env))
            suffix = model_suffix(self._adapter._current_model, self._adapter._env)

            final_text = ""
            final_think = ""
            call: dict[str, Any] | None = None
            streamed_any = False

            try:
                for idx, chunk in enumerate(chunks):
                    if self._closed:
                        return
                    is_last = idx == len(chunks) - 1
                    if not is_last:
                        payload = f"{chunk}\n\n{CONTINUE_MARKER}"
                    elif suffix:
                        payload = f"{chunk}\n\n{suffix}"
                    else:
                        payload = chunk

                    gen = self._adapter._acp.prompt_stream(
                        self._adapter._session_id, payload, deadline, cancel_on_tool=is_last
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
                            elif ev_kind == "done" and is_last:
                                final_text, final_think, call = rest[0], rest[1], rest[2]
                    finally:
                        self._active_gen = None
                        gen.close()

                self._adapter._sent_hashes = hashes
                self._adapter._store.save(
                    session_key,
                    SessionRecord(self._adapter._session_id, self._adapter._toolset_fp, hashes),
                )
            finally:
                self._active_gen = None

        if call:
            call_args = json.dumps(call.get("arguments") or {}, ensure_ascii=False)
            tc = build_openai_tool_call(
                call_id=str(call.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                name=str(call["name"]),
                arguments=call_args,
            )
            tc_delta = [SimpleNamespace(
                index=0, id=tc.id, type=tc.type,
                function=SimpleNamespace(name=tc.function.name, arguments=tc.function.arguments),
            )]
            yield _stream_data_chunk(out_model, tool_calls=tc_delta, finish_reason="tool_calls")
            yield _stream_usage_chunk(out_model, prompt_chars, completion_chars + len(str(call["name"])) + len(call_args))
            return

        if not streamed_any:
            parsed_calls, cleaned_text = extract_tool_calls_from_text(final_text)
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
                    out_model, content=cleaned_text or None, reasoning=final_think or None,
                    tool_calls=tc_deltas, finish_reason="tool_calls",
                )
                yield _stream_usage_chunk(out_model, prompt_chars, len(final_text) + len(final_think))
                return
            yield _stream_data_chunk(
                out_model, content=final_text or None, reasoning=final_think or None, finish_reason="stop",
            )
            yield _stream_usage_chunk(out_model, prompt_chars, len(final_text) + len(final_think))
            return

        yield _stream_data_chunk(out_model, finish_reason="stop")
        yield _stream_usage_chunk(out_model, prompt_chars, completion_chars)


def _cleanup_client(acp: ACPClient, manifest_path: Path, pool: ACPProcessPool | None = None) -> None:
    try:
        if pool is not None and acp.is_running():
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
        self._session_id = ""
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
        self._finalizer = weakref.finalize(self, _cleanup_client, self._acp, self._manifest_path(), self._pool)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat_completion))

    def __enter__(self) -> "AgyACPClient":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _cache_dir(self) -> Path:
        root = _hermes_home(self._env) / "cache" / "agy-acp"
        (root / "workspace").mkdir(parents=True, exist_ok=True)
        return root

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
        manifest, names = build_manifest(tools)
        fp = f"{len(manifest)}:{','.join(sorted(names))}"
        if fp == self._toolset_fp and self._manifest_path().is_file():
            return
        self._manifest_path().write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        self._tool_names = names
        self._toolset_fp = fp
        if self._session_id:
            self._acp.close_session(self._session_id)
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
                    info = self._acp.load_session(session_id=saved.session_id, cwd=cwd, mcp_servers=mcp)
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
        session = self._acp.new_session(cwd=cwd, mcp_servers=mcp, system_append=posture)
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
        if requested in families:
            family, level = requested, ""
        elif family not in families and families:
            return
        if family and family != self._applied_family:
            self._acp.set_config_option(self._session_id, "model", family, deadline)
            self._applied_family = family
        if level and level in (choices.get("thought_level") or []) and level != self._applied_level:
            self._acp.set_config_option(self._session_id, "thought_level", level, deadline)
            self._applied_level = level
        self._applied_model = requested

    def _next_delta(self, units: list[str], hashes: list[str], deadline: float, session_key: str) -> str:
        n = len(self._sent_hashes)
        if self._session_id and n <= len(hashes) and hashes[:n] == self._sent_hashes:
            return "\n\n".join(units[n:])
        if self._session_id:
            self._acp.close_session(self._session_id)
            self._session_id = ""
            self._clear_applied_model()
            self._sent_hashes = []
            self._store.delete(session_key)
            self._ensure_session(deadline, session_key)
        return "\n\n".join(units)

    def _tool_completion(self, call: dict[str, Any], reasoning: str, model: str, stream: bool, prompt_chars: int = 0) -> Any:
        from agent.acp_openai_bridge import build_openai_tool_call, completion_to_stream_chunks

        call_args = json.dumps(call.get("arguments") or {}, ensure_ascii=False)
        tc = build_openai_tool_call(
            call_id=str(call.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
            name=str(call["name"]),
            arguments=call_args,
        )
        message = SimpleNamespace(
            content=None,
            tool_calls=[tc],
            reasoning=reasoning or None,
            reasoning_content=reasoning or None,
            reasoning_details=None,
        )
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
            usage=_usage_namespace(prompt_chars, len(reasoning) + len(str(call["name"])) + len(call_args)),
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
                eff_timeout=eff_timeout,
            )
        units = render_units(msgs)
        hashes = hash_units(units)
        prompt_chars = sum(len(u) for u in units)
        session_key = f"conv-{hashes[0]}" if hashes else f"ephemeral-{self._instance_id}"

        with self._lock:
            deadline = time.monotonic() + eff_timeout
            if model:
                self._current_model = str(model)
            self._apply_tools(tools)
            self._ensure_session(deadline, session_key)
            if model:
                self._select_model(str(model), deadline)

            delta = self._next_delta(units, hashes, deadline, session_key)

            chunks = _split_chunks(delta.strip() or "Continue.", _chunk_limit(self._env))
            suffix = model_suffix(self._current_model, self._env)
            text_parts: list[str] = []
            think_parts: list[str] = []
            call: dict[str, Any] | None = None
            for idx, chunk in enumerate(chunks):
                is_last = idx == len(chunks) - 1
                if not is_last:
                    payload = f"{chunk}\n\n{CONTINUE_MARKER}"
                elif suffix:
                    payload = f"{chunk}\n\n{suffix}"
                else:
                    payload = chunk
                body, think, found = self._acp.prompt(self._session_id, payload, deadline, cancel_on_tool=is_last)
                if is_last:
                    text_parts.append(body)
                    think_parts.append(think)
                    call = found

            self._sent_hashes = hashes
            self._store.save(session_key, SessionRecord(self._session_id, self._toolset_fp, hashes))

        text = "".join(text_parts).strip()
        reasoning = "".join(think_parts).strip()
        if call:
            return self._tool_completion(call, reasoning, model or self._current_model, stream, prompt_chars=prompt_chars)

        parsed_calls, cleaned_text = extract_tool_calls_from_text(text)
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
                usage=_usage_namespace(prompt_chars, len(text) + len(reasoning)),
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
            usage=_usage_namespace(prompt_chars, len(text) + len(reasoning)),
            model=model or self._current_model,
        )
        return completion_to_stream_chunks(completion) if stream else completion

    def close(self) -> None:
        self._finalizer()
