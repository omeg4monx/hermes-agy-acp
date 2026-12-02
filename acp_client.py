# ZW4RT HERMES MOD · powered by OMEG4MON
"""Pure JSON-RPC 2.0 client for Antigravity ACP (``agy acp --stdio``)."""
from __future__ import annotations

import atexit
import collections
import hashlib
import json
import logging
import os
import queue
import shlex
import shutil
import signal
import subprocess
import threading
import time
import uuid
import weakref
from pathlib import Path
from typing import Any, Iterator, Mapping

logger = logging.getLogger("agy_acp")

SERVER_NAME = "hermes"
TOOL_PREFIX = f"mcp_{SERVER_NAME}_"
DISPATCH_TOOL = "call_mcp_tool"
_ARG_META = frozenset({"toolSummary", "summary", "_meta"})


def _jsonrpc_result(msg_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _jsonrpc_error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def _resolve_command(env: Mapping[str, str]) -> list[str]:
    raw_cmd = str(env.get("AGY_ACP_COMMAND") or "agy").strip()
    exe = shutil.which(raw_cmd) or raw_cmd
    raw_args = env.get("AGY_ACP_ARGS")
    args = shlex.split(raw_args) if raw_args is not None else ["acp", "--stdio"]
    return [exe, *args]


def _env_fingerprint(env: Mapping[str, str]) -> str:
    h = hashlib.sha256()
    for k in sorted(env):
        h.update(f"{k}={env[k]}\0".encode("utf-8", errors="surrogateescape"))
    return h.hexdigest()[:16]


def _pool_key(env: Mapping[str, str]) -> tuple[str, ...]:
    return (*_resolve_command(env), _env_fingerprint(env))


def _parse_raw_input(raw_input: Any) -> dict[str, Any]:
    if isinstance(raw_input, str):
        try:
            raw_input = json.loads(raw_input)
        except ValueError:
            return {}
    return raw_input if isinstance(raw_input, dict) else {}


def _is_hermes_permission(
    params: dict[str, Any],
    *,
    known_call_ids: set[str] | frozenset[str] | Mapping[str, Any] = frozenset(),
) -> bool:
    tc = params.get("toolCall") or params.get("tool_call") or {}
    if not isinstance(tc, dict):
        return False
    tc_id = str(tc.get("toolCallId") or tc.get("id") or "").strip()
    if tc_id and tc_id in known_call_ids:
        return True
    title = str(tc.get("name") or tc.get("title") or "").strip()
    raw_input = _parse_raw_input(tc.get("rawInput") or tc.get("arguments") or {})
    if title == DISPATCH_TOOL or title.startswith(TOOL_PREFIX):
        if title == DISPATCH_TOOL:
            srv = str(raw_input.get("ServerName") or raw_input.get("serverName") or "").strip()
            return not srv or srv == SERVER_NAME
        return True
    srv = str(raw_input.get("ServerName") or raw_input.get("serverName") or "").strip()
    return srv == SERVER_NAME


def _select_allow_option(options: list[Any]) -> str | None:
    for preferred_kind in ("allow_once", "allow_always"):
        for opt in options:
            if isinstance(opt, dict) and opt.get("kind") == preferred_kind:
                oid = opt.get("optionId") or opt.get("id")
                if oid:
                    return str(oid)
    for opt in options:
        if isinstance(opt, dict):
            oid = str(opt.get("optionId") or opt.get("id") or "")
            if "allow" in oid.lower():
                return oid
    return None


def _unwrap_update_args(raw_input: dict[str, Any], *, is_dispatch: bool = False) -> dict[str, Any]:
    """Extract tool arguments without clobbering a legitimate ``arguments`` parameter."""
    if is_dispatch or any(k in raw_input for k in ("ToolName", "toolName", "ServerName", "serverName")):
        nested = raw_input.get("Arguments")
        if nested is None:
            nested = raw_input.get("arguments")
        return _parse_raw_input(nested) if nested is not None else {}
    return raw_input


def _parse_tool_update(update: dict[str, Any], *, allow_partial: bool = False) -> dict[str, Any] | None:
    title = str(update.get("name") or update.get("title") or "").strip()
    raw_input = _parse_raw_input(update.get("args") or update.get("rawInput") or update.get("arguments") or {})

    if title == DISPATCH_TOOL:
        srv = str(raw_input.get("ServerName") or raw_input.get("serverName") or "").strip()
        if srv and srv != SERVER_NAME:
            return None
        tool_name = str(raw_input.get("ToolName") or raw_input.get("toolName") or "").strip()
        args = _unwrap_update_args(raw_input, is_dispatch=True)
    elif title.startswith(TOOL_PREFIX):
        tool_name = title[len(TOOL_PREFIX):]
        args = raw_input
    elif allow_partial and not title:
        raw_id = update.get("toolCallId") or update.get("id")
        if not raw_id:
            return None
        srv = str(raw_input.get("ServerName") or raw_input.get("serverName") or "").strip()
        if srv and srv != SERVER_NAME:
            return None
        tool_name = ""
        args = _unwrap_update_args(raw_input)
    else:
        srv = str(raw_input.get("ServerName") or raw_input.get("serverName") or "").strip()
        explicit_tool = str(raw_input.get("ToolName") or raw_input.get("toolName") or "").strip()
        if srv == SERVER_NAME and explicit_tool:
            tool_name = explicit_tool
            args = _unwrap_update_args(raw_input, is_dispatch=True)
        else:
            return None

    if not tool_name and not allow_partial:
        return None
    clean_args = {k: v for k, v in (args if isinstance(args, dict) else {}).items() if k not in _ARG_META}
    call_id = str(update.get("toolCallId") or update.get("id") or f"call_{uuid.uuid4().hex[:8]}")
    return {"id": call_id, "name": tool_name, "arguments": clean_args}


def _extract_tool_call(msg: dict[str, Any]) -> dict[str, Any] | None:
    if msg.get("method") != "session/update":
        return None
    update = (msg.get("params") or {}).get("update") or {}
    if str(update.get("sessionUpdate") or "").strip() != "tool_call":
        return None
    return _parse_tool_update(update)


def _extract_chunk_text(content: Any) -> str:
    if isinstance(content, dict):
        return str(content.get("text") or "")
    if isinstance(content, list):
        return "".join(
            str(item.get("text") or "")
            for item in content
            if isinstance(item, dict) and item.get("type", "text") == "text"
        )
    return ""


def _extract_tool_event(msg: dict[str, Any]) -> tuple[dict[str, Any] | None, bool]:
    """Return ``(call_dict, is_update)`` from a ``session/update`` tool event."""
    if msg.get("method") != "session/update":
        return None, False
    update = (msg.get("params") or {}).get("update") or {}
    kind = str(update.get("sessionUpdate") or "").strip()
    if kind not in ("tool_call", "tool_call_update"):
        return None, False
    is_update = kind == "tool_call_update"
    return _parse_tool_update(update, allow_partial=is_update), is_update


_INBOX_MAXSIZE = 8192
_TOOL_CANCEL_SETTLE_S = 0.05
_TOOL_PENDING_GRACE_S = 1.0
_TOOL_PENDING_MAX_S = 5.0
_POST_CANCEL_GRACE_S = 2.0


class ACPClient:
    """Thread-safe JSON-RPC 2.0 stdio transport for ``agy acp --stdio``."""

    def __init__(self, env: Mapping[str, str] | None = None, *, label: str = "agy-acp") -> None:
        self._env = dict(env) if env is not None else dict(os.environ)
        self.label = label
        self._proc: subprocess.Popen[str] | None = None
        self._inbox: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=_INBOX_MAXSIZE)
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=20)
        self._next_id = 0
        self._generation = 0
        self._eof = False
        self._write_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self.capabilities: dict[str, Any] = {}
        self.last_usage: dict[str, int] | None = None

    @property
    def generation(self) -> int:
        return self._generation

    def is_running(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None and not self._eof

    def start(self, deadline: float) -> dict[str, Any]:
        if self.is_running():
            return self.capabilities
        self.close()
        cmd = _resolve_command(self._env)
        inbox: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=_INBOX_MAXSIZE)
        self._inbox = inbox
        self._eof = False
        self._stderr_tail.clear()
        popen_kwargs: dict[str, Any] = {}
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=self._env,
            bufsize=1,
            **popen_kwargs,
        )
        self._proc = proc
        self._generation += 1
        gen = self._generation
        self._reader_thread = threading.Thread(target=self._read_stdout, args=(proc, inbox, gen), daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr, args=(proc,), daemon=True)
        self._reader_thread.start()
        self._stderr_thread.start()

        raw_proto = str(self._env.get("AGY_ACP_PROTOCOL_VERSION") or "1").strip()
        try:
            proto_ver: int | str = int(raw_proto)
        except ValueError:
            proto_ver = raw_proto or 1
        try:
            init = self._await(self._send("initialize", {"protocolVersion": proto_ver}), deadline)
        except Exception:
            self.close()
            raise
        self.capabilities = init.get("agentCapabilities") or {}
        return self.capabilities

    def _put_inbox(self, inbox: queue.Queue[dict[str, Any] | None], proc: subprocess.Popen[str], item: dict[str, Any] | None) -> bool:
        while self._proc is proc:
            try:
                inbox.put(item, timeout=0.2)
                return True
            except queue.Full:
                if item is None:
                    try:
                        inbox.get_nowait()
                    except queue.Empty:
                        pass
                continue
        return False

    def _read_stdout(self, proc: subprocess.Popen[str], inbox: queue.Queue[dict[str, Any] | None], gen: int) -> None:
        if proc.stdout is None:
            if self._generation == gen:
                self._eof = True
            self._put_inbox(inbox, proc, None)
            return
        try:
            for line in proc.stdout:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    parsed = json.loads(raw)
                except ValueError:
                    continue
                if not self._put_inbox(inbox, proc, parsed):
                    return
        except (OSError, ValueError, RuntimeError):
            pass
        finally:
            if self._generation == gen:
                self._eof = True
            self._put_inbox(inbox, proc, None)

    def _read_stderr(self, proc: subprocess.Popen[str]) -> None:
        if proc.stderr is None:
            return
        try:
            for line in proc.stderr:
                self._stderr_tail.append(line.rstrip())
        except (OSError, ValueError, RuntimeError):
            pass

    def _exit_text(self) -> str:
        code = self._proc.poll() if self._proc is not None else None
        tail = " | ".join(list(self._stderr_tail)[-5:])
        return f"exit={code}" + (f" stderr={tail}" if tail else "")

    def _write_line(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise RuntimeError(f"{self.label} process is not running")
        try:
            proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            raise RuntimeError(f"{self.label} pipe broken: {exc}") from exc

    def _send(self, method: str, params: dict[str, Any] | None = None) -> int:
        try:
            with self._write_lock:
                self._next_id += 1
                req_id = self._next_id
                payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
                if params is not None:
                    payload["params"] = params
                self._write_line(payload)
                return req_id
        except RuntimeError:
            self.close()
            raise

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        broken = False
        with self._write_lock:
            payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
            if params is not None:
                payload["params"] = params
            try:
                self._write_line(payload)
            except RuntimeError:
                broken = True
        if broken:
            self.close()

    def _reply(self, msg: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        broken = False
        with self._write_lock:
            try:
                self._write_line(msg)
            except RuntimeError:
                broken = True
        if broken:
            self.close()

    def _handle_incoming(
        self,
        msg: dict[str, Any],
        *,
        known_call_ids: set[str] | frozenset[str] | Mapping[str, Any] = frozenset(),
        allow_permissions: bool = True,
    ) -> bool:
        method = msg.get("method")
        msg_id = msg.get("id")
        if msg_id is None:
            return method == "session/update"
        if method == "session/request_permission":
            params = msg.get("params") or {}
            if allow_permissions and _is_hermes_permission(params, known_call_ids=known_call_ids):
                option_id = _select_allow_option(params.get("options") or [])
                if option_id:
                    self._reply(_jsonrpc_result(msg_id, {"outcome": {"outcome": "selected", "optionId": option_id}}))
                    return True
            self._reply(_jsonrpc_result(msg_id, {"outcome": {"outcome": "cancelled"}}))
            return True
        if method in ("fs/read_text_file", "fs/write_text_file"):
            self._reply(_jsonrpc_error(msg_id, -32601, "File access is not provided by this host."))
            return True
        if method:
            self._reply(_jsonrpc_error(msg_id, -32601, f"Unsupported method: {method}"))
            return True
        return False

    def _await(self, req_id: int, deadline: float) -> dict[str, Any]:
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"{self.label} timed out waiting for response")
            try:
                msg = self._inbox.get(timeout=min(0.2, rem))
            except queue.Empty:
                proc = self._proc
                if proc is not None and proc.poll() is not None:
                    raise RuntimeError(f"{self.label} exited: {self._exit_text()}")
                continue
            if msg is None:
                raise RuntimeError(f"{self.label} closed stream: {self._exit_text()}")
            if self._handle_incoming(msg):
                continue
            if msg.get("id") != req_id:
                continue
            if "error" in msg:
                err = msg.get("error") or {}
                raise RuntimeError(f"{self.label} error {err.get('code')}: {err.get('message')}")
            return msg.get("result") or {}

    def supports_load(self) -> bool:
        return bool(self.capabilities.get("loadSession") or self.capabilities.get("load_session"))

    def new_session(
        self,
        *,
        cwd: Path,
        mcp_servers: list[dict[str, Any]],
        system_append: str = "",
        deadline: float | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"cwd": str(cwd), "mcpServers": mcp_servers}
        if system_append:
            params["_meta"] = {"antigravity": {"systemPrompt": {"append": system_append}}}
        eff_deadline = deadline if deadline is not None else (time.monotonic() + 30.0)
        return self._await(self._send("session/new", params), eff_deadline)

    def load_session(
        self,
        *,
        session_id: str,
        cwd: Path,
        mcp_servers: list[dict[str, Any]],
        deadline: float | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"sessionId": session_id, "cwd": str(cwd), "mcpServers": mcp_servers}
        eff_deadline = deadline if deadline is not None else (time.monotonic() + 30.0)
        return self._await(self._send("session/load", params), eff_deadline)

    def close_session(self, session_id: str, *, timeout: float = 5.0) -> bool:
        if not session_id or not self.is_running():
            return True
        try:
            self._await(self._send("session/close", {"sessionId": session_id}), time.monotonic() + max(0.1, timeout))
            return True
        except TimeoutError:
            return False
        except Exception:
            return self.is_running()

    def set_config_option(self, session_id: str, config_id: str, value: str, deadline: float) -> None:
        self._await(
            self._send("session/set_config_option", {"sessionId": session_id, "configId": config_id, "value": value}),
            deadline,
        )

    def set_model(self, session_id: str, model_id: str, deadline: float) -> None:
        self._await(
            self._send("session/set_model", {"sessionId": session_id, "modelId": model_id}),
            deadline,
        )

    def _cancel_and_settle(self, session_id: str, req_id: int, grace: float = 1.0) -> None:
        """Send session/cancel and wait briefly for req_id to settle; close proc if stuck."""
        if not self.is_running():
            return
        self._notify("session/cancel", {"sessionId": session_id})
        end = time.monotonic() + grace
        while time.monotonic() < end:
            rem = end - time.monotonic()
            try:
                msg = self._inbox.get(timeout=min(0.1, rem))
            except queue.Empty:
                proc = self._proc
                if proc is not None and proc.poll() is not None:
                    return
                continue
            if msg is None:
                return
            if self._handle_incoming(msg):
                continue
            if msg.get("id") == req_id:
                return
        self.close()

    @staticmethod
    def _extract_usage(result: Any) -> dict[str, int] | None:
        if not isinstance(result, dict):
            return None
        raw = result.get("usage")
        if not isinstance(raw, dict):
            return None
        pt = raw.get("prompt_tokens")
        if pt is None:
            pt = raw.get("inputTokens", raw.get("input_tokens"))
        ct = raw.get("completion_tokens")
        if ct is None:
            ct = raw.get("outputTokens", raw.get("output_tokens"))
        if pt is None and ct is None:
            return None
        prompt_tok = max(0, int(pt or 0))
        comp_tok = max(0, int(ct or 0))
        total_raw = raw.get("total_tokens") if raw.get("total_tokens") is not None else raw.get("totalTokens")
        total_tok = max(0, int(total_raw)) if total_raw is not None else (prompt_tok + comp_tok)
        return {"prompt_tokens": prompt_tok, "completion_tokens": comp_tok, "total_tokens": total_tok}

    def _drain_stale_inbox(self) -> None:
        """Discard stale notifications left over from a previous turn before starting a new prompt."""
        while True:
            try:
                msg = self._inbox.get_nowait()
            except queue.Empty:
                break
            if msg is None:
                try:
                    self._inbox.put_nowait(None)
                except queue.Full:
                    pass
                break
            self._handle_incoming(msg, allow_permissions=False)

    def prompt_stream(
        self,
        session_id: str,
        payload: str,
        deadline: float,
        *,
        cancel_on_tool: bool = True,
        images: list[dict[str, str]] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[tuple[str, Any]]:
        """Stream ('thought'|'text', chunk) live, ending with ('done', text, reasoning, calls)."""
        self.last_usage = None
        self._drain_stale_inbox()
        blocks: list[dict[str, Any]] = [{"type": "text", "text": payload}]
        for img in images or ():
            if img.get("data") and img.get("mimeType"):
                blocks.append({"type": "image", "data": img["data"], "mimeType": img["mimeType"]})
        req_id = self._send("session/prompt", {"sessionId": session_id, "prompt": blocks})
        text: list[str] = []
        reasoning: list[str] = []
        calls: list[dict[str, Any]] = []
        calls_by_id: dict[str, dict[str, Any]] = {}
        dispatch_ids: set[str] = set()
        pending_ids: set[str] = set()
        first_tool_at: float | None = None
        cancelled = False
        cancel_at: float | None = None
        cancel_sent_at: float | None = None
        finished = False

        def _refresh_cancel_at(now_ts: float) -> None:
            nonlocal cancel_at, first_tool_at
            if not cancel_on_tool or cancelled or not calls:
                return
            if first_tool_at is None:
                first_tool_at = now_ts
            max_cap = min(deadline, first_tool_at + _TOOL_PENDING_MAX_S)
            if pending_ids:
                cancel_at = min(max_cap, now_ts + _TOOL_PENDING_GRACE_S)
            else:
                cancel_at = min(max_cap, now_ts + _TOOL_CANCEL_SETTLE_S)

        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    self._cancel_and_settle(session_id, req_id, grace=1.0)
                    finished = True
                    return
                now = time.monotonic()
                if cancel_at is not None and not cancelled and now >= cancel_at:
                    cancelled = True
                    cancel_sent_at = now
                    self._notify("session/cancel", {"sessionId": session_id})
                if cancelled and cancel_sent_at is not None and (now - cancel_sent_at) >= _POST_CANCEL_GRACE_S:
                    self.close()
                    finished = True
                    break
                rem = deadline - now
                if rem <= 0:
                    self._cancel_and_settle(session_id, req_id, grace=0.5)
                    finished = True
                    raise TimeoutError(f"{self.label} did not finish the turn in time.")
                poll_timeout = min(0.2, rem)
                if cancel_at is not None and not cancelled:
                    poll_timeout = min(poll_timeout, max(0.001, cancel_at - now))
                elif cancelled and cancel_sent_at is not None:
                    poll_timeout = min(poll_timeout, max(0.001, (cancel_sent_at + _POST_CANCEL_GRACE_S) - now))
                try:
                    msg = self._inbox.get(timeout=poll_timeout)
                except queue.Empty:
                    now = time.monotonic()
                    if cancel_at is not None and not cancelled and now >= cancel_at:
                        cancelled = True
                        cancel_sent_at = now
                        self._notify("session/cancel", {"sessionId": session_id})
                    if cancelled and cancel_sent_at is not None and (now - cancel_sent_at) >= _POST_CANCEL_GRACE_S:
                        self.close()
                        finished = True
                        break
                    proc = self._proc
                    if proc is not None and proc.poll() is not None:
                        finished = True
                        raise RuntimeError(f"{self.label} exited mid-turn: {self._exit_text()}")
                    continue
                if msg is None:
                    if cancelled and calls:
                        finished = True
                        break
                    finished = True
                    raise RuntimeError(f"{self.label} closed stream mid-turn: {self._exit_text()}")
                if self._handle_incoming(msg, known_call_ids=calls_by_id):
                    if msg.get("method") == "session/update":
                        update = (msg.get("params") or {}).get("update") or {}
                        kind = str(update.get("sessionUpdate") or "").strip()
                        content = update.get("content")
                        chunk = _extract_chunk_text(content)
                        if chunk and not calls:
                            if kind == "agent_message_chunk":
                                text.append(chunk)
                                yield ("text", chunk)
                            elif kind == "agent_thought_chunk":
                                reasoning.append(chunk)
                                yield ("thought", chunk)
                        candidate, is_update = _extract_tool_event(msg)
                        status_val = str(update.get("status") or "").strip().lower()
                        if candidate:
                            cid = candidate["id"]
                            existing = calls_by_id.get(cid)
                            if existing is None:
                                if candidate["name"]:
                                    calls_by_id[cid] = candidate
                                    calls.append(candidate)
                                    raw_title = str(update.get("name") or update.get("title") or "").strip()
                                    if raw_title == DISPATCH_TOOL:
                                        dispatch_ids.add(cid)
                                    if status_val in ("pending", "in_progress") or (
                                        not status_val and not candidate["arguments"]
                                    ):
                                        pending_ids.add(cid)
                                    _refresh_cancel_at(time.monotonic())
                            elif is_update:
                                if candidate["arguments"]:
                                    existing["arguments"] = {**existing["arguments"], **candidate["arguments"]}
                                if status_val in ("completed", "failed", "done"):
                                    pending_ids.discard(cid)
                                elif status_val in ("pending", "in_progress"):
                                    pending_ids.add(cid)
                                elif candidate["arguments"]:
                                    pending_ids.discard(cid)
                                _refresh_cancel_at(time.monotonic())
                        elif is_update:
                            # Merge arguments for an already-tracked call even if update carries a human-readable title.
                            raw_cid = str(update.get("toolCallId") or update.get("id") or "")
                            existing = calls_by_id.get(raw_cid) if raw_cid else None
                            if existing is not None:
                                raw_in = _parse_raw_input(update.get("args") or update.get("rawInput") or update.get("arguments") or {})
                                raw_args = _unwrap_update_args(raw_in, is_dispatch=(raw_cid in dispatch_ids))
                                clean = {k: v for k, v in raw_args.items() if k not in _ARG_META}
                                if clean:
                                    existing["arguments"] = {**existing["arguments"], **clean}
                                if status_val in ("completed", "failed", "done"):
                                    pending_ids.discard(raw_cid)
                                elif status_val in ("pending", "in_progress"):
                                    pending_ids.add(raw_cid)
                                elif clean:
                                    pending_ids.discard(raw_cid)
                                _refresh_cancel_at(time.monotonic())
                    continue
                if msg.get("id") != req_id:
                    continue
                if "error" in msg:
                    if cancelled:
                        break
                    err = msg.get("error") or {}
                    finished = True
                    raise RuntimeError(f"{self.label} prompt error {err.get('code')}: {err.get('message')}")
                self.last_usage = self._extract_usage(msg.get("result"))
                break
            finished = True
        finally:
            if not finished:
                self._cancel_and_settle(session_id, req_id, grace=1.0)

        yield ("done", "".join(text).strip(), "".join(reasoning).strip(), calls)

    def prompt(
        self,
        session_id: str,
        payload: str,
        deadline: float,
        *,
        cancel_on_tool: bool = True,
        images: list[dict[str, str]] | None = None,
    ) -> tuple[str, str, list[dict[str, Any]]]:
        for kind, *rest in self.prompt_stream(
            session_id, payload, deadline, cancel_on_tool=cancel_on_tool, images=images
        ):
            if kind == "done":
                return rest[0], rest[1], rest[2]
        return "", "", []

    def close(self) -> None:
        with self._close_lock:
            proc = self._proc
            self._proc = None
            if proc is None:
                return
            try:
                if proc.stdin:
                    proc.stdin.close()
            except OSError:
                pass
            if proc.poll() is None:
                if os.name == "posix":
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    except OSError:
                        proc.terminate()
                else:
                    proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    if os.name == "posix":
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except OSError:
                            proc.kill()
                    else:
                        proc.kill()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass
            for stream in (proc.stdout, proc.stderr):
                try:
                    if stream:
                        stream.close()
                except OSError:
                    pass
            while not self._inbox.empty():
                try:
                    self._inbox.get_nowait()
                except queue.Empty:
                    break
            for thread_attr in ("_reader_thread", "_stderr_thread"):
                t = getattr(self, thread_attr, None)
                setattr(self, thread_attr, None)
                if t is not None and t.is_alive() and threading.current_thread() is not t:
                    t.join(timeout=0.5)
            self._stderr_tail.clear()
            self.capabilities = {}
            self.last_usage = None


_POOL_REGISTRY: "weakref.WeakSet[ACPProcessPool]" = weakref.WeakSet()


def _close_registered_pools() -> None:
    for pool in list(_POOL_REGISTRY):
        try:
            pool.close_all()
        except Exception:
            pass


atexit.register(_close_registered_pools)


class ACPProcessPool:
    """Thread-safe pool of warm, initialized ``ACPClient`` processes with idle TTL eviction."""

    def __init__(self, max_idle: int = 4, idle_ttl: float = 300.0, max_total: int | None = None) -> None:
        self._max_idle = max(1, max_idle)
        self._max_total = max(self._max_idle, max_total if max_total is not None else max(8, self._max_idle * 2))
        self._idle_ttl = max(0.0, float(idle_ttl))
        self._lock = threading.Lock()
        self._closed = False
        self._idle: dict[tuple[str, ...], list[tuple[ACPClient, float]]] = {}
        self._reaper_holder: list[threading.Timer | None] = [None]
        self._reaper_at: float = 0.0
        self._finalizer = weakref.finalize(self, self._finalize_pool, self._lock, self._idle, self._reaper_holder)
        _POOL_REGISTRY.add(self)

    @property
    def _reaper(self) -> threading.Timer | None:
        return self._reaper_holder[0]

    @_reaper.setter
    def _reaper(self, value: threading.Timer | None) -> None:
        self._reaper_holder[0] = value

    @staticmethod
    def _finalize_pool(
        lock: threading.Lock,
        idle: dict[tuple[str, ...], list[tuple[ACPClient, float]]],
        reaper_holder: list[threading.Timer | None],
    ) -> None:
        with lock:
            timer = reaper_holder[0]
            if timer is not None:
                timer.cancel()
                reaper_holder[0] = None
            buckets = list(idle.values())
            idle.clear()
        for bucket in buckets:
            for client, _ts in bucket:
                try:
                    client.close()
                except Exception:
                    pass

    def _schedule_reaper_locked(self, now: float | None = None) -> None:
        if self._idle_ttl <= 0 or not self._idle:
            if self._reaper is not None:
                self._reaper.cancel()
                self._reaper = None
                self._reaper_at = 0.0
            return
        earliest_ts = min(ts for bucket in self._idle.values() for _c, ts in bucket)
        target_at = earliest_ts + self._idle_ttl
        if self._reaper is not None and self._reaper_at <= target_at + 0.01:
            return
        if self._reaper is not None:
            self._reaper.cancel()
            self._reaper = None
        cur = now if now is not None else time.monotonic()
        delay = max(0.05, target_at - cur)
        pool_ref = weakref.ref(self)

        def _on_timer() -> None:
            pool = pool_ref()
            if pool is not None:
                pool._reap_expired()

        timer = threading.Timer(delay, _on_timer)
        timer.daemon = True
        timer.start()
        self._reaper = timer
        self._reaper_at = target_at

    def _reap_expired(self) -> None:
        now = time.monotonic()
        with self._lock:
            self._reaper = None
            self._reaper_at = 0.0
            stale = self._evict_expired_locked(now)
            self._schedule_reaper_locked(now)
        self._close_quietly(stale)

    def _evict_expired_locked(self, now: float) -> list[ACPClient]:
        stale: list[ACPClient] = []
        if self._idle_ttl <= 0:
            return stale
        for key in list(self._idle):
            bucket = self._idle[key]
            kept: list[tuple[ACPClient, float]] = []
            for client, ts in bucket:
                if (now - ts) > self._idle_ttl or not client.is_running():
                    stale.append(client)
                else:
                    kept.append((client, ts))
            if kept:
                self._idle[key] = kept
            else:
                self._idle.pop(key, None)
        return stale

    @staticmethod
    def _close_quietly(clients: list[ACPClient]) -> None:
        for client in clients:
            try:
                client.close()
            except Exception:
                pass

    def acquire(self, env: Mapping[str, str], *, label: str = "agy-acp") -> ACPClient:
        key = _pool_key(env)
        now = time.monotonic()
        stale: list[ACPClient] = []
        chosen: ACPClient | None = None
        with self._lock:
            stale.extend(self._evict_expired_locked(now))
            bucket = self._idle.get(key)
            while bucket:
                client, _ts = bucket.pop()
                if client.is_running():
                    chosen = client
                    break
                stale.append(client)
            if bucket is not None and not bucket:
                self._idle.pop(key, None)
            self._schedule_reaper_locked(now)
        self._close_quietly(stale)
        return chosen if chosen is not None else ACPClient(env, label=label)

    def release(self, client: ACPClient) -> None:
        if not client.is_running():
            client.close()
            return
        client._drain_stale_inbox()
        client._stderr_tail.clear()
        client.last_usage = None
        key = _pool_key(client._env)
        now = time.monotonic()
        stale: list[ACPClient] = []
        stored = False
        with self._lock:
            if self._closed:
                client.close()
                return
            stale.extend(self._evict_expired_locked(now))
            bucket = self._idle.setdefault(key, [])
            if len(bucket) < self._max_idle:
                total_idle = sum(len(b) for b in self._idle.values())
                while total_idle >= self._max_total:
                    oldest_key: tuple[str, ...] | None = None
                    oldest_idx = -1
                    oldest_ts = float("inf")
                    for bkey, bitems in self._idle.items():
                        for idx, (_c, ts) in enumerate(bitems):
                            if ts < oldest_ts:
                                oldest_ts = ts
                                oldest_key = bkey
                                oldest_idx = idx
                    if oldest_key is None:
                        break
                    evicted, _ = self._idle[oldest_key].pop(oldest_idx)
                    if not self._idle[oldest_key]:
                        self._idle.pop(oldest_key, None)
                    stale.append(evicted)
                    total_idle -= 1
                bucket = self._idle.setdefault(key, [])
                bucket.append((client, now))
                stored = True
            self._schedule_reaper_locked(now)
        self._close_quietly(stale)
        if not stored:
            client.close()

    def close_all(self) -> None:
        with self._lock:
            self._closed = True
            if self._reaper is not None:
                self._reaper.cancel()
                self._reaper = None
                self._reaper_at = 0.0
            buckets = list(self._idle.values())
            self._idle.clear()
        for bucket in buckets:
            for client, _ts in bucket:
                try:
                    client.close()
                except Exception:
                    pass
