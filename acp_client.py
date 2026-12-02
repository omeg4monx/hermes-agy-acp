# ZW4RT HERMES MOD · powered by OMEG4MON
"""Pure JSON-RPC 2.0 client for Antigravity ACP (``agy acp --stdio``)."""
from __future__ import annotations

import atexit
import collections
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


def _is_hermes_permission(params: dict[str, Any]) -> bool:
    tc = params.get("toolCall") or params.get("tool_call") or {}
    if not isinstance(tc, dict):
        return False
    title = str(tc.get("name") or tc.get("title") or "").strip()
    if title == DISPATCH_TOOL or title.startswith(TOOL_PREFIX):
        raw_input = tc.get("rawInput") or tc.get("arguments") or {}
        if title == DISPATCH_TOOL and isinstance(raw_input, dict):
            srv = str(raw_input.get("ServerName") or raw_input.get("serverName") or "").strip()
            return not srv or srv == SERVER_NAME
        return True
    raw_input = tc.get("rawInput") or {}
    if isinstance(raw_input, dict) and raw_input.get("ServerName") == SERVER_NAME:
        return True
    return False


def _select_allow_option(options: list[Any]) -> str | None:
    for preferred_kind in ("allow_once", "allow_always"):
        for opt in options:
            if isinstance(opt, dict) and opt.get("kind") == preferred_kind and opt.get("optionId"):
                return str(opt["optionId"])
    for opt in options:
        if isinstance(opt, dict):
            oid = str(opt.get("optionId") or "")
            if "allow" in oid.lower():
                return oid
    return None


def _extract_tool_call(msg: dict[str, Any]) -> dict[str, Any] | None:
    if msg.get("method") != "session/update":
        return None
    update = (msg.get("params") or {}).get("update") or {}
    if str(update.get("sessionUpdate") or "").strip() != "tool_call":
        return None
    title = str(update.get("name") or update.get("title") or "").strip()
    raw_input = update.get("args") or update.get("rawInput") or update.get("arguments") or {}
    if isinstance(raw_input, str):
        try:
            raw_input = json.loads(raw_input)
        except ValueError:
            raw_input = {}
    if not isinstance(raw_input, dict):
        raw_input = {}

    if title == DISPATCH_TOOL:
        srv = str(raw_input.get("ServerName") or raw_input.get("serverName") or "").strip()
        if srv and srv != SERVER_NAME:
            return None
        tool_name = str(raw_input.get("ToolName") or raw_input.get("toolName") or "").strip()
        args = raw_input.get("Arguments") or raw_input.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
    elif title.startswith(TOOL_PREFIX):
        tool_name = title[len(TOOL_PREFIX):]
        args = raw_input
    else:
        return None

    if not tool_name:
        return None
    clean_args = {k: v for k, v in (args if isinstance(args, dict) else {}).items() if k not in _ARG_META}
    call_id = str(update.get("toolCallId") or update.get("id") or f"call_{int(time.time() * 1000)}")
    return {"id": call_id, "name": tool_name, "arguments": clean_args}


class ACPClient:
    """Thread-safe JSON-RPC 2.0 stdio transport for ``agy acp --stdio``."""

    def __init__(self, env: Mapping[str, str] | None = None, *, label: str = "agy-acp") -> None:
        self._env = dict(env) if env is not None else dict(os.environ)
        self.label = label
        self._proc: subprocess.Popen[str] | None = None
        self._inbox: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._reader_thread: threading.Thread | None = None
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=20)
        self._next_id = 0
        self._generation = 0
        self._write_lock = threading.Lock()
        self.capabilities: dict[str, Any] = {}

    @property
    def generation(self) -> int:
        return self._generation

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, deadline: float) -> dict[str, Any]:
        if self.is_running():
            return self.capabilities
        self.close()
        cmd = _resolve_command(self._env)
        self._inbox = queue.Queue()
        self._stderr_tail.clear()
        popen_kwargs: dict[str, Any] = {}
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        self._proc = subprocess.Popen(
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
        self._generation += 1
        self._reader_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader_thread.start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

        try:
            init = self._await(self._send("initialize", {"protocolVersion": 1}), deadline)
        except Exception:
            self.close()
            raise
        self.capabilities = init.get("agentCapabilities") or {}
        return self.capabilities

    def _read_stdout(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            self._inbox.put(None)
            return
        try:
            for line in proc.stdout:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    self._inbox.put(json.loads(raw))
                except ValueError:
                    continue
        finally:
            self._inbox.put(None)

    def _read_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        for line in proc.stderr:
            self._stderr_tail.append(line.rstrip())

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
        except (BrokenPipeError, OSError) as exc:
            self.close()
            raise RuntimeError(f"{self.label} pipe broken: {exc}") from exc

    def _send(self, method: str, params: dict[str, Any] | None = None) -> int:
        with self._write_lock:
            self._next_id += 1
            req_id = self._next_id
            payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
            if params is not None:
                payload["params"] = params
            self._write_line(payload)
            return req_id

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        with self._write_lock:
            payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
            if params is not None:
                payload["params"] = params
            try:
                self._write_line(payload)
            except RuntimeError:
                pass

    def _reply(self, msg: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        with self._write_lock:
            try:
                self._write_line(msg)
            except RuntimeError:
                pass

    def _handle_incoming(self, msg: dict[str, Any]) -> bool:
        method = msg.get("method")
        msg_id = msg.get("id")
        if msg_id is None:
            return method == "session/update"
        if method == "session/request_permission":
            params = msg.get("params") or {}
            if _is_hermes_permission(params):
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
                if self._proc is not None and self._proc.poll() is not None:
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

    def new_session(self, *, cwd: Path, mcp_servers: list[dict[str, Any]], system_append: str = "") -> dict[str, Any]:
        params: dict[str, Any] = {"cwd": str(cwd), "mcpServers": mcp_servers}
        if system_append:
            params["_meta"] = {"antigravity": {"systemPrompt": {"append": system_append}}}
        return self._await(self._send("session/new", params), time.monotonic() + 30.0)

    def load_session(self, *, session_id: str, cwd: Path, mcp_servers: list[dict[str, Any]]) -> dict[str, Any]:
        params: dict[str, Any] = {"sessionId": session_id, "cwd": str(cwd), "mcpServers": mcp_servers}
        return self._await(self._send("session/load", params), time.monotonic() + 30.0)

    def close_session(self, session_id: str) -> None:
        if not session_id or not self.is_running():
            return
        try:
            self._await(self._send("session/close", {"sessionId": session_id}), time.monotonic() + 5.0)
        except Exception:
            pass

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
                if self._proc is not None and self._proc.poll() is not None:
                    return
                continue
            if msg is None:
                return
            if self._handle_incoming(msg):
                continue
            if msg.get("id") == req_id:
                return
        self.close()

    def prompt_stream(
        self,
        session_id: str,
        payload: str,
        deadline: float,
        *,
        cancel_on_tool: bool = True,
    ) -> Iterator[tuple[str, Any]]:
        """Stream ('thought'|'text', chunk) live, ending with ('done', text, reasoning, call)."""
        req_id = self._send("session/prompt", {"sessionId": session_id, "prompt": [{"type": "text", "text": payload}]})
        text: list[str] = []
        reasoning: list[str] = []
        call: dict[str, Any] | None = None
        cancelled = False
        finished = False

        try:
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    self._cancel_and_settle(session_id, req_id, grace=0.5)
                    finished = True
                    raise TimeoutError(f"{self.label} did not finish the turn in time.")
                try:
                    msg = self._inbox.get(timeout=min(0.2, rem))
                except queue.Empty:
                    if self._proc is not None and self._proc.poll() is not None:
                        finished = True
                        raise RuntimeError(f"{self.label} exited mid-turn: {self._exit_text()}")
                    continue
                if msg is None:
                    finished = True
                    raise RuntimeError(f"{self.label} closed stream mid-turn: {self._exit_text()}")
                if self._handle_incoming(msg):
                    if msg.get("method") == "session/update":
                        update = (msg.get("params") or {}).get("update") or {}
                        kind = str(update.get("sessionUpdate") or "").strip()
                        content = update.get("content") or {}
                        chunk = str(content.get("text") or "") if isinstance(content, dict) else ""
                        if chunk and call is None:
                            if kind == "agent_message_chunk":
                                text.append(chunk)
                                yield ("text", chunk)
                            elif kind == "agent_thought_chunk":
                                reasoning.append(chunk)
                                yield ("thought", chunk)
                        candidate = _extract_tool_call(msg)
                        if candidate and call is None:
                            call = candidate
                            if cancel_on_tool and not cancelled:
                                cancelled = True
                                self._notify("session/cancel", {"sessionId": session_id})
                    continue
                if msg.get("id") != req_id:
                    continue
                if "error" in msg:
                    if cancelled:
                        break
                    err = msg.get("error") or {}
                    finished = True
                    raise RuntimeError(f"{self.label} prompt error {err.get('code')}: {err.get('message')}")
                break
            finished = True
        finally:
            if not finished:
                self._cancel_and_settle(session_id, req_id, grace=1.0)

        yield ("done", "".join(text).strip(), "".join(reasoning).strip(), call)

    def prompt(self, session_id: str, payload: str, deadline: float, *, cancel_on_tool: bool = True) -> tuple[str, str, dict[str, Any] | None]:
        for kind, *rest in self.prompt_stream(session_id, payload, deadline, cancel_on_tool=cancel_on_tool):
            if kind == "done":
                return rest[0], rest[1], rest[2]
        return "", "", None

    def close(self) -> None:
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
        self._stderr_tail.clear()


class ACPProcessPool:
    """Thread-safe pool of warm, initialized ``ACPClient`` processes."""

    def __init__(self, max_idle: int = 4) -> None:
        self._max_idle = max(1, max_idle)
        self._lock = threading.Lock()
        self._idle: dict[tuple[str, ...], list[ACPClient]] = {}
        atexit.register(self.close_all)

    def acquire(self, env: Mapping[str, str], *, label: str = "agy-acp") -> ACPClient:
        key = tuple(_resolve_command(env))
        with self._lock:
            bucket = self._idle.get(key)
            while bucket:
                client = bucket.pop()
                if client.is_running():
                    return client
                client.close()
        return ACPClient(env, label=label)

    def release(self, client: ACPClient) -> None:
        if not client.is_running():
            client.close()
            return
        key = tuple(_resolve_command(client._env))
        with self._lock:
            bucket = self._idle.setdefault(key, [])
            if len(bucket) < self._max_idle:
                bucket.append(client)
                return
        client.close()

    def close_all(self) -> None:
        with self._lock:
            buckets = list(self._idle.values())
            self._idle.clear()
        for bucket in buckets:
            for client in bucket:
                try:
                    client.close()
                except Exception:
                    pass
