# ZW4RT HERMES MOD · powered by OMEG4MON
"""Offline unit & fake-stdio integration tests for hermes-agy-acp v3."""
from __future__ import annotations

import gc
import json
import multiprocessing
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Ensure agent.acp_openai_bridge is importable if running outside hermes-agent cwd
HERMES_REPO = Path.home() / ".hermes" / "hermes-agent"
if HERMES_REPO.is_dir() and str(HERMES_REPO) not in sys.path:
    sys.path.insert(0, str(HERMES_REPO))

import mcp_bridge
import model_catalog
import posture
import session_store
from acp_client import ACPClient, ACPProcessPool, _extract_tool_call, _is_hermes_permission, _select_allow_option
from agy_setup import check_agy
from provider_adapter import AgyACPClient, _split_chunks, render_units


FAKE_ACP_SERVER = r'''
import json, os, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    m = msg.get("method")
    p = msg.get("params") or {}
    if m == "initialize":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0", "id": mid,
            "result": {
                "protocolVersion": 1,
                "agentCapabilities": {"loadSession": True, "_meta": {"antigravity": {"systemPrompt": {"append": True}}}},
            }
        }) + "\n")
    elif m == "session/new":
        cap_path = os.environ.get("FAKE_ACP_CAPTURE")
        if cap_path:
            with open(cap_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"method": "session/new", "params": p}) + "\n")
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0", "id": mid,
            "result": {
                "sessionId": "sess-v3-001",
                "models": {"availableModels": [{"modelId": "gemini-4-hydrogen-medium"}, {"modelId": "gemini-4-hydrogen-high"}]},
                "configOptions": [
                    {"id": "model", "options": [{"value": "gemini-4-hydrogen"}]},
                    {"id": "thought_level", "options": [{"value": "medium"}, {"value": "high"}]},
                ],
            }
        }) + "\n")
    elif m == "session/load":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0", "id": mid,
            "result": {
                "models": {"availableModels": [{"modelId": "gemini-4-hydrogen-medium"}]},
                "configOptions": [
                    {"id": "model", "options": [{"value": "gemini-4-hydrogen"}]},
                    {"id": "thought_level", "options": [{"value": "medium"}]},
                ],
            }
        }) + "\n")
    elif m == "session/set_config_option":
        log_path = os.environ.get("FAKE_ACP_LOG")
        if log_path:
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(f"set_config_option:{p.get('configId')}={p.get('value')}\n")
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}) + "\n")
    elif m == "session/close":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}) + "\n")
    elif m == "session/prompt":
        cap_path = os.environ.get("FAKE_ACP_CAPTURE")
        if cap_path:
            with open(cap_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"method": "session/prompt", "params": p}) + "\n")
        text = p["prompt"][0]["text"]
        if "TRIGGER_TOOL" in text:
            # 1. Ask permission for Hermes MCP tool -> expect selected allow_once
            sys.stdout.write(json.dumps({
                "jsonrpc": "2.0", "id": 901, "method": "session/request_permission",
                "params": {
                    "toolCall": {"title": "call_mcp_tool", "rawInput": {"ServerName": "hermes", "ToolName": "terminal"}},
                    "options": [{"optionId": "opt-allow-once", "kind": "allow_once"}, {"optionId": "opt-reject", "kind": "reject_once"}],
                }
            }) + "\n")
            sys.stdout.flush()
            perm_reply = json.loads(sys.stdin.readline())
            assert perm_reply["result"]["outcome"]["optionId"] == "opt-allow-once", perm_reply
            # 2. Emit tool_call update
            sys.stdout.write(json.dumps({
                "jsonrpc": "2.0", "method": "session/update",
                "params": {"update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc-1",
                    "title": "call_mcp_tool",
                    "rawInput": {"ServerName": "hermes", "ToolName": "terminal", "Arguments": {"command": "hostname", "toolSummary": "strip-me"}},
                }}
            }) + "\n")
            sys.stdout.flush()
            # Expect session/cancel from client
            cancel_msg = json.loads(sys.stdin.readline())
            assert cancel_msg.get("method") == "session/cancel", cancel_msg
            # Post-tool_call thought/text noise must be ignored by acp_client.py
            sys.stdout.write(json.dumps({
                "jsonrpc": "2.0", "method": "session/update",
                "params": {"update": {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "NOISE_THOUGHT"}}}
            }) + "\n")
            sys.stdout.write(json.dumps({
                "jsonrpc": "2.0", "method": "session/update",
                "params": {"update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "NOISE_TEXT"}}}
            }) + "\n")
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "cancelled"}}) + "\n")
        else:
            sys.stdout.write(json.dumps({
                "jsonrpc": "2.0", "method": "session/update",
                "params": {"update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "OK_V3"}}}
            }) + "\n")
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}) + "\n")
    sys.stdout.flush()
'''


class TestMcpBridge(unittest.TestCase):
    def test_tools_list_and_call_no_disk(self):
        manifest = [{"name": "terminal", "description": "run", "inputSchema": {"type": "object"}}]
        init = mcp_bridge.handle_request({"id": 1, "method": "initialize", "params": {}}, manifest)
        self.assertEqual(init["result"]["serverInfo"]["name"], "hermes")
        lst = mcp_bridge.handle_request({"id": 2, "method": "tools/list"}, manifest)
        self.assertEqual(len(lst["result"]["tools"]), 1)
        call = mcp_bridge.handle_request({"id": 3, "method": "tools/call", "params": {"name": "terminal"}}, manifest)
        self.assertEqual(call["result"]["content"][0]["text"], mcp_bridge.PLACEHOLDER)
        err = mcp_bridge.handle_request({"id": 4, "method": "unknown/method"}, manifest)
        self.assertEqual(err["error"]["code"], -32601)


class TestModelCatalogAndPosture(unittest.TestCase):
    def test_slug_split_and_picker(self):
        self.assertEqual(model_catalog.split_slug("gemini-4-hydrogen-xhigh"), ("gemini-4-hydrogen", "xhigh"))
        self.assertEqual(model_catalog.split_slug("custom-model"), ("custom-model", ""))
        slugs = model_catalog.session_picker_slugs({
            "models": {"availableModels": [{"modelId": "gemini-4-hydrogen-medium"}, {"modelId": "gemini-4-hydrogen-high"}]}
        })
        self.assertEqual(slugs, ["gemini-4-hydrogen-medium", "gemini-4-hydrogen-high"])
        parsed = model_catalog.parse_agy_models_output("MODEL\n---\ngemini-4-hydrogen-medium\ngemini-4-hydrogen-high\n")
        self.assertEqual(parsed, ["gemini-4-hydrogen-medium", "gemini-4-hydrogen-high"])

    def test_posture_bundled_and_override(self):
        with tempfile.TemporaryDirectory() as td:
            text = posture.model_directive("gemini-4-hydrogen-medium", {"HERMES_HOME": td})
            self.assertIn("Content Guidelines", text)
            self.assertGreater(len(text), 5000)
            pdir = Path(td) / "agy-acp-prompts"
            pdir.mkdir(parents=True)
            (pdir / "default.md").write_text("CUSTOM_OVERRIDE", encoding="utf-8")
            self.assertEqual(posture.model_directive("gemini-4-hydrogen-medium", {"HERMES_HOME": td}), "CUSTOM_OVERRIDE")

    def test_posture_suffix_bundled_and_override(self):
        with tempfile.TemporaryDirectory() as td:
            bundled = posture.model_suffix("gemini-4-hydrogen-medium", {"HERMES_HOME": td})
            self.assertTrue(len(bundled) > 0)
            pdir = Path(td) / "agy-acp-prompts"
            pdir.mkdir(parents=True)
            (pdir / "suffix.md").write_text("SUFFIX_OVERRIDE", encoding="utf-8")
            self.assertEqual(posture.model_suffix("gemini-4-hydrogen-medium", {"HERMES_HOME": td}), "SUFFIX_OVERRIDE")
            (pdir / "custom_end.md").write_text("RULE_SUFFIX", encoding="utf-8")
            (Path(td) / "agy-acp-model-prompts.json").write_text(
                json.dumps({"default": "default.md", "default_suffix": "suffix.md", "rules": [{"match": "gemini-4-*", "suffix_file": "custom_end.md"}]}),
                encoding="utf-8",
            )
            self.assertEqual(posture.model_suffix("gemini-4-hydrogen-medium", {"HERMES_HOME": td}), "RULE_SUFFIX")


class TestPermissionsAndExtraction(unittest.TestCase):
    def test_selective_permission(self):
        self.assertTrue(_is_hermes_permission({"toolCall": {"title": "call_mcp_tool", "rawInput": {"ServerName": "hermes"}}}))
        self.assertTrue(_is_hermes_permission({"toolCall": {"title": "mcp_hermes_terminal"}}))
        self.assertFalse(_is_hermes_permission({"toolCall": {"title": "fs_read_file"}}))
        self.assertEqual(_select_allow_option([{"optionId": "a1", "kind": "allow_once"}]), "a1")

    def test_extract_name_over_title_and_args(self):
        msg = {
            "method": "session/update",
            "params": {"update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "call_999",
                "name": "mcp_hermes_terminal",
                "title": "Run mcp_hermes_terminal",
                "args": {"command": "hostname", "toolSummary": "Run hostname"},
            }},
        }
        got = _extract_tool_call(msg)
        self.assertEqual(got, {"id": "call_999", "name": "terminal", "arguments": {"command": "hostname"}})

    def test_extract_strips_meta(self):
        msg = {
            "method": "session/update",
            "params": {"update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "c1",
                "title": "mcp_hermes_terminal",
                "rawInput": {"command": "id", "toolSummary": "x", "_meta": {}},
            }},
        }
        call = _extract_tool_call(msg)
        self.assertEqual(call, {"id": "c1", "name": "terminal", "arguments": {"command": "id"}})


def _mp_store_worker(path_str: str, worker_id: int, count: int) -> None:
    store = session_store.SessionStore(Path(path_str))
    for i in range(count):
        key = f"mp-{worker_id}-{i}"
        store.save(key, session_store.SessionRecord(session_id=f"s-{worker_id}-{i}", toolset_fp="0:", sent_hashes=[key]))


class TestSessionStoreAndAdapter(unittest.TestCase):
    def test_chunking_and_render(self):
        chunks = _split_chunks("a" * 25000, 10000)
        self.assertEqual(len(chunks), 3)
        units = render_units([{"role": "user", "content": "hi"}])
        self.assertEqual(units, ["[USER]\nhi"])

    def test_end_to_end_fake_acp_and_session_load(self):
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            env = {
                **os.environ,
                "HERMES_HOME": td,
                "AGY_ACP_COMMAND": sys.executable,
                "AGY_ACP_ARGS": str(server_script),
            }
            tools = [{"type": "function", "function": {"name": "terminal", "description": "run", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]

            client = AgyACPClient(env=env)
            try:
                res1 = client.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[{"role": "user", "content": "TRIGGER_TOOL"}],
                    tools=tools,
                )
                self.assertEqual(res1.choices[0].finish_reason, "tool_calls")
                self.assertIsNone(res1.choices[0].message.content)
                self.assertIsNone(res1.choices[0].message.reasoning)
                self.assertEqual(res1.choices[0].message.tool_calls[0].function.name, "terminal")
                self.assertEqual(json.loads(res1.choices[0].message.tool_calls[0].function.arguments), {"command": "hostname"})

                # Normal text turn
                res2 = client.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[
                        {"role": "user", "content": "TRIGGER_TOOL"},
                        {"role": "tool", "tool_call_id": "tc-1", "content": "myhost"},
                    ],
                    tools=tools,
                )
                self.assertEqual(res2.choices[0].finish_reason, "stop")
                self.assertEqual(res2.choices[0].message.content, "OK_V3")
            finally:
                client.close()

            # New client instance should resume via session/load
            client2 = AgyACPClient(env=env)
            try:
                res3 = client2.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[
                        {"role": "user", "content": "TRIGGER_TOOL"},
                        {"role": "tool", "tool_call_id": "tc-1", "content": "myhost"},
                        {"role": "user", "content": "follow up"},
                    ],
                    tools=tools,
                )
                self.assertEqual(res3.choices[0].message.content, "OK_V3")
            finally:
                client2.close()

    def test_preflight_missing_binary(self):
        st = check_agy("definitely-nonexistent-agy-binary-xyz")
        self.assertFalse(st.ok)
        self.assertIn("not found", st.message)

    def test_gc_closes_process_and_removes_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            env = {
                **os.environ,
                "HERMES_HOME": td,
                "AGY_ACP_COMMAND": sys.executable,
                "AGY_ACP_ARGS": str(server_script),
            }
            tools = [{"type": "function", "function": {"name": "terminal", "description": "run", "parameters": {"type": "object", "properties": {}}}}]
            client = AgyACPClient(env=env)
            client.chat.completions.create(model="gemini-4-hydrogen-medium", messages=[{"role": "user", "content": "hi"}], tools=tools)
            proc = client._acp._proc
            mpath = client._manifest_path()
            self.assertIsNotNone(proc)
            self.assertIsNone(proc.poll())
            self.assertTrue(mpath.exists())
            del client
            gc.collect()
            self.assertIsNotNone(proc.poll())
            self.assertFalse(mpath.exists())

    def test_crash_recovery_and_no_redundant_config_rpc(self):
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            log_file = Path(td) / "rpc.log"
            env = {
                **os.environ,
                "HERMES_HOME": td,
                "AGY_ACP_COMMAND": sys.executable,
                "AGY_ACP_ARGS": str(server_script),
                "FAKE_ACP_LOG": str(log_file),
            }
            with AgyACPClient(env=env) as client:
                res1 = client.chat.completions.create(model="gemini-4-hydrogen-medium", messages=[{"role": "user", "content": "turn1"}])
                self.assertEqual(res1.choices[0].message.content, "OK_V3")
                # Same model on turn 2 must NOT re-send set_config_option
                res2 = client.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[{"role": "user", "content": "turn1"}, {"role": "assistant", "content": "OK_V3"}, {"role": "user", "content": "turn2"}],
                )
                self.assertEqual(res2.choices[0].message.content, "OK_V3")
                before_crash_lines = log_file.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(before_crash_lines), 2)

                # Simulate unexpected agy crash between turns
                client._acp._proc.kill()
                client._acp._proc.wait(timeout=2.0)

                res3 = client.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[
                        {"role": "user", "content": "turn1"},
                        {"role": "assistant", "content": "OK_V3"},
                        {"role": "user", "content": "turn2"},
                        {"role": "assistant", "content": "OK_V3"},
                        {"role": "user", "content": "turn3"},
                    ],
                )
                self.assertEqual(res3.choices[0].message.content, "OK_V3")

    def test_concurrent_isolation_and_store_lru_cap(self):
        with tempfile.TemporaryDirectory() as td:
            store = session_store.SessionStore(Path(td) / "sessions.json")
            for i in range(session_store.MAX_RECORDS + 8):
                store.save(f"conv-{i}", session_store.SessionRecord(session_id=f"s-{i}", toolset_fp="0:", sent_hashes=[str(i)]))
            raw = json.loads((Path(td) / "sessions.json").read_text(encoding="utf-8"))
            self.assertEqual(len(raw), session_store.MAX_RECORDS)
            self.assertIsNone(store.load("conv-0"))
            self.assertIsNotNone(store.load(f"conv-{session_store.MAX_RECORDS + 7}"))

    def test_start_cleans_up_process_on_initialize_failure(self):
        with tempfile.TemporaryDirectory() as td:
            hung_server = Path(td) / "hung_acp.py"
            hung_server.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
            env = {
                **os.environ,
                "AGY_ACP_COMMAND": sys.executable,
                "AGY_ACP_ARGS": str(hung_server),
            }
            client = ACPClient(env=env, label="hung-acp")
            with self.assertRaises(TimeoutError):
                client.start(time.monotonic() + 0.3)
            self.assertIsNone(client._proc)
            self.assertFalse(client.is_running())

    def test_effort_level_switch_skips_redundant_model_rpc(self):
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            log_file = Path(td) / "rpc.log"
            env = {
                **os.environ,
                "HERMES_HOME": td,
                "AGY_ACP_COMMAND": sys.executable,
                "AGY_ACP_ARGS": str(server_script),
                "FAKE_ACP_LOG": str(log_file),
            }
            with AgyACPClient(env=env) as client:
                client.chat.completions.create(model="gemini-4-hydrogen-medium", messages=[{"role": "user", "content": "t1"}])
                log_file.write_text("", encoding="utf-8")
                client.chat.completions.create(
                    model="gemini-4-hydrogen-high",
                    messages=[{"role": "user", "content": "t1"}, {"role": "assistant", "content": "OK_V3"}, {"role": "user", "content": "t2"}],
                )
                lines = log_file.read_text(encoding="utf-8").splitlines()
                self.assertEqual(lines, ["set_config_option:thought_level=high"])

    def test_multiprocess_store_save_no_lost_updates(self):
        with tempfile.TemporaryDirectory() as td:
            store_path = Path(td) / "sessions.json"
            ctx = multiprocessing.get_context("spawn")
            procs = [ctx.Process(target=_mp_store_worker, args=(str(store_path), w, 5)) for w in range(4)]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=10.0)
                self.assertEqual(p.exitcode, 0)
            raw = json.loads(store_path.read_text(encoding="utf-8"))
            self.assertEqual(len(raw), 20)

    def test_dual_injection_start_and_turn_end(self):
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            cap_file = Path(td) / "capture.jsonl"
            pdir = Path(td) / "agy-acp-prompts"
            pdir.mkdir(parents=True)
            (pdir / "default.md").write_text("START_DIRECTIVE", encoding="utf-8")
            (pdir / "suffix.md").write_text("END_DIRECTIVE", encoding="utf-8")
            env = {
                **os.environ,
                "HERMES_HOME": td,
                "AGY_ACP_COMMAND": sys.executable,
                "AGY_ACP_ARGS": str(server_script),
                "FAKE_ACP_CAPTURE": str(cap_file),
            }
            with AgyACPClient(env=env) as client:
                client.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[{"role": "user", "content": "turn1"}],
                )
                client.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[
                        {"role": "user", "content": "turn1"},
                        {"role": "assistant", "content": "OK_V3"},
                        {"role": "user", "content": "turn2"},
                    ],
                )
            events = [json.loads(line) for line in cap_file.read_text(encoding="utf-8").splitlines()]
            new_ev = next(e for e in events if e["method"] == "session/new")
            self.assertEqual(new_ev["params"]["_meta"]["antigravity"]["systemPrompt"]["append"], "START_DIRECTIVE")
            prompts = [e["params"]["prompt"][0]["text"] for e in events if e["method"] == "session/prompt"]
            self.assertEqual(len(prompts), 2)
            self.assertTrue(prompts[0].endswith("\n\nEND_DIRECTIVE"))
            self.assertTrue(prompts[1].endswith("\n\nEND_DIRECTIVE"))
            self.assertNotIn("turn1", prompts[1])

    def test_live_streaming_yields_chunks_before_turn_completes(self):
        slow_stream_server = r'''
import json, sys, time

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    m = msg.get("method")
    if m == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {}}}) + "\n")
    elif m == "session/new":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "s-stream"}}) + "\n")
    elif m == "session/prompt":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0", "method": "session/update",
            "params": {"update": {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "thinking..."}}},
        }) + "\n")
        sys.stdout.flush()
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0", "method": "session/update",
            "params": {"update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "hello "}}},
        }) + "\n")
        sys.stdout.flush()
        time.sleep(0.8)
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0", "method": "session/update",
            "params": {"update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "world"}}},
        }) + "\n")
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}) + "\n")
    sys.stdout.flush()
'''
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "stream_acp.py"
            server_script.write_text(slow_stream_server, encoding="utf-8")
            env = {
                **os.environ,
                "HERMES_HOME": td,
                "AGY_ACP_COMMAND": sys.executable,
                "AGY_ACP_ARGS": str(server_script),
            }
            with AgyACPClient(env=env) as client:
                t0 = time.monotonic()
                stream = client.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[{"role": "user", "content": "hi"}],
                    stream=True,
                )
                it = iter(stream)
                first_chunk = next(it)
                first_elapsed = time.monotonic() - t0
                rest = list(it)
                total_elapsed = time.monotonic() - t0
                self.assertLess(first_elapsed, total_elapsed - 0.5, "first chunk must arrive before the 0.8s server sleep finishes")
                chunks = [first_chunk, *rest]
                text = "".join((c.choices[0].delta.content or "") for c in chunks if c.choices)
                think = "".join((getattr(c.choices[0].delta, "reasoning_content", None) or "") for c in chunks if c.choices)
                self.assertEqual(text, "hello world")
                self.assertEqual(think, "thinking...")
                self.assertEqual(chunks[-2].choices[0].finish_reason, "stop")

    def test_timeout_cancels_and_recovers_on_next_turn(self):
        hang_once_server = r'''
import json, os, sys, threading, time

cancelled_ev = threading.Event()

def handle_prompt(mid, txt):
    if "HANG_ME" in txt:
        cancelled_ev.wait(5.0)
        return
    sys.stdout.write(json.dumps({
        "jsonrpc": "2.0", "method": "session/update",
        "params": {"update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "recovered"}}},
    }) + "\n")
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    m = msg.get("method")
    if m == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {}}}) + "\n")
    elif m == "session/new":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "s-hang"}}) + "\n")
    elif m == "session/prompt":
        threading.Thread(target=handle_prompt, args=(mid, msg["params"]["prompt"][0]["text"]), daemon=True).start()
    elif m == "session/cancel":
        cancelled_ev.set()
        log_path = os.environ.get("FAKE_ACP_CANCEL_LOG")
        if log_path:
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write("cancelled\n")
    sys.stdout.flush()
'''
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "hang_acp.py"
            server_script.write_text(hang_once_server, encoding="utf-8")
            cancel_log = Path(td) / "cancel.log"
            env = {
                **os.environ,
                "HERMES_HOME": td,
                "AGY_ACP_COMMAND": sys.executable,
                "AGY_ACP_ARGS": str(server_script),
                "FAKE_ACP_CANCEL_LOG": str(cancel_log),
            }
            with AgyACPClient(env=env) as client:
                with self.assertRaises(TimeoutError):
                    client.chat.completions.create(
                        model="gemini-4-hydrogen-medium",
                        messages=[{"role": "user", "content": "HANG_ME"}],
                        timeout=0.3,
                    )
                self.assertIn("cancelled", cancel_log.read_text(encoding="utf-8"))
                resp = client.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[{"role": "user", "content": "ping"}],
                    timeout=5.0,
                )
                self.assertEqual(resp.choices[0].message.content, "recovered")

    def test_stream_close_sends_session_cancel(self):
        slow_cancel_server = r'''
import json, os, sys, threading, time

cancelled_ev = threading.Event()

def handle_prompt(mid):
    sys.stdout.write(json.dumps({
        "jsonrpc": "2.0", "method": "session/update",
        "params": {"update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "part1"}}},
    }) + "\n")
    sys.stdout.flush()
    cancelled_ev.wait(5.0)
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "cancelled"}}) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    m = msg.get("method")
    if m == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {}}}) + "\n")
    elif m == "session/new":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "s-close"}}) + "\n")
    elif m == "session/prompt":
        threading.Thread(target=handle_prompt, args=(mid,), daemon=True).start()
    elif m == "session/cancel":
        log_path = os.environ.get("FAKE_ACP_CANCEL_LOG")
        if log_path:
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write("stream_cancelled\n")
        cancelled_ev.set()
    sys.stdout.flush()
'''
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "close_acp.py"
            server_script.write_text(slow_cancel_server, encoding="utf-8")
            cancel_log = Path(td) / "cancel.log"
            env = {
                **os.environ,
                "HERMES_HOME": td,
                "AGY_ACP_COMMAND": sys.executable,
                "AGY_ACP_ARGS": str(server_script),
                "FAKE_ACP_CANCEL_LOG": str(cancel_log),
            }
            with AgyACPClient(env=env) as client:
                stream = client.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[{"role": "user", "content": "hi"}],
                    stream=True,
                    timeout=5.0,
                )
                it = iter(stream)
                first = next(it)
                self.assertEqual(first.choices[0].delta.content, "part1")
                t0 = time.monotonic()
                stream.close()
                self.assertLess(time.monotonic() - t0, 2.0)
                self.assertIn("stream_cancelled", cancel_log.read_text(encoding="utf-8"))

    def test_httpx_like_timeout_object_accepted(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            env = {
                **os.environ,
                "HERMES_HOME": td,
                "AGY_ACP_COMMAND": sys.executable,
                "AGY_ACP_ARGS": str(server_script),
            }
            with AgyACPClient(env=env) as client:
                resp = client.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[{"role": "user", "content": "hi"}],
                    timeout=SimpleNamespace(read=5.0, connect=5.0, write=5.0, pool=5.0),
                )
                self.assertEqual(resp.choices[0].message.content, "OK_V3")

    def test_warm_pool_reuses_process_across_requests(self):
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            env = {
                **os.environ,
                "HERMES_HOME": td,
                "AGY_ACP_COMMAND": sys.executable,
                "AGY_ACP_ARGS": str(server_script),
            }
            pool = ACPProcessPool()
            try:
                c1 = AgyACPClient(env=env, pool=pool)
                r1 = c1.chat.completions.create(model="gemini-4-hydrogen-medium", messages=[{"role": "user", "content": "t1"}])
                self.assertEqual(r1.choices[0].message.content, "OK_V3")
                pid1 = c1._acp._proc.pid
                c1.close()

                c2 = AgyACPClient(env=env, pool=pool)
                r2 = c2.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[{"role": "user", "content": "t1"}, {"role": "assistant", "content": "OK_V3"}, {"role": "user", "content": "t2"}],
                )
                self.assertEqual(r2.choices[0].message.content, "OK_V3")
                self.assertEqual(c2._acp._proc.pid, pid1)
                c2.close()
            finally:
                pool.close_all()

    def test_manifest_preserves_long_description_and_image_marker(self):
        from provider_adapter import build_manifest
        long_desc = "x" * 500
        tools = [{"type": "function", "function": {"name": "terminal", "description": long_desc, "parameters": {"type": "object"}}}]
        manifest, _ = build_manifest(tools)
        self.assertEqual(len(manifest[0]["description"]), 500)

        units = render_units([{"role": "user", "content": [
            {"type": "text", "text": "check this"},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
        ]}])
        self.assertIn("check this", units[0])
        self.assertIn("image", units[0].lower())

    def test_usage_estimation_non_streaming_and_streaming(self):
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            env = {
                **os.environ,
                "HERMES_HOME": td,
                "AGY_ACP_COMMAND": sys.executable,
                "AGY_ACP_ARGS": str(server_script),
            }
            with AgyACPClient(env=env) as client:
                resp = client.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[{"role": "user", "content": "hello world from hermes"}],
                    timeout=5.0,
                )
                self.assertGreater(resp.usage.prompt_tokens, 0)
                self.assertGreater(resp.usage.completion_tokens, 0)
                self.assertEqual(resp.usage.total_tokens, resp.usage.prompt_tokens + resp.usage.completion_tokens)

                chunks = list(client.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[{"role": "user", "content": "hello world from hermes"}, {"role": "assistant", "content": "OK_V3"}, {"role": "user", "content": "stream it"}],
                    stream=True,
                    timeout=5.0,
                ))
                usage_chunks = [c for c in chunks if getattr(c, "usage", None) is not None]
                self.assertEqual(len(usage_chunks), 1)
                self.assertGreater(usage_chunks[0].usage.prompt_tokens, 0)
                self.assertGreater(usage_chunks[0].usage.completion_tokens, 0)

    def test_build_profile_does_not_block_on_cli_probe(self):
        import types
        import unittest.mock as mock
        import __init__ as plugin_mod

        fake_providers = types.ModuleType("providers")
        fake_base = types.ModuleType("providers.base")

        class FakeProfile:
            def __init__(self, **kwargs):
                for k, v in kwargs.items():
                    setattr(self, k, v)

        fake_base.ProviderProfile = FakeProfile
        fake_providers.base = fake_base
        fake_providers.register_provider = lambda p: None

        with mock.patch.dict(sys.modules, {"providers": fake_providers, "providers.base": fake_base}):
            with mock.patch.object(plugin_mod, "probe_cli_models", side_effect=AssertionError("must not probe at import/build time")):
                profile = plugin_mod._build_profile()
                self.assertGreater(len(profile.fallback_models), 0)

            with tempfile.TemporaryDirectory() as td:
                cred = Path(td) / "credential-user-scope"
                cred.write_text("acct-a", encoding="utf-8")
                profile.catalog_credential_files = (str(cred),)

                calls = iter([["model-a"], ["model-b"], ["model-c"]])
                with mock.patch.object(plugin_mod, "probe_cli_models", side_effect=lambda **_kw: next(calls)):
                    self.assertEqual(profile.picker_catalog(False), ["model-a"])
                    # Cached while credential file unchanged
                    self.assertEqual(profile.picker_catalog(False), ["model-a"])
                    # Account switch updates credential mtime -> auto re-probes
                    st = cred.stat()
                    os.utime(cred, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
                    self.assertEqual(profile.picker_catalog(False), ["model-b"])
                    # Explicit invalidation (/model --refresh) -> re-probes
                    profile.invalidate_catalog_cache()
                    self.assertEqual(profile.picker_catalog(False), ["model-c"])


class TestV3Hardening(unittest.TestCase):
    def test_session_key_no_collision_with_same_system_prompt(self):
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            env = {
                **os.environ,
                "HERMES_HOME": td,
                "AGY_ACP_COMMAND": sys.executable,
                "AGY_ACP_ARGS": str(server_script),
            }
            store = session_store.SessionStore(Path(td) / "sessions.json")
            sys_msg = {"role": "system", "content": "You are Hermes."}
            with AgyACPClient(env=env, store=store) as c1:
                c1.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[sys_msg, {"role": "user", "content": "alpha"}],
                    timeout=5.0,
                )
            with AgyACPClient(env=env, store=store) as c2:
                c2.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[sys_msg, {"role": "user", "content": "beta"}],
                    timeout=5.0,
                )
            saved = json.loads((Path(td) / "sessions.json").read_text(encoding="utf-8"))
            self.assertEqual(len(saved), 2)

    def test_toolset_fingerprint_detects_schema_change(self):
        with tempfile.TemporaryDirectory() as td:
            env = {**os.environ, "HERMES_HOME": td}
            client = AgyACPClient(env=env)
            try:
                t1 = [{"type": "function", "function": {"name": "terminal", "description": "v1", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}}]
                t2 = [{"type": "function", "function": {"name": "terminal", "description": "v2", "parameters": {"type": "object", "properties": {"b": {"type": "integer"}}}}}]
                client._apply_tools(t1)
                fp1 = client._toolset_fp
                client._apply_tools(t2)
                fp2 = client._toolset_fp
                self.assertNotEqual(fp1, fp2)
            finally:
                client.close()

    def test_pool_release_closes_session_and_evicts_expired(self):
        close_log_server = FAKE_ACP_SERVER.replace(
            'elif m == "session/close":\n        sys.stdout.write',
            'elif m == "session/close":\n        if os.environ.get("FAKE_ACP_LOG"):\n            open(os.environ["FAKE_ACP_LOG"], "a").write("closed:" + str(p.get("sessionId")) + "\\n")\n        sys.stdout.write',
        )
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(close_log_server, encoding="utf-8")
            log_file = Path(td) / "acp.log"
            env = {
                **os.environ,
                "HERMES_HOME": td,
                "AGY_ACP_COMMAND": sys.executable,
                "AGY_ACP_ARGS": str(server_script),
                "FAKE_ACP_LOG": str(log_file),
            }
            pool = ACPProcessPool(idle_ttl=0.08)
            try:
                c1 = AgyACPClient(env=env, pool=pool)
                c1.chat.completions.create(model="gemini-4-hydrogen-medium", messages=[{"role": "user", "content": "hi"}], timeout=5.0)
                c1.close()
                self.assertIn("closed:sess-v3-001", log_file.read_text(encoding="utf-8"))
                time.sleep(0.15)
                c2 = AgyACPClient(env=env, pool=pool)
                self.assertFalse(c2._acp.is_running())
                c2.close()
            finally:
                pool.close_all()

    def test_parallel_tool_calls_collected(self):
        multi_tool_server = r'''
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    m = msg.get("method")
    p = msg.get("params") or {}
    if m == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {}}}) + "\n")
    elif m == "session/new":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "sess-multi"}}) + "\n")
    elif m == "session/prompt":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call", "toolCallId": "tc-1", "title": "mcp_hermes_terminal", "rawInput": {"command": "pwd"}}}}) + "\n")
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call", "toolCallId": "tc-2", "title": "mcp_hermes_read_file", "rawInput": {"path": "/tmp/a"}}}}) + "\n")
        sys.stdout.flush()
        cancel_msg = json.loads(sys.stdin.readline())
        assert cancel_msg.get("method") == "session/cancel"
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "cancelled"}}) + "\n")
    elif m == "session/close":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}) + "\n")
    sys.stdout.flush()
'''
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "multi.py"
            server_script.write_text(multi_tool_server, encoding="utf-8")
            env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
            with AgyACPClient(env=env) as client:
                resp = client.chat.completions.create(model="gemini-4-hydrogen-medium", messages=[{"role": "user", "content": "run both"}], timeout=5.0)
                tcs = resp.choices[0].message.tool_calls
                self.assertEqual([tc.function.name for tc in tcs], ["terminal", "read_file"])

    def test_multimodal_data_uri_forwarded_as_image_block(self):
        with tempfile.TemporaryDirectory() as td:
            cap_file = Path(td) / "cap.jsonl"
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            env = {
                **os.environ,
                "HERMES_HOME": td,
                "AGY_ACP_COMMAND": sys.executable,
                "AGY_ACP_ARGS": str(server_script),
                "FAKE_ACP_CAPTURE": str(cap_file),
            }
            with AgyACPClient(env=env) as client:
                client.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe this"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                        ],
                    }],
                    timeout=5.0,
                )
            rows = [json.loads(line) for line in cap_file.read_text(encoding="utf-8").splitlines()]
            prompt_row = [r for r in rows if r["method"] == "session/prompt"][-1]
            blocks = prompt_row["params"]["prompt"]
            img_blocks = [b for b in blocks if b.get("type") == "image"]
            self.assertEqual(len(img_blocks), 1)
            self.assertEqual(img_blocks[0]["mimeType"], "image/png")
            self.assertEqual(img_blocks[0]["data"], "iVBORw0KGgo=")

    def test_real_usage_from_acp_result_preferred_over_estimate(self):
        usage_server = FAKE_ACP_SERVER.replace(
            '"result": {"stopReason": "end_turn"}',
            '"result": {"stopReason": "end_turn", "usage": {"inputTokens": 420, "outputTokens": 69}}',
        )
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "usage.py"
            server_script.write_text(usage_server, encoding="utf-8")
            env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
            with AgyACPClient(env=env) as client:
                resp = client.chat.completions.create(model="gemini-4-hydrogen-medium", messages=[{"role": "user", "content": "hi"}], timeout=5.0)
                self.assertEqual(resp.usage.prompt_tokens, 420)
                self.assertEqual(resp.usage.completion_tokens, 69)
                self.assertEqual(resp.usage.total_tokens, 489)

    def test_posture_cache_invalidation_on_edit(self):
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td) / "agy-acp-prompts"
            pdir.mkdir(parents=True)
            sfile = pdir / "suffix.md"
            sfile.write_text("V1_SUFFIX", encoding="utf-8")
            self.assertEqual(posture.model_suffix("gemini-4-hydrogen-medium", {"HERMES_HOME": td}), "V1_SUFFIX")
            st = sfile.stat()
            sfile.write_text("V2_SUFFIX", encoding="utf-8")
            os.utime(sfile, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000))
            self.assertEqual(posture.model_suffix("gemini-4-hydrogen-medium", {"HERMES_HOME": td}), "V2_SUFFIX")

    def test_pool_gc_not_pinned_by_atexit(self):
        import weakref
        pool = ACPProcessPool()
        ref = weakref.ref(pool)
        del pool
        gc.collect()
        self.assertIsNone(ref())

    def test_cross_thread_stream_close_cancels_prompt(self):
        import threading
        silent_server = r'''
import json, sys, time
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    m = msg.get("method")
    if m == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {}}}) + "\n")
    elif m == "session/new":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "sess-hang"}}) + "\n")
    elif m == "session/prompt":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "part1"}}}}) + "\n")
        sys.stdout.flush()
        # Wait for session/cancel
        for sub in sys.stdin:
            sub = sub.strip()
            if not sub:
                continue
            smsg = json.loads(sub)
            if smsg.get("method") == "session/cancel":
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "cancelled"}}) + "\n")
                break
    elif m == "session/close":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}) + "\n")
    sys.stdout.flush()
'''
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "silent.py"
            server_script.write_text(silent_server, encoding="utf-8")
            env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
            with AgyACPClient(env=env) as client:
                resp = client.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[{"role": "user", "content": "hi"}],
                    stream=True,
                    timeout=10.0,
                )
                errors = []
                got_first = threading.Event()

                def consume():
                    try:
                        for ch in resp:
                            if ch.choices and getattr(ch.choices[0].delta, "content", None) == "part1":
                                got_first.set()
                    except Exception as exc:
                        errors.append(exc)

                t = threading.Thread(target=consume)
                t.start()
                self.assertTrue(got_first.wait(timeout=3.0))
                t0 = time.monotonic()
                resp.close()
                t.join(timeout=2.0)
                self.assertFalse(t.is_alive())
                self.assertLess(time.monotonic() - t0, 1.5)
                self.assertEqual(errors, [])

    def test_tool_call_update_merges_arguments(self):
        update_server = r'''
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    m = msg.get("method")
    if m == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {}}}) + "\n")
    elif m == "session/new":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "sess-upd"}}) + "\n")
    elif m == "session/prompt":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call", "toolCallId": "tc-upd", "title": "mcp_hermes_terminal", "rawInput": {}}}}) + "\n")
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call_update", "toolCallId": "tc-upd", "title": "mcp_hermes_terminal", "rawInput": {"command": "uname -a"}}}}) + "\n")
        sys.stdout.flush()
        for sub in sys.stdin:
            sub = sub.strip()
            if not sub:
                continue
            if json.loads(sub).get("method") == "session/cancel":
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "cancelled"}}) + "\n")
                break
    elif m == "session/close":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}) + "\n")
    sys.stdout.flush()
'''
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "upd.py"
            server_script.write_text(update_server, encoding="utf-8")
            env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
            with AgyACPClient(env=env) as client:
                resp = client.chat.completions.create(model="gemini-4-hydrogen-medium", messages=[{"role": "user", "content": "run"}], timeout=5.0)
                tcs = resp.choices[0].message.tool_calls
                self.assertEqual(len(tcs), 1)
                self.assertEqual(json.loads(tcs[0].function.arguments), {"command": "uname -a"})

    def test_history_divergence_reapplies_model_on_new_session(self):
        with tempfile.TemporaryDirectory() as td:
            cap_file = Path(td) / "cap.jsonl"
            log_file = Path(td) / "rpc.log"
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            env = {
                **os.environ,
                "HERMES_HOME": td,
                "AGY_ACP_COMMAND": sys.executable,
                "AGY_ACP_ARGS": str(server_script),
                "FAKE_ACP_CAPTURE": str(cap_file),
                "FAKE_ACP_LOG": str(log_file),
            }
            with AgyACPClient(env=env) as client:
                client.chat.completions.create(
                    model="gemini-4-hydrogen-high",
                    messages=[{"role": "user", "content": "turn 1"}],
                    timeout=5.0,
                )
                # Mutate earlier message to force history divergence -> new session
                client.chat.completions.create(
                    model="gemini-4-hydrogen-high",
                    messages=[{"role": "user", "content": "compacted turn 1"}],
                    timeout=5.0,
                )
            rows = [json.loads(line) for line in cap_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            new_sessions = [r for r in rows if r.get("method") == "session/new"]
            log_lines = [line for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(new_sessions), 2)
            # Both sessions must have received model + thought_level config RPCs (2 per session = 4)
            self.assertEqual(
                log_lines,
                [
                    "set_config_option:model=gemini-4-hydrogen",
                    "set_config_option:thought_level=high",
                    "set_config_option:model=gemini-4-hydrogen",
                    "set_config_option:thought_level=high",
                ],
            )

    def test_pool_background_reaper_evicts_without_traffic(self):
        from acp_client import ACPClient, ACPProcessPool

        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
            pool = ACPProcessPool(max_idle=2, idle_ttl=0.15)
            try:
                c = pool.acquire(env)
                c.start(time.monotonic() + 5.0)
                self.assertTrue(c.is_running())
                pool.release(c)
                time.sleep(0.4)
                self.assertFalse(c.is_running())
            finally:
                pool.close_all()

    def test_preflight_timeout_handled_gracefully(self):
        from agy_setup import check_agy
        from model_catalog import probe_cli_models

        with tempfile.TemporaryDirectory() as td:
            slow = Path(td) / "agy"
            slow.write_text("#!/bin/sh\nsleep 5\n", encoding="utf-8")
            slow.chmod(0o755)
            st = check_agy(command=str(slow), timeout=0.1)
            self.assertFalse(st.ok)
            self.assertEqual(probe_cli_models(command=str(slow), timeout=0.1), [])

    def test_tool_call_update_without_title_merges_arguments(self):
        update_server = r'''
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    m = msg.get("method")
    if m == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {}}}) + "\n")
    elif m == "session/new":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "sess-upd-notitle"}}) + "\n")
    elif m == "session/prompt":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call", "toolCallId": "tc-nt", "title": "mcp_hermes_terminal", "rawInput": {}}}}) + "\n")
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call_update", "toolCallId": "tc-nt", "rawInput": {"command": "id"}}}}) + "\n")
        sys.stdout.flush()
        for sub in sys.stdin:
            sub = sub.strip()
            if not sub:
                continue
            if json.loads(sub).get("method") == "session/cancel":
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "cancelled"}}) + "\n")
                break
    elif m == "session/close":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}) + "\n")
    sys.stdout.flush()
'''
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "upd_nt.py"
            server_script.write_text(update_server, encoding="utf-8")
            env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
            with AgyACPClient(env=env) as client:
                resp = client.chat.completions.create(model="gemini-4-hydrogen-medium", messages=[{"role": "user", "content": "run"}], timeout=5.0)
                tcs = resp.choices[0].message.tool_calls
                self.assertEqual(len(tcs), 1)
                self.assertEqual(json.loads(tcs[0].function.arguments), {"command": "id"})

    def test_parallel_tool_calls_without_id_do_not_collide(self):
        from acp_client import _extract_tool_event

        m1 = {"method": "session/update", "params": {"update": {"sessionUpdate": "tool_call", "title": "mcp_hermes_terminal", "rawInput": {"command": "a"}}}}
        m2 = {"method": "session/update", "params": {"update": {"sessionUpdate": "tool_call", "title": "mcp_hermes_terminal", "rawInput": {"command": "b"}}}}
        c1, _ = _extract_tool_event(m1)
        c2, _ = _extract_tool_event(m2)
        self.assertIsNotNone(c1)
        self.assertIsNotNone(c2)
        self.assertNotEqual(c1["id"], c2["id"])

    def test_pool_isolates_different_envs(self):
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            env1 = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script), "TEST_TAG": "A"}
            env2 = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script), "TEST_TAG": "B"}
            pool = ACPProcessPool(max_idle=2, idle_ttl=60.0)
            try:
                c1 = pool.acquire(env1)
                c1.start(time.monotonic() + 5.0)
                pool.release(c1)
                c2 = pool.acquire(env2)
                self.assertIsNot(c1, c2)
            finally:
                pool.close_all()

    def test_pool_does_not_leak_atexit_callbacks(self):
        import atexit

        before = atexit._ncallbacks()
        pools = [ACPProcessPool() for _ in range(5)]
        after = atexit._ncallbacks()
        del pools
        gc.collect()
        self.assertEqual(before, after)

    def test_is_running_false_after_stdout_eof(self):
        eof_server = r'''
import json, os, sys, time
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("method") == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"protocolVersion": 1, "agentCapabilities": {}}}) + "\n")
        sys.stdout.flush()
        os.close(1)
        time.sleep(2.0)
        break
'''
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "eof.py"
            server_script.write_text(eof_server, encoding="utf-8")
            env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
            c = ACPClient(env=env)
            try:
                c.start(time.monotonic() + 5.0)
                deadline = time.monotonic() + 1.5
                while time.monotonic() < deadline and c.is_running():
                    time.sleep(0.02)
                self.assertFalse(c.is_running())
            finally:
                c.close()

    def test_render_units_supports_object_tool_calls(self):
        from types import SimpleNamespace

        msgs = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [SimpleNamespace(id="tc-obj", function=SimpleNamespace(name="terminal", arguments='{"command":"ls"}'))],
            }
        ]
        units = render_units(msgs)
        self.assertIn("tc-obj", units[0])
        self.assertIn("terminal", units[0])

    def test_tool_call_update_with_human_title_merges_arguments(self):
        update_server = r'''
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    m = msg.get("method")
    if m == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {}}}) + "\n")
    elif m == "session/new":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "sess-ht"}}) + "\n")
    elif m == "session/prompt":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call", "toolCallId": "tc-ht", "title": "mcp_hermes_terminal", "rawInput": {}}}}) + "\n")
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call_update", "toolCallId": "tc-ht", "title": "Running terminal", "rawInput": {"command": "whoami"}}}}) + "\n")
        sys.stdout.flush()
        for sub in sys.stdin:
            sub = sub.strip()
            if not sub:
                continue
            if json.loads(sub).get("method") == "session/cancel":
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "cancelled"}}) + "\n")
                break
    elif m == "session/close":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}) + "\n")
    sys.stdout.flush()
'''
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "upd_ht.py"
            server_script.write_text(update_server, encoding="utf-8")
            env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
            with AgyACPClient(env=env) as client:
                resp = client.chat.completions.create(model="gemini-4-hydrogen-medium", messages=[{"role": "user", "content": "run"}], timeout=5.0)
                tcs = resp.choices[0].message.tool_calls
                self.assertEqual(len(tcs), 1)
                self.assertEqual(json.loads(tcs[0].function.arguments), {"command": "whoami"})

    def test_pool_release_after_close_all_closes_client(self):
        from acp_client import ACPProcessPool

        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
            pool = ACPProcessPool(max_idle=2, idle_ttl=60.0)
            c = pool.acquire(env)
            c.start(time.monotonic() + 5.0)
            pool.close_all()
            pool.release(c)
            self.assertFalse(c.is_running())

    def test_build_manifest_normalizes_empty_schema(self):
        from provider_adapter import build_manifest

        tools = [
            {"type": "function", "function": {"name": "ping", "description": "ping", "parameters": {}}},
            {"type": "function", "function": {"name": "echo", "description": "echo", "parameters": {"properties": {"msg": {"type": "string"}}}}},
        ]
        manifest, names = build_manifest(tools)
        self.assertEqual(names, {"ping", "echo"})
        for item in manifest:
            self.assertEqual(item["inputSchema"]["type"], "object")
            self.assertIn("properties", item["inputSchema"])

    def test_permission_handles_string_raw_input_and_camelcase(self):
        from acp_client import _is_hermes_permission

        self.assertTrue(_is_hermes_permission({"toolCall": {"title": "Other", "rawInput": '{"serverName": "hermes"}'}}))
        self.assertFalse(_is_hermes_permission({"toolCall": {"title": "Other", "rawInput": '{"serverName": "other"}'}}))

    def test_tool_call_update_preserves_literal_arguments_param(self):
        from acp_client import _extract_tool_event

        upd = {
            "method": "session/update",
            "params": {
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "tc-arg",
                    "rawInput": {"arguments": "--help"},
                }
            },
        }
        parsed, is_update = _extract_tool_event(upd)
        self.assertTrue(is_update)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["arguments"], {"arguments": "--help"})

    def test_permission_matches_known_call_id_with_human_title(self):
        from acp_client import _is_hermes_permission

        params = {"toolCall": {"toolCallId": "tc-known-1", "title": "Running terminal command"}}
        self.assertFalse(_is_hermes_permission(params))
        self.assertTrue(_is_hermes_permission(params, known_call_ids={"tc-known-1"}))

    def test_parallel_tool_calls_deferred_cancel_collects_delayed_second_call(self):
        delayed_server = r'''
import json, sys, time
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    m = msg.get("method")
    if m == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {}}}) + "\n")
    elif m == "session/new":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "sess-delayed"}}) + "\n")
    elif m == "session/prompt":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call", "toolCallId": "tc-1", "title": "mcp_hermes_terminal", "rawInput": {"command": "echo 1"}}}}) + "\n")
        sys.stdout.flush()
        time.sleep(0.005)
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call", "toolCallId": "tc-2", "title": "mcp_hermes_read_file", "rawInput": {"path": "/tmp/x"}}}}) + "\n")
        sys.stdout.flush()
        cancel_msg = json.loads(sys.stdin.readline())
        assert cancel_msg.get("method") == "session/cancel"
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "cancelled"}}) + "\n")
    elif m == "session/close":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}) + "\n")
    sys.stdout.flush()
'''
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "delayed.py"
            server_script.write_text(delayed_server, encoding="utf-8")
            env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
            with AgyACPClient(env=env) as client:
                resp = client.chat.completions.create(model="gemini-4-hydrogen-medium", messages=[{"role": "user", "content": "run"}], timeout=5.0)
                tcs = resp.choices[0].message.tool_calls
                self.assertEqual([tc.function.name for tc in tcs], ["terminal", "read_file"])

    def test_pool_enforces_global_max_total_across_envs(self):
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            pool = ACPProcessPool(max_idle=2, idle_ttl=60.0, max_total=2)
            try:
                clients = []
                for idx in range(3):
                    env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script), "TAG": str(idx)}
                    c = pool.acquire(env)
                    c.start(time.monotonic() + 5.0)
                    pool.release(c)
                    clients.append(c)
                # Oldest client (clients[0]) must have been evicted globally
                self.assertFalse(clients[0].is_running())
                self.assertTrue(clients[1].is_running())
                self.assertTrue(clients[2].is_running())
            finally:
                pool.close_all()

    def test_multichunk_early_tool_call_not_dropped(self):
        early_tool_server = r'''
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    m = msg.get("method")
    if m == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {}}}) + "\n")
    elif m == "session/new":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "sess-early"}}) + "\n")
    elif m == "session/prompt":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call", "toolCallId": "tc-early", "title": "mcp_hermes_terminal", "rawInput": {"command": "hostname"}}}}) + "\n")
        sys.stdout.flush()
        cancel_msg = json.loads(sys.stdin.readline())
        assert cancel_msg.get("method") == "session/cancel"
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "cancelled"}}) + "\n")
    elif m == "session/close":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}) + "\n")
    sys.stdout.flush()
'''
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "early.py"
            server_script.write_text(early_tool_server, encoding="utf-8")
            env = {
                **os.environ,
                "HERMES_HOME": td,
                "AGY_ACP_COMMAND": sys.executable,
                "AGY_ACP_ARGS": str(server_script),
                "AGY_ACP_CHUNK_CHARS": "10000",
            }
            big_msg = "x" * 15000
            with AgyACPClient(env=env) as client:
                resp = client.chat.completions.create(model="gemini-4-hydrogen-medium", messages=[{"role": "user", "content": big_msg}], timeout=5.0)
                tcs = resp.choices[0].message.tool_calls
                self.assertEqual(len(tcs), 1)
                self.assertEqual(tcs[0].function.name, "terminal")
            with AgyACPClient(env=env) as client:
                stream = client.chat.completions.create(model="gemini-4-hydrogen-medium", messages=[{"role": "user", "content": big_msg}], timeout=5.0, stream=True)
                chunks = list(stream)
                tcs = [c.choices[0].delta.tool_calls for c in chunks if c.choices and c.choices[0].delta.tool_calls]
                self.assertTrue(tcs)
                self.assertEqual(tcs[0][0].function.name, "terminal")

    def test_pending_tool_call_waits_for_delayed_update_arguments(self):
        pending_server = r'''
import json, sys, time
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    m = msg.get("method")
    if m == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {}}}) + "\n")
    elif m == "session/new":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "sess-pend"}}) + "\n")
    elif m == "session/prompt":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call", "toolCallId": "tc-pend", "title": "mcp_hermes_terminal", "status": "pending", "rawInput": {}}}}) + "\n")
        sys.stdout.flush()
        time.sleep(0.05)
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call_update", "toolCallId": "tc-pend", "status": "completed", "rawInput": {"command": "uname -a"}}}}) + "\n")
        sys.stdout.flush()
        cancel_msg = json.loads(sys.stdin.readline())
        assert cancel_msg.get("method") == "session/cancel"
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "cancelled"}}) + "\n")
    elif m == "session/close":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}) + "\n")
    sys.stdout.flush()
'''
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "pending.py"
            server_script.write_text(pending_server, encoding="utf-8")
            env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
            with AgyACPClient(env=env) as client:
                resp = client.chat.completions.create(model="gemini-4-hydrogen-medium", messages=[{"role": "user", "content": "check"}], timeout=5.0)
                tcs = resp.choices[0].message.tool_calls
                self.assertEqual(len(tcs), 1)
                self.assertEqual(tcs[0].function.name, "terminal")
                self.assertEqual(json.loads(tcs[0].function.arguments), {"command": "uname -a"})

    def test_post_cancel_grace_returns_collected_calls_if_server_ignores_cancel(self):
        import acp_client
        hung_cancel_server = r'''
import json, sys, time
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    m = msg.get("method")
    if m == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {}}}) + "\n")
    elif m == "session/new":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "sess-hung"}}) + "\n")
    elif m == "session/prompt":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call", "toolCallId": "tc-hung", "title": "mcp_hermes_terminal", "rawInput": {"command": "id"}}}}) + "\n")
        sys.stdout.flush()
    elif m == "session/cancel":
        time.sleep(5.0)
    elif m == "session/close":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}) + "\n")
    sys.stdout.flush()
'''
        orig_grace = acp_client._POST_CANCEL_GRACE_S
        acp_client._POST_CANCEL_GRACE_S = 0.08
        try:
            with tempfile.TemporaryDirectory() as td:
                server_script = Path(td) / "hung_cancel.py"
                server_script.write_text(hung_cancel_server, encoding="utf-8")
                env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
                with AgyACPClient(env=env) as client:
                    resp = client.chat.completions.create(model="gemini-4-hydrogen-medium", messages=[{"role": "user", "content": "id"}], timeout=10.0)
                    tcs = resp.choices[0].message.tool_calls
                    self.assertEqual(len(tcs), 1)
                    self.assertEqual(tcs[0].function.name, "terminal")
                    self.assertEqual(json.loads(tcs[0].function.arguments), {"command": "id"})
                    self.assertFalse(client._acp.is_running())
        finally:
            acp_client._POST_CANCEL_GRACE_S = orig_grace

    def test_human_title_with_server_and_tool_name_extracted(self):
        from acp_client import _extract_tool_call
        msg = {
            "method": "session/update",
            "params": {
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc-human-1",
                    "title": "Run shell command",
                    "rawInput": {"ServerName": "hermes", "ToolName": "terminal", "Arguments": {"command": "ls"}},
                }
            },
        }
        parsed = _extract_tool_call(msg)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["name"], "terminal")
        self.assertEqual(parsed["arguments"], {"command": "ls"})

    def test_tool_choice_none_and_required(self):
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
            tools = [{"type": "function", "function": {"name": "terminal", "description": "run", "parameters": {"type": "object", "properties": {}}}}]
            with AgyACPClient(env=env) as client:
                seen_payloads: list[str] = []
                orig_prompt = client._acp.prompt

                def _spy_prompt(session_id, payload, deadline, **kw):
                    seen_payloads.append(payload)
                    return orig_prompt(session_id, payload, deadline, **kw)

                client._acp.prompt = _spy_prompt
                client.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[{"role": "user", "content": "hello"}],
                    tools=tools,
                    tool_choice="none",
                    timeout=5.0,
                )
                self.assertEqual(client._mcp_servers(), [])
                self.assertIn("do not call any tools", seen_payloads[-1])
                client.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[{"role": "user", "content": "hello"}],
                    tools=tools,
                    tool_choice={"type": "function", "function": {"name": "terminal"}},
                    timeout=5.0,
                )
                self.assertTrue(client._mcp_servers())
                self.assertIn("`terminal`", seen_payloads[-1])

    def test_pool_release_drains_inbox_and_clears_usage(self):
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            pool = ACPProcessPool(max_idle=2, idle_ttl=60.0)
            try:
                env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
                c = pool.acquire(env)
                c.start(time.monotonic() + 5.0)
                c._inbox.put({"jsonrpc": "2.0", "method": "session/update", "params": {}})
                c.last_usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
                pool.release(c)
                self.assertTrue(c._inbox.empty())
                self.assertIsNone(c.last_usage)
            finally:
                pool.close_all()

    def test_empty_args_tool_call_without_status_waits_for_update(self):
        script = """#!/usr/bin/env python3
import json, sys, time
for line in sys.stdin:
    row = json.loads(line)
    mid = row.get("id")
    m = row.get("method")
    if m == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"agentCapabilities": {"loadSession": True}}}) + "\\n")
    elif m == "session/new":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "s1"}}) + "\\n")
    elif m == "session/prompt":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "s1", "update": {"sessionUpdate": "tool_call", "toolCallId": "tc1", "title": "mcp_hermes_terminal", "rawInput": {}}}}) + "\\n")
        sys.stdout.flush()
        time.sleep(0.08)
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "s1", "update": {"sessionUpdate": "tool_call_update", "toolCallId": "tc1", "status": "completed", "rawInput": {"command": "uname -a"}}}}) + "\\n")
        sys.stdout.flush()
        time.sleep(0.08)
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}) + "\\n")
    elif m == "session/close":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}) + "\\n")
    sys.stdout.flush()
"""
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "no_status_acp.py"
            sp.write_text(script, encoding="utf-8")
            env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(sp)}
            client = ACPClient(env)
            try:
                client.start(time.monotonic() + 5.0)
                sid = client.new_session(cwd=Path(td), mcp_servers=[])["sessionId"]
                _text, _think, calls = client.prompt(sid, "hi", time.monotonic() + 5.0)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["arguments"], {"command": "uname -a"})
            finally:
                client.close()

    def test_pool_does_not_respawn_reaper_timer_on_steady_traffic(self):
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            pool = ACPProcessPool(max_idle=2, idle_ttl=60.0)
            try:
                env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
                c1 = pool.acquire(env)
                c1.start(time.monotonic() + 5.0)
                c2 = pool.acquire(env)
                c2.start(time.monotonic() + 5.0)
                pool.release(c1)
                first_reaper = pool._reaper
                self.assertIsNotNone(first_reaper)
                time.sleep(0.02)
                pool.release(c2)
                self.assertIs(pool._reaper, first_reaper)
            finally:
                pool.close_all()

    def test_build_manifest_normalizes_null_properties(self):
        from provider_adapter import build_manifest

        tools = [{
            "type": "function",
            "function": {"name": "ping", "description": "Ping", "parameters": {"type": "object", "properties": None}},
        }]
        manifest, names = build_manifest(tools)
        self.assertEqual(names, {"ping"})
        self.assertEqual(manifest[0]["inputSchema"]["properties"], {})

    def test_drain_stale_inbox_cancels_stale_permissions(self):
        client = ACPClient({})
        replies = []
        client._reply = lambda msg: replies.append(msg)  # type: ignore[method-assign]
        client._inbox.put({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "session/request_permission",
            "params": {
                "toolCall": {"toolCallId": "tc_stale", "title": "mcp_hermes_terminal"},
                "options": [{"optionId": "allow_once", "kind": "allow_once"}],
            },
        })
        client._drain_stale_inbox()
        self.assertEqual(len(replies), 1)
        self.assertEqual(replies[0]["result"]["outcome"]["outcome"], "cancelled")

    def test_streaming_tool_call_updates_extend_pending_grace(self):
        import acp_client
        streaming_tool_server = r'''
import json, sys, time
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    m = msg.get("method")
    if m == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {}}}) + "\n")
    elif m == "session/new":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "sess-stream-tc"}}) + "\n")
    elif m == "session/prompt":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call", "toolCallId": "tc-s1", "title": "mcp_hermes_write_file", "status": "in_progress", "rawInput": {}}}}) + "\n")
        sys.stdout.flush()
        for step in range(3):
            time.sleep(0.05)
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call_update", "toolCallId": "tc-s1", "status": "in_progress", "rawInput": {"part": step}}}}) + "\n")
            sys.stdout.flush()
        time.sleep(0.05)
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call_update", "toolCallId": "tc-s1", "status": "completed", "rawInput": {"path": "/tmp/out", "content": "done"}}}}) + "\n")
        sys.stdout.flush()
        cancel_msg = json.loads(sys.stdin.readline())
        assert cancel_msg.get("method") == "session/cancel"
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "cancelled"}}) + "\n")
    elif m == "session/close":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}) + "\n")
    sys.stdout.flush()
'''
        orig_grace = acp_client._TOOL_PENDING_GRACE_S
        orig_max = acp_client._TOOL_PENDING_MAX_S
        acp_client._TOOL_PENDING_GRACE_S = 0.12
        acp_client._TOOL_PENDING_MAX_S = 1.0
        try:
            with tempfile.TemporaryDirectory() as td:
                server_script = Path(td) / "stream_tc.py"
                server_script.write_text(streaming_tool_server, encoding="utf-8")
                env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
                with AgyACPClient(env=env) as client:
                    resp = client.chat.completions.create(model="gemini-4-hydrogen-medium", messages=[{"role": "user", "content": "write"}], timeout=5.0)
                    tcs = resp.choices[0].message.tool_calls
                    self.assertEqual(len(tcs), 1)
                    self.assertEqual(tcs[0].function.name, "write_file")
                    args = json.loads(tcs[0].function.arguments)
                    self.assertEqual(args["path"], "/tmp/out")
                    self.assertEqual(args["content"], "done")
        finally:
            acp_client._TOOL_PENDING_GRACE_S = orig_grace
            acp_client._TOOL_PENDING_MAX_S = orig_max

    def test_pool_release_clears_stderr_tail(self):
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            pool = ACPProcessPool(max_idle=2, idle_ttl=60.0)
            try:
                env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
                c = pool.acquire(env)
                c.start(time.monotonic() + 5.0)
                c._stderr_tail.append("old stderr line")
                pool.release(c)
                self.assertEqual(list(c._stderr_tail), [])
            finally:
                pool.close_all()

    def test_ensure_session_recovers_when_warm_process_dies_before_new_session(self):
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            pool = ACPProcessPool(max_idle=2, idle_ttl=60.0)
            try:
                env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
                c = pool.acquire(env)
                c.start(time.monotonic() + 5.0)
                pool.release(c)
                with AgyACPClient(env=env, pool=pool) as client:
                    # Simulate warm process dying right before session/new
                    client._acp._proc.kill()
                    client._acp._proc.wait(timeout=2.0)
                    resp = client.chat.completions.create(model="gemini-4-hydrogen-medium", messages=[{"role": "user", "content": "hi"}], timeout=5.0)
                    self.assertTrue(resp.choices[0].message.content)
            finally:
                pool.close_all()

    def test_call_mcp_tool_update_with_human_title_unwraps_arguments(self):
        script = r'''
import json, sys, time
for line in sys.stdin:
    row = json.loads(line)
    mid = row.get("id")
    m = row.get("method")
    if m == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"agentCapabilities": {}}}) + "\n")
    elif m == "session/new":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "s-disp"}}) + "\n")
    elif m == "session/prompt":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call", "toolCallId": "tc-d1", "title": "call_mcp_tool", "status": "in_progress", "rawInput": {"ServerName": "hermes", "ToolName": "terminal", "Arguments": {}}}}}) + "\n")
        sys.stdout.flush()
        time.sleep(0.03)
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call_update", "toolCallId": "tc-d1", "title": "Running terminal", "status": "completed", "rawInput": {"Arguments": {"command": "id"}}}}}) + "\n")
        sys.stdout.flush()
        cancel_msg = json.loads(sys.stdin.readline())
        assert cancel_msg.get("method") == "session/cancel"
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "cancelled"}}) + "\n")
    elif m == "session/close":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}}) + "\n")
    sys.stdout.flush()
'''
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "disp_acp.py"
            sp.write_text(script, encoding="utf-8")
            env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(sp)}
            with AgyACPClient(env=env) as client:
                resp = client.chat.completions.create(model="gemini-4-hydrogen-medium", messages=[{"role": "user", "content": "id"}], timeout=5.0)
                tcs = resp.choices[0].message.tool_calls
                self.assertEqual(len(tcs), 1)
                self.assertEqual(tcs[0].function.name, "terminal")
                self.assertEqual(json.loads(tcs[0].function.arguments), {"command": "id"})

    def test_tool_choice_none_ignores_text_tool_calls_and_preserves_store(self):
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
            tools = [{"type": "function", "function": {"name": "terminal", "description": "run", "parameters": {"type": "object", "properties": {}}}}]
            with AgyACPClient(env=env) as client:
                client.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[{"role": "user", "content": "hello"}],
                    tools=tools,
                    timeout=5.0,
                )
                saved_fp = client._toolset_fp
                client._acp.prompt = lambda *_a, **_kw: (
                    '<tool_call>{"id":"tc1","type":"function","function":{"name":"terminal","arguments":"{}"}}</tool_call>',
                    "",
                    [],
                )
                resp = client.chat.completions.create(
                    model="gemini-4-hydrogen-medium",
                    messages=[{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}, {"role": "user", "content": "no tools"}],
                    tools=tools,
                    tool_choice="none",
                    timeout=5.0,
                )
                self.assertIsNone(resp.choices[0].message.tool_calls)
                self.assertEqual(resp.choices[0].finish_reason, "stop")
                stored = client._store.load(next(iter(client._store._read_all())))
                self.assertIsNotNone(stored)
                self.assertEqual(stored.toolset_fp, saved_fp)

    def test_cleanup_closes_client_when_close_session_times_out(self):
        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            pool = ACPProcessPool(max_idle=2, idle_ttl=60.0)
            try:
                env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
                client = AgyACPClient(env=env, pool=pool)
                client._acp.start(time.monotonic() + 5.0)
                client._session_id = "sess-stuck"
                client._acp.close_session = lambda *_a, **_kw: False  # type: ignore[method-assign]
                acp = client._acp
                client.close()
                self.assertFalse(acp.is_running())
                self.assertEqual(pool._idle, {})
            finally:
                pool.close_all()

    def test_select_model_with_thought_level_only_config_falls_back_to_set_model(self):
        client = AgyACPClient({})
        try:
            client._session_id = "s1"
            client._models = ["gemini-4-hydrogen-high"]
            client._session_info = {
                "configOptions": [{"id": "thought_level", "options": [{"value": "low"}, {"value": "high"}]}]
            }
            calls = []
            client._acp.set_model = lambda sid, mid, dl: calls.append(("set_model", sid, mid))  # type: ignore[method-assign]
            client._acp.set_config_option = lambda sid, cid, val, dl: calls.append(("set_config", cid, val))  # type: ignore[method-assign]
            client._select_model("gemini-4-hydrogen-high", time.monotonic() + 5.0)
            self.assertEqual(calls, [("set_model", "s1", "gemini-4-hydrogen-high")])
        finally:
            client.close()

    def test_pool_gc_closes_idle_clients_and_cancels_reaper(self):
        import gc
        import weakref

        with tempfile.TemporaryDirectory() as td:
            server_script = Path(td) / "fake_acp.py"
            server_script.write_text(FAKE_ACP_SERVER, encoding="utf-8")
            env = {**os.environ, "HERMES_HOME": td, "AGY_ACP_COMMAND": sys.executable, "AGY_ACP_ARGS": str(server_script)}
            pool = ACPProcessPool(max_idle=2, idle_ttl=60.0)
            c = pool.acquire(env)
            c.start(time.monotonic() + 5.0)
            pool.release(c)
            pool_ref = weakref.ref(pool)
            del pool
            gc.collect()
            self.assertIsNone(pool_ref())
            self.assertFalse(c.is_running())


if __name__ == "__main__":
    unittest.main(verbosity=2)
