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



if __name__ == "__main__":
    unittest.main(verbosity=2)
