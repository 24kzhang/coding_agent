"""离线回归测试，所有模型请求均由测试替身处理。"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import httpx
import pytest

from api.schema import ModelConfig
from backend.agents.coder import coder
from backend.agents.graph import AgentGraph
from backend.capabilities import McpServerConfig
from backend.memory import MemoryStore
from backend.tools.git import GitTool
from llm import LlmClient, LlmError, ModelStore


@pytest.fixture
def project(tmp_path):
    memory = MemoryStore(tmp_path / "memory")
    graph = AgentGraph(ModelStore(tmp_path / "models.json"), memory)
    state = {"workdir": str(tmp_path / "work"), "session_id": "test", "text": "创建脚本"}
    return graph, state


def test_responses_rejects_batch_then_replays_real_results(project, monkeypatch, tmp_path):
    graph, state = project
    client = LlmClient(ModelConfig(
        id="local", name="离线客户端", base_url="http://127.0.0.1:1/v1",
        model="local", protocol="responses",
    ))
    graph._client = lambda *_args: client
    requests = []

    def call(call_id, name, arguments):
        return {"type": "function_call", "call_id": call_id, "name": name,
                "arguments": json.dumps(arguments)}

    def respond(request):
        payload = json.loads(request.content)
        requests.append(payload)
        target = tmp_path / "work" / "main.py"
        outputs = {item["call_id"]: json.loads(item["output"]) for item in payload["input"]
                   if item.get("type") == "function_call_output"}
        names = {item["name"] for item in payload["tools"]}
        assert "write_file" in names and "finish" in names
        if len(requests) == 1:
            calls = [
                call("first", "write_file", {"path": "main.py", "content": "ready = False\n"}),
                call("invalid", "invented_tool", {}),
            ]
        elif len(requests) == 2:
            assert not target.exists()
            assert outputs["first"]["executed"] is False
            assert outputs["invalid"]["reason"] == "invalid_arguments"
            calls = [call("repair", "write_file", {"path": "main.py", "content": "ready = True\n"})]
        else:
            assert outputs["repair"]["ok"] is True
            assert {item["call_id"] for item in payload["input"] if item.get("type") == "function_call"} == set(outputs)
            assert target.read_text() == "ready = True\n"
            calls = [call("finish-id", "finish", {"summary": "已经创建脚本"})]
        return httpx.Response(200, json={"output": calls, "status": "completed"})

    transport = httpx.MockTransport(respond)
    original_client = httpx.Client
    monkeypatch.setattr("llm.client.httpx.Client", lambda **kwargs: original_client(transport=transport, **kwargs))
    result = coder(graph, state)
    assert result["coding_ok"] is True
    assert result["changes"] == ["main.py"]
    assert len(requests) == 3
    assert any((item.get("m", {}).get("data") or {}).get("call_id") == "repair"
               for item in graph.memory.read_session(state["workdir"], state["session_id"]))


@pytest.mark.parametrize("action", [
    {"tool": "write_file", "path": "out.py", "content": "x", "force": True},
    {"tool": "write_file", "path": "out.py", "content": "x" * 6_001},
    {"tool": "read_file", "path": "out.py", "start": True},
    {"tool": "read_file", "path": "out.py", "start": -1},
    {"tool": "assert_text_present", "paths": [], "texts": ["x"]},
])
def test_builtin_schema_rejects_invalid_arguments(project, action):
    graph, _ = project
    assert graph._normalize_actions([action])[0]["_error"]


def test_native_protocol_rejects_duplicate_fields_ids_and_invalid_finish():
    with pytest.raises(LlmError):
        LlmClient._tool_arguments('{"path":"old.py","path":"new.py"}')
    with pytest.raises(LlmError):
        LlmClient._tool_result([{"tool": "finish", "summary": False}], "")
    with pytest.raises(LlmError):
        LlmClient._tool_result([{"tool": "read_file"}], "", [{"id": "same"}, {"id": "same"}])


@pytest.mark.parametrize("text", [
    '调用示例：{"actions":[{"tool":"read_file","path":"main.py"}]}。',
    '调用示例：\n```xml\n<longcat_tool_call>list_files</longcat_tool_call>\n```',
])
def test_quoted_tool_examples_are_not_actions(text):
    client = LlmClient(ModelConfig(
        id="local", name="离线客户端", base_url="http://127.0.0.1:1/v1", model="local",
    ))
    client.chat = lambda *_args, **_kwargs: text
    with pytest.raises(LlmError):
        client.chat_json([], plain_text=True)


def test_provider_context_error_retries_with_smaller_input(project, monkeypatch):
    graph, state = project
    client = LlmClient(ModelConfig(
        id="local", name="离线客户端", base_url="http://127.0.0.1:1/v1",
        model="local", protocol="chat_completions",
    ))
    graph._call_compaction_llm = lambda *_args, **_kwargs: ("此前检查全部结束。", "离线摘要")
    requests = []

    def respond(request):
        payload = json.loads(request.content)
        requests.append(payload["messages"])
        if len(requests) == 1:
            return httpx.Response(400, json={"error": {"code": "context_length_exceeded"}})
        assert "最新要求：用中文回答" in requests[-1][-1]["content"]
        assert graph._estimate_messages_tokens(requests[-1]) < graph._estimate_messages_tokens(requests[0])
        return httpx.Response(200, json={"choices": [{"message": {"content": "本地测试通过"}}]})

    transport = httpx.MockTransport(respond)
    original_client = httpx.Client
    monkeypatch.setattr("llm.client.httpx.Client", lambda **kwargs: original_client(transport=transport, **kwargs))
    assert graph._model_text(state, "answer", client, [
        {"role": "system", "content": "整理项目状态"},
        {"role": "user", "content": "原始上下文\n" + "旧工具状态。" * 2_000 + "\n最新要求：用中文回答"},
    ]) == "本地测试通过"
    assert len(requests) == 2


def test_mcp_checks_nested_schema_before_dispatch_and_does_not_replay_timeout(project):
    graph, state = project
    calls = []

    def remote(_config, _workdir, tool, arguments):
        calls.append((tool, arguments))
        raise TimeoutError("模拟远端超时")

    graph.mcp_client = SimpleNamespace(call_tool=remote)
    config = McpServerConfig(id="local", command="unused")
    descriptor = {
        "action": "mcp__local__lookup", "name": "lookup", "server_id": config.id,
        "input_schema": {
            "type": "object", "required": ["filter"], "additionalProperties": False,
            "properties": {"filter": {"$ref": "#/$defs/filter"}},
            "$defs": {"filter": {"type": "object", "required": ["limit"],
                                 "properties": {"limit": {"type": "integer", "minimum": 1}}}},
        },
    }
    state.update(mcp_servers=[config.model_dump()], mcp_tools=[descriptor])
    seen = set()
    invalid = {"tool": descriptor["action"], "arguments": {"filter": {"limit": "5"}}}
    actions = graph._normalize_mcp_actions([invalid], [descriptor])
    assert "filter.limit" in actions[0]["_error"]
    assert "未执行" in graph._mcp_observations(state, "answer", actions, seen)[0]
    assert not calls
    valid = {**invalid, "arguments": {"filter": {"limit": 5}}}
    actions = graph._normalize_mcp_actions([valid], [descriptor])
    assert "未确认执行结果" in graph._mcp_observations(state, "answer", actions, seen)[0]
    assert "未重复执行" in graph._mcp_observations(state, "answer", actions, seen)[0]
    assert calls == [("lookup", {"filter": {"limit": 5}})]
    descriptor["input_schema"] = {"$ref": "https://example.invalid/schema"}
    assert graph._normalize_mcp_actions([valid], [descriptor])[0]["_error"]


def test_fitting_context_never_splits_parallel_call_group(project):
    graph, _ = project
    assistant = {"role": "assistant", "content": "", "tool_calls": [
        LlmClient._native_call("a", "read_file", {"path": "a.py"}),
        LlmClient._native_call("b", "read_file", {"path": "b.py"}),
    ]}
    outputs = [{"role": "tool", "tool_call_id": "a", "content": "结果" * 5_000},
               {"role": "tool", "tool_call_id": "b", "content": "小结果"}]
    current = {"role": "user", "content": "最新用户约束"}
    messages = [{"role": "system", "content": "系统约束"}, assistant, *outputs, current]
    result = graph._fit_context_messages(messages, 300, mandatory_count=1)
    assert result == [messages[0], current]
    assert graph._estimate_messages_tokens(result) <= 300


def test_log_summary_cutoff_ignores_request_summary_and_preserves_state(project):
    graph, state = project
    memory = graph.memory
    workdir, session_id = state["workdir"], state["session_id"]
    pending = memory.append(workdir, session_id, "planner", "state", "pending_plan", "等待确认")
    for _ in range(24):
        memory.append(workdir, session_id, "planner", "event", "tool", "旧工具记录" * 80)
    memory.write_agent_summary(workdir, session_id, "planner", "旧格式请求摘要",
                               cutoff=999, metadata={"message_count": 1})
    latest = memory.maybe_compress(workdir, session_id, 1_024, agent="planner")
    assert latest and pending["id"] <= latest["cutoff"] < 999
    assert memory.state_records(workdir, session_id, "planner") == [pending]
    assert memory.latest_agent_summary(workdir, session_id, "planner", log_only=True)["id"] == latest["summary_id"]
    assert memory.maybe_compress(workdir, session_id, 1_024, agent="planner") is None
    source = memory.session_dir(workdir, session_id) / "agents" / "planner" / "log.jsonl"
    assert len(source.read_text().splitlines()) == 25


def test_log_compaction_does_not_hold_lock_during_model_request(project):
    graph, state = project
    memory = graph.memory
    workdir, session_id = state["workdir"], state["session_id"]
    for _ in range(20):
        memory.append(workdir, session_id, "coder", "event", "tool", "旧观察" * 250)
    entered, release = Event(), Event()

    def summarize(records, _previous):
        entered.set()
        assert release.wait(5)
        return f"已读取 {len(records)} 条记录"

    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(memory.maybe_compress, workdir, session_id, 1_024, agent="coder", summarize=summarize)
        try:
            assert entered.wait(5)
            new = pool.submit(memory.append, workdir, session_id, "coder", "event", "tool", "新结果").result(timeout=2)
        finally:
            release.set()
        assert pending.result(timeout=5)["cutoff"] < new["id"]
    assert new in memory.read_session(workdir, session_id)


def test_git_failure_is_not_reported_as_success(tmp_path):
    assert GitTool(str(tmp_path)).inspect("status")["ok"] is False
