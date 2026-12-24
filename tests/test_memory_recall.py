"""验证记忆压缩后使用压缩记忆、保留原记忆、角色间询问及一次性历史回查会话。"""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from api.schema import ModelConfig
from backend.agents.answer import answer
from backend.agents.coder import coder
from backend.agents.graph import AgentGraph
from backend.memory import MemoryStore
from llm import LlmClient, ModelStore


def _model_store(path: Path) -> ModelStore:
    """构建带独立角色模型和 compact 模型的离线测试配置。"""

    profiles = {
        name: {"model_id": f"{name}-model", "effort": "inherit"}
        for name in ("manager", "planner", "coder", "verifier", "answer", "doc", "compact")
    }
    models = [
        {
            "id": f"{name}-model",
            "name": f"隔离-{name}",
            "base_url": "http://127.0.0.1:18900/v1",
            "api_key": f"test-{name}-key-123456",
            "model": f"model-{name}",
            "ctx": 8192,
            "protocol": "chat_completions",
        }
        for name in profiles
    ]
    data = {
        "models": models,
        "agent_models": {name: profile["model_id"] for name, profile in profiles.items()},
        "agent_profiles": profiles,
    }
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return ModelStore(path)


def _snapshot_tree(root: Path) -> dict[str, bytes]:
    """记录记忆目录下全部文件与字节内容，用于断言一次性会话零持久化。"""

    if not root.exists():
        return {}
    return {
        item.relative_to(root).as_posix(): item.read_bytes()
        for item in sorted(root.rglob("*"))
        if item.is_file()
    }


def test_request_compaction_uses_compressed_summary_and_archives_raw_messages(tmp_path) -> None:
    """请求级压缩后对话改用压缩摘要，同时完整归档原始消息且不污染活动视图。"""

    memory = MemoryStore(tmp_path / "memory")
    models = _model_store(tmp_path / "models.json")
    workdir = str(tmp_path / "project")
    graph = AgentGraph(models, memory)
    graph._call_compaction_llm = lambda *_args, **_kwargs: (
        "USER_CONTEXT：构建后端服务。\nCOMPLETED：已检查基础目录。",
        "compact-model",
    )
    state = {"workdir": workdir, "session_id": "req-compact", "model_id": None}
    secret = "test-coder-key-123456"
    messages = [
        {"role": "system", "content": "你是 Coding 智能体。"},
        {"role": "user", "content": "任务目标：构建后端服务"},
        {"role": "assistant", "content": f"早期关键细节：RETRY_BACKOFF_MS=2750；密钥={secret}；" + ("过程记录。" * 1_500)},
        {"role": "user", "content": "请继续实现下一步"},
    ]
    compacted, detail = graph._maybe_compact_messages(
        state,
        "coder",
        messages,
        type("Client", (), {"cfg": type("Cfg", (), {"ctx": 4096, "id": "coder-model"})()})(),
        output_limit=1_024,
    )

    assert detail is not None
    # 对话过程中使用压缩后的记忆，原超长消息不再留在活动上下文中。
    assert any(item.get("_memory_summary") == "request" for item in compacted)
    assert all("RETRY_BACKOFF_MS=2750" not in str(item.get("content")) for item in compacted)

    # 原记忆完整归档在 agents/coder/raw.jsonl（已脱敏），且不污染 read_session 和 list_history。
    raw_file = memory.session_dir(workdir, "req-compact") / "agents" / "coder" / "raw.jsonl"
    assert raw_file.is_file()
    raw_text = raw_file.read_text(encoding="utf-8")
    assert "RETRY_BACKOFF_MS=2750" in raw_text
    assert secret not in raw_text
    assert all(rec.get("k") != "raw_archive" for rec in memory.read_session(workdir, "req-compact"))


def test_role_memory_inquiry_hits_responsible_role_without_ephemeral_lookup(tmp_path, monkeypatch) -> None:
    """工作角色缺失上下文时先询问负责角色；负责角色在压缩记忆中找到则直接返回，不开一次性查找会话。"""

    memory_root = tmp_path / "memory"
    memory = MemoryStore(memory_root)
    models = _model_store(tmp_path / "models.json")
    workdir = str(tmp_path / "project")
    session_id = "role-hit"

    # 原始记录（被压缩折叠）与压缩后的摘要（已保留端口约定）。
    old = memory.append(workdir, session_id, "planner", "plan", "draft", "旧草稿包含其他杂项" * 80)
    memory.write_agent_summary(
        workdir,
        session_id,
        "planner",
        "USER_CONTEXT：后端服务固定监听端口 8765，数据库采用 PostgreSQL。",
        cutoff=old["id"],
        context_tokens=8192,
    )

    events = []
    graph = AgentGraph(models, memory, emit=events.append)
    state = {"workdir": workdir, "session_id": session_id, "model_id": None}
    requests: list[dict] = []

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        assert payload["model"] == "model-planner"
        prompt_text = json.dumps(payload["messages"], ensure_ascii=False)
        assert "8765" in prompt_text
        assert "旧草稿包含其他杂项" not in prompt_text
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "found": True,
                                    "answer": "后端服务端口为 8765，数据库为 PostgreSQL。",
                                    "evidence": "压缩摘要：固定监听端口 8765，数据库采用 PostgreSQL",
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(respond)
    original_client = httpx.Client
    monkeypatch.setattr("llm.client.httpx.Client", lambda **kwargs: original_client(transport=transport, **kwargs))

    before = _snapshot_tree(memory_root)
    result = graph.ask_role_memory(state, "coder", "planner", "计划中约定的端口和数据库是什么？")
    after = _snapshot_tree(memory_root)

    assert result["ok"] is True
    assert result["found"] is True
    assert result["source"] == "role_memory"
    assert result["ephemeral_lookup_used"] is False
    assert result["memory_persisted"] is False
    assert "8765" in result["answer"]
    assert "PostgreSQL" in result["answer"]
    # 只向负责角色 planner 发起了一次调用，没有开启一次性历史查找会话。
    assert len(requests) == 1
    assert before == after
    assert any(event.kind == "memory_query" and event.data.get("stage") == "role_hit" for event in events)


def test_role_memory_miss_triggers_ephemeral_history_lookup_without_persisting_memory(tmp_path, monkeypatch) -> None:
    """负责角色在压缩记忆中找不到时，开启一次性临时会话检索原始历史，零持久化、不占用记忆上下文。"""

    memory_root = tmp_path / "memory"
    memory = MemoryStore(memory_root)
    models = _model_store(tmp_path / "models.json")
    workdir = str(tmp_path / "project")
    session_id = "role-miss-lookup"

    # 原始记录中包含具体参数，但压缩摘要把它们折叠省略了。
    raw_rec = memory.append(
        workdir,
        session_id,
        "planner",
        "plan",
        "draft",
        "详细约束：token_ttl_seconds=4321，CSV 导出编码必须为 GB18030，不可更改。",
    )
    for idx in range(25):
        memory.append(workdir, session_id, "planner", "event", "review", f"常规审查记录 {idx}" * 40)
    last_id = memory.latest_agent_record_id(workdir, session_id, "planner")
    memory.write_agent_summary(
        workdir,
        session_id,
        "planner",
        "USER_CONTEXT：已完成导出与认证方案规划（具体数值参数已折叠）。",
        cutoff=last_id,
        context_tokens=8192,
    )

    events = []
    graph = AgentGraph(models, memory, emit=events.append)
    state = {"workdir": workdir, "session_id": session_id, "model_id": None}
    requests: list[dict] = []

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        prompt_text = json.dumps(payload["messages"], ensure_ascii=False)
        if len(requests) == 1:
            # 阶段 1：询问 planner，仅提供压缩摘要，不包含被折叠的 4321 / GB18030。
            assert payload["model"] == "model-planner"
            assert "4321" not in prompt_text
            assert "GB18030" not in prompt_text
            reply = {
                "found": False,
                "answer": "",
                "missing_detail": "压缩摘要未保留 token_ttl_seconds 和导出编码具体值",
                "search_keywords": ["token_ttl_seconds", "GB18030"],
            }
        else:
            # 阶段 2：独立一次性历史查找会话（使用 compact 模型，独立 2 条消息，不含任何记忆上下文）。
            assert payload["model"] == "model-compact"
            assert len(payload["messages"]) == 2
            assert "ephemeral-lookup-" in prompt_text
            assert "4321" in prompt_text
            assert "GB18030" in prompt_text
            reply = {
                "found": True,
                "answer": "token_ttl_seconds 为 4321，CSV 导出编码为 GB18030。",
                "evidence_ids": [str(raw_rec["id"])],
                "note": "从 planner 原始历史记录中定位",
            }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply, ensure_ascii=False)}}]})

    transport = httpx.MockTransport(respond)
    original_client = httpx.Client
    monkeypatch.setattr("llm.client.httpx.Client", lambda **kwargs: original_client(transport=transport, **kwargs))

    before_tree = _snapshot_tree(memory_root)
    sessions_dir = memory.project_dir(workdir) / "sessions"
    before_sessions = sorted(p.name for p in sessions_dir.iterdir() if p.is_dir())

    result = graph.ask_role_memory(
        state,
        "coder",
        "planner",
        "之前计划里约定的 token_ttl_seconds 和 CSV 导出编码是什么？",
    )

    after_tree = _snapshot_tree(memory_root)
    after_sessions = sorted(p.name for p in sessions_dir.iterdir() if p.is_dir())

    assert len(requests) == 2
    assert result["ok"] is True
    assert result["found"] is True
    assert result["source"] == "ephemeral_history_lookup"
    assert result["ephemeral_lookup_used"] is True
    assert result["memory_persisted"] is False
    assert str(result["lookup_session_id"]).startswith("ephemeral-lookup-")
    assert "4321" in result["answer"]
    assert "GB18030" in result["answer"]

    # 关键约束：一次性查找会话不创建任何会话目录，不向任何记忆文件写入一个字节。
    assert before_sessions == after_sessions == [session_id]
    assert before_tree == after_tree
    assert any(event.data.get("stage") == "ephemeral_lookup_start" for event in events)
    assert any(event.data.get("stage") == "ephemeral_lookup_done" and event.data.get("found") is True for event in events)


def test_ephemeral_lookup_recovers_from_archived_raw_request_messages(tmp_path, monkeypatch) -> None:
    """请求级压缩归档到 raw.jsonl 的原始消息也能被一次性历史查找会话找回。"""

    memory_root = tmp_path / "memory"
    memory = MemoryStore(memory_root)
    models = _model_store(tmp_path / "models.json")
    workdir = str(tmp_path / "project")
    session_id = "raw-archive-lookup"

    summary = memory.write_agent_summary(
        workdir,
        session_id,
        "coder",
        "已完成早期探索，具体脚本参数见压缩摘要。",
        context_tokens=8192,
        metadata={"scope": "request", "message_count": 2},
    )
    memory.archive_raw_messages(
        workdir,
        session_id,
        "coder",
        [{"role": "assistant", "content": "实测基准：BATCH_CHUNK_SIZE=640，超过该值会 OOM。"}],
        summary_id=summary["id"],
    )

    graph = AgentGraph(models, memory)
    state = {"workdir": workdir, "session_id": session_id, "model_id": None}
    calls = {"count": 0}

    def respond(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        payload = json.loads(request.content)
        prompt_text = json.dumps(payload["messages"], ensure_ascii=False)
        if calls["count"] == 1:
            assert "640" not in prompt_text
            reply = {"found": False, "answer": "", "missing_detail": "缺少 BATCH_CHUNK_SIZE", "search_keywords": ["BATCH_CHUNK_SIZE"]}
        else:
            assert "640" in prompt_text
            reply = {"found": True, "answer": "BATCH_CHUNK_SIZE 为 640，超过该值会 OOM。", "evidence_ids": ["raw"]}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply, ensure_ascii=False)}}]})

    transport = httpx.MockTransport(respond)
    original_client = httpx.Client
    monkeypatch.setattr("llm.client.httpx.Client", lambda **kwargs: original_client(transport=transport, **kwargs))

    before = _snapshot_tree(memory_root)
    result = graph.ask_role_memory(state, "verifier", "coder", "BATCH_CHUNK_SIZE 的实测上限是多少？")
    after = _snapshot_tree(memory_root)

    assert result["found"] is True
    assert result["source"] == "ephemeral_history_lookup"
    assert "640" in result["answer"]
    assert before == after


def test_coder_invokes_ask_role_memory_tool_and_uses_recovered_fact(tmp_path, monkeypatch) -> None:
    """Coding 智能体可通过原生工具 ask_role_memory 跨角色找回缺失上下文并写入磁盘。"""

    memory_root = tmp_path / "memory"
    memory = MemoryStore(memory_root)
    models = _model_store(tmp_path / "models.json")
    workdir = str(tmp_path / "work")
    Path(workdir).mkdir(parents=True, exist_ok=True)
    session_id = "coder-recall"

    # manager 早期对话中记录了具体配置文件名，但后续被多轮对话挤出活跃窗口。
    memory.append(workdir, session_id, "user", "input", "message", "请把服务配置写入 custom_port.json，端口设为 9191。")
    for idx in range(15):
        memory.append(workdir, session_id, "user", "input", "message", f"后续讨论轮次 {idx}")
        memory.append(workdir, session_id, "manager", "final", "result", f"收到轮次 {idx}")
    memory.write_agent_summary(workdir, session_id, "manager", "用户希望生成服务配置文件。", cutoff=10, context_tokens=8192)

    graph = AgentGraph(models, memory)
    coder_client = LlmClient(
        ModelConfig(
            id="coder-responses",
            name="离线编程",
            base_url="http://127.0.0.1:18900/v1",
            model="model-coder-responses",
            protocol="responses",
        )
    )
    graph._client = lambda *_args: coder_client
    state = {"workdir": workdir, "session_id": session_id, "text": "写入服务配置文件"}

    coder_turns = {"n": 0}
    recall_calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if request.url.path.endswith("/responses"):
            coder_turns["n"] += 1
            names = {item["name"] for item in payload["tools"]}
            assert "ask_role_memory" in names
            if coder_turns["n"] == 1:
                calls = [
                    {
                        "type": "function_call",
                        "call_id": "recall-1",
                        "name": "ask_role_memory",
                        "arguments": json.dumps(
                            {
                                "target_role": "manager",
                                "question": "用户首轮要求写入哪个配置文件以及端口是多少？",
                                "keywords": ["custom_port.json", "端口"],
                            },
                            ensure_ascii=False,
                        ),
                    }
                ]
            elif coder_turns["n"] == 2:
                outputs = {
                    item["call_id"]: json.loads(item["output"])
                    for item in payload["input"]
                    if item.get("type") == "function_call_output"
                }
                assert outputs["recall-1"]["found"] is True
                assert outputs["recall-1"]["source"] == "ephemeral_history_lookup"
                assert "9191" in outputs["recall-1"]["answer"]
                calls = [
                    {
                        "type": "function_call",
                        "call_id": "write-1",
                        "name": "write_file",
                        "arguments": json.dumps(
                            {"path": "custom_port.json", "content": '{"port": 9191}\n'},
                            ensure_ascii=False,
                        ),
                    }
                ]
            else:
                calls = [
                    {
                        "type": "function_call",
                        "call_id": "finish-1",
                        "name": "finish",
                        "arguments": json.dumps({"summary": "已按历史要求写入 custom_port.json"}, ensure_ascii=False),
                    }
                ]
            return httpx.Response(200, json={"output": calls, "status": "completed"})

        # chat_completions 用于 Stage 1 (manager) 和 Stage 2 (compact 一次性查找会话)
        recall_calls.append(payload["model"])
        if payload["model"] == "model-manager":
            reply = {"found": False, "answer": "", "missing_detail": "首轮消息已不在活跃对话窗口", "search_keywords": ["custom_port.json", "9191"]}
        else:
            assert payload["model"] == "model-compact"
            assert "custom_port.json" in json.dumps(payload["messages"], ensure_ascii=False)
            reply = {"found": True, "answer": "配置文件为 custom_port.json，端口为 9191。", "evidence_ids": ["1"]}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply, ensure_ascii=False)}}]})

    transport = httpx.MockTransport(respond)
    original_client = httpx.Client
    monkeypatch.setattr("llm.client.httpx.Client", lambda **kwargs: original_client(transport=transport, **kwargs))

    result = coder(graph, state)

    assert result["coding_ok"] is True
    assert result["changes"] == ["custom_port.json"]
    assert json.loads((Path(workdir) / "custom_port.json").read_text(encoding="utf-8")) == {"port": 9191}
    assert recall_calls == ["model-manager", "model-compact"]
    sessions_dir = memory.project_dir(workdir) / "sessions"
    assert [p.name for p in sessions_dir.iterdir() if p.is_dir()] == [session_id]


def test_model_json_model_text_and_answer_support_ask_role_memory(tmp_path, monkeypatch) -> None:
    """结构化节点、文本节点与答疑节点均可在缺失上下文时发起 ask_role_memory 后恢复原输出合同。"""

    memory = MemoryStore(tmp_path / "memory")
    models = _model_store(tmp_path / "models.json")
    workdir = str(tmp_path / "project")
    session_id = "optional-recall"
    memory.write_agent_summary(workdir, session_id, "planner", "主配色为 #1E40AF。", cutoff=1, context_tokens=8192)

    graph = AgentGraph(models, memory)
    state = {"workdir": workdir, "session_id": session_id, "text": "主配色是什么？"}
    recall_log = []

    def fake_recall(current_state, requester, target_role, question, *, keywords=None):
        recall_log.append((requester, target_role, question))
        return {
            "ok": True,
            "found": True,
            "requester": requester,
            "target_role": target_role,
            "source": "role_memory",
            "answer": "主配色为 #1E40AF。",
            "text": "向 planner 询问记忆成功：主配色为 #1E40AF。",
        }

    graph.ask_role_memory = fake_recall

    # 1. _model_json（如 verifier）先问 planner，再返回审查 JSON。
    json_turns = {"n": 0}
    verifier_client = LlmClient(models.for_agent("verifier"))

    def respond_json(request: httpx.Request) -> httpx.Response:
        json_turns["n"] += 1
        payload = json.loads(request.content)
        if json_turns["n"] == 1:
            obj = {
                "thought": "缺少主配色约束，先向 planner 询问",
                "actions": [{"tool": "ask_role_memory", "target_role": "planner", "question": "主配色是什么？"}],
            }
        else:
            assert "#1E40AF" in request.content.decode("utf-8")
            obj = {"ok": True, "issues": [], "summary": "配色符合 #1E40AF"}
        if payload.get("tools"):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": f"call-{json_turns['n']}",
                                        "type": "function",
                                        "function": {
                                            "name": "return_json",
                                            "arguments": json.dumps({"result": obj}, ensure_ascii=False),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(obj, ensure_ascii=False)}}]})

    transport = httpx.MockTransport(respond_json)
    original_client = httpx.Client
    monkeypatch.setattr("llm.client.httpx.Client", lambda **kwargs: original_client(transport=transport, **kwargs))

    verdict = graph._model_json(
        state,
        "verifier",
        verifier_client,
        [{"role": "system", "content": "审查配色"}, {"role": "user", "content": "请检查配色"}],
        plain_text=True,
    )
    assert verdict["ok"] is True
    assert "#1E40AF" in verdict["summary"]

    # 2. _plain_answer（经 _model_text）先问 planner，再返回纯文本答复。
    text_turns = {"n": 0}

    def respond_text(request: httpx.Request) -> httpx.Response:
        text_turns["n"] += 1
        if text_turns["n"] == 1:
            content = json.dumps(
                {
                    "thought": "先向 planner 核实配色",
                    "actions": [{"tool": "ask_role_memory", "target_role": "planner", "question": "主配色是什么？"}],
                },
                ensure_ascii=False,
            )
        else:
            assert "#1E40AF" in request.content.decode("utf-8")
            content = "当前项目约定的主配色是 #1E40AF。"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    transport_text = httpx.MockTransport(respond_text)
    monkeypatch.setattr("llm.client.httpx.Client", lambda **kwargs: original_client(transport=transport_text, **kwargs))

    ans_state = answer(graph, state)
    assert "#1E40AF" in ans_state["final"]
    assert recall_log == [
        ("verifier", "planner", "主配色是什么？"),
        ("answer", "planner", "主配色是什么？"),
    ]


def test_ephemeral_lookup_falls_back_gracefully_when_lookup_model_unavailable(tmp_path, monkeypatch) -> None:
    """历史查找模型不可用时，仍返回有界原始历史摘录且不写入任何记忆。"""

    memory_root = tmp_path / "memory"
    memory = MemoryStore(memory_root)
    models = _model_store(tmp_path / "models.json")
    workdir = str(tmp_path / "project")
    session_id = "lookup-fallback"

    memory.append(workdir, session_id, "verifier", "test", "summary", "关键错误：SQLITE_BUSY 在并发写入第 9 次触发")
    last_id = memory.latest_agent_record_id(workdir, session_id, "verifier")
    memory.write_agent_summary(workdir, session_id, "verifier", "测试曾出现失败。", cutoff=last_id, context_tokens=8192)

    graph = AgentGraph(models, memory)
    state = {"workdir": workdir, "session_id": session_id, "model_id": None}

    transport = httpx.MockTransport(lambda _req: httpx.Response(503, json={"error": {"message": "service unavailable"}}))
    original_client = httpx.Client
    monkeypatch.setattr("llm.client.httpx.Client", lambda **kwargs: original_client(transport=transport, **kwargs))

    before = _snapshot_tree(memory_root)
    result = graph.ask_role_memory(state, "coder", "verifier", "之前测试出现的具体 SQLite 错误码是什么？", keywords=["SQLITE_BUSY"])
    after = _snapshot_tree(memory_root)

    assert result["ok"] is True
    assert result["found"] is True
    assert result["source"] == "ephemeral_history_lookup"
    assert result["fallback_used"] is True
    assert result["memory_persisted"] is False
    assert "SQLITE_BUSY" in result["answer"]
    assert before == after
