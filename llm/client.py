# 作者：张又升
# 邮箱：1041586605@qq.com
# 单位：西北大学 电子信息学院(人工智能学院)

from __future__ import annotations

import base64
import json
import re
import time
import uuid
from dataclasses import dataclass
from html import unescape
from pathlib import Path
from typing import Any

import httpx

from api.schema import ModelConfig


class LlmError(RuntimeError):
    """模型调用失败时抛出的统一异常。"""


class LlmBalanceError(LlmError):
    """账户余额或额度明确不足，停止调用当前模型并尝试备用模型。"""


class LlmOutputLimitError(LlmError):
    """已付费输出达到上限，但没有产出完整结构化结果。"""


class LlmContextLimitError(LlmError):
    """供应商拒绝了超出上下文窗口的请求。"""


def unavailable_error(error: Exception) -> bool:
    """服务、认证和余额故障可换模，输出错误仍由原恢复逻辑处理。"""

    if isinstance(error, LlmBalanceError):
        return True
    if isinstance(error, LlmOutputLimitError):
        return False
    text = str(error).lower()
    markers = (
        "错误 401", "错误 403", "错误 404", "错误 405", "错误 429",
        "错误 500", "错误 502", "错误 503", "错误 504", "返回 404", "返回 405",
        "响应超时", "调用失败", "连接失败", "connecttimeout", "readtimeout",
        "接口不存在", "no endpoints", "model not found", "model is not available",
    )
    return any(marker in text for marker in markers)


@dataclass
class LlmUsage:
    """统一记录 token 用量，并拆分缓存与推理开销。"""

    prompt: int = 0
    completion: int = 0
    cached: int = 0
    cache_miss: int = 0
    reasoning: int = 0
    estimated: bool = False
    reasoning_known: bool | None = None

    def __post_init__(self) -> None:
        """完成实例创建后的字段规范化。"""
        self.prompt = max(0, self.prompt)
        self.completion = max(0, self.completion)
        self.cached = max(0, min(self.cached, self.prompt))
        self.cache_miss = min(self.prompt, max(self.cache_miss, self.prompt - self.cached))
        self.reasoning = max(0, min(self.reasoning, self.completion))
        if self.reasoning_known is None:
            self.reasoning_known = self.reasoning > 0

    @property
    def total(self) -> int:
        """返回本次模型调用总 token 数。"""

        return self.prompt + self.completion


class LlmClient:
    """OpenAI-compatible 模型客户端。

    用户可能提供 `.../openai`、`.../v1` 或完整兼容地址，因此这里会按顺序尝试
    常见的 chat completions 路径。这样不会把某个供应商的路径细节写死。
    """

    working_urls: dict[str, str] = {}

    def __init__(self, cfg: ModelConfig):
        """初始化当前对象及其运行状态。"""
        self.cfg = cfg
        self.last_usage = LlmUsage()
        self.default_effort = cfg.default_effort

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """没有分词器时的保守估算：中文约 1.6 字符/token，英文约 4 字符/token。"""
        if not text:
            return 0
        chinese = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        other = max(len(text) - chinese, 0)
        return int(chinese / 1.6 + other / 4) + 1

    def _urls(self) -> list[str]:
        """根据用户填写的 base_url 生成候选 chat completions 地址。"""

        base = self.cfg.base_url.rstrip("/")
        urls: list[str] = []
        if base.endswith("/chat/completions"):
            urls.append(base)
        if base.endswith("/v1"):
            urls.append(f"{base}/chat/completions")
        else:
            urls.append(f"{base}/v1/chat/completions")
            urls.append(f"{base}/chat/completions")
        candidates = list(dict.fromkeys(urls))
        working_url = self.working_urls.get(base)
        if working_url in candidates:
            candidates.remove(working_url)
            candidates.insert(0, working_url)
        return candidates

    def _response_urls(self) -> list[str]:
        """生成 Responses API 候选地址。"""

        base = self.cfg.base_url.rstrip("/")
        if base.endswith("/responses"):
            return [base]
        urls = [f"{base}/responses"] if base.endswith("/v1") else [
            f"{base}/v1/responses",
            f"{base}/responses",
        ]
        key = f"responses:{base}"
        working = self.working_urls.get(key)
        if working in urls:
            urls.remove(working)
            urls.insert(0, working)
        return list(dict.fromkeys(urls))

    def chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        *,
        json_mode: bool = False,
        max_tokens: int | None = None,
        effort: str | None = None,
    ) -> str:
        """按模型配置选择 Responses 或 Chat Completions。"""
        self.last_usage = LlmUsage()
        protocol = self.cfg.protocol
        if protocol == "auto":
            model = self.cfg.model.lower()
            protocol = "responses" if "deepseek" in model or "qwen3.8" in model else "chat_completions"
        if protocol == "responses":
            try:
                return self._responses(
                    messages,
                    temperature=temperature,
                    json_mode=json_mode,
                    max_tokens=max_tokens,
                    effort=effort,
                )
            except LlmError as exc:
                if self.cfg.protocol != "auto" or not any(
                    marker in str(exc) for marker in ("返回 404", "返回 405", "接口不存在")
                ):
                    raise
        return self._chat_completions(
            messages,
            temperature=temperature,
            json_mode=json_mode,
            max_tokens=max_tokens,
            effort=effort,
        )

    def chat_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        effort: str | None = None,
        force_tool: str | None = None,
        require_call: bool = False,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        """使用供应商原生函数工具，并转换为 Agent 内部动作格式。"""
        self.last_usage = LlmUsage()
        if force_tool and force_tool not in {item["name"] for item in tools}:
            raise LlmError("强制结构化函数未包含在当前工具合同中")
        protocol = self.cfg.protocol
        if protocol == "auto":
            model = self.cfg.model.lower()
            protocol = "responses" if "deepseek" in model or "qwen3.8" in model else "chat_completions"
        if protocol == "responses":
            try:
                return self._responses_tools(messages, tools, max_tokens=max_tokens, effort=effort, force_tool=force_tool, require_call=require_call, temperature=temperature)
            except LlmError as exc:
                if self.cfg.protocol != "auto" or not any(
                    marker in str(exc) for marker in ("返回 404", "返回 405", "接口不存在")
                ):
                    raise
        return self._chat_tools(messages, tools, max_tokens=max_tokens, effort=effort, force_tool=force_tool, require_call=require_call, temperature=temperature)

    @staticmethod
    def _public_tools(tools: list[dict[str, Any]], *, responses: bool) -> list[dict[str, Any]]:
        """只把名称、说明和 JSON Schema 发送给供应商。"""

        result: list[dict[str, Any]] = []
        for item in tools:
            function = {
                "name": item["name"],
                "description": item.get("description", ""),
                "parameters": item.get("parameters") or {"type": "object", "properties": {}},
            }
            result.append({"type": "function", **function} if responses else {"type": "function", "function": function})
        return result

    def _output_limit(self, requested: int | None) -> int:
        """所有协议都携带模型级上限，调用方不能绕过已配置的成本边界。"""

        return max(1, min(int(requested) if requested is not None else self.cfg.max_output_tokens, self.cfg.max_output_tokens))

    def chat_token_field(self) -> str:
        """兼容接口仍需使用供应商实际支持的输出预算字段。"""

        if self.cfg.output_token_field != "auto":
            return self.cfg.output_token_field
        return "max_completion_tokens" if "mimo" in self.cfg.model.lower() else "max_tokens"

    def effective_output_limit(self, requested: int | None, effort: str | None = None) -> int:
        """识别模型配置与中转档位共同决定的真实生成上限。"""

        limit = self._output_limit(requested)
        chosen = effort or self.default_effort
        if chosen == "inherit" or chosen not in self.cfg.efforts:
            chosen = self.cfg.default_effort
        cap = (getattr(self.cfg, "effort_budgets", {}) or {}).get(chosen)
        return min(limit, cap) if isinstance(cap, int) and cap > 0 else limit

    def recover_effort(self, requested: int) -> bool:
        """共享生成预算的档位必须扩容；真正的思考强度档位才可以降低。"""

        budgets = getattr(self.cfg, "effort_budgets", {}) or {}
        if budgets:
            candidates = [(cap, level) for level, cap in budgets.items() if level in self.cfg.efforts and cap >= requested]
            if candidates:
                self.default_effort = min(candidates)[1]
            else:
                self.default_effort = max((cap, level) for level, cap in budgets.items() if level in self.cfg.efforts)[1]
            return True
        supported = set(self.cfg.efforts)
        self.default_effort = next((level for level in ["none", "minimal", "low"] if level in supported), self.default_effort)
        return False

    @staticmethod
    def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise LlmError("模型工具参数含重复字段，未执行任何动作")
            result[key] = value
        return result

    @staticmethod
    def _reject_json_constant(_value: str) -> Any:
        raise LlmError("模型工具参数含非标准 JSON 数值，未执行任何动作")

    @classmethod
    def _strict_json(cls, value: str) -> Any:
        return json.loads(value, object_pairs_hook=cls._unique_json_object, parse_constant=cls._reject_json_constant)

    @staticmethod
    def _unwrap_json_fence(text: str) -> str:
        match = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text, re.DOTALL | re.IGNORECASE)
        return match.group(1).strip() if match else text

    @staticmethod
    def _tool_arguments(value: Any) -> dict[str, Any]:
        """兼容字符串或已解码对象，保留严格校验且不回显任何参数正文。"""

        if isinstance(value, dict):
            return value
        if not isinstance(value, str):
            raise LlmError("原生工具参数必须是 JSON 对象或对象字符串")
        try:
            result = LlmClient._strict_json(value)
        except json.JSONDecodeError as exc:
            raise LlmError(f"原生工具调用参数不是合法 JSON：{exc.msg}，位置 {exc.pos}") from exc
        if not isinstance(result, dict):
            raise LlmError("原生工具参数 JSON 顶层必须是对象")
        return result

    def _responses_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        max_tokens: int | None,
        effort: str | None,
        force_tool: str | None = None,
        require_call: bool = False,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        """整理响应协议使用的原生工具参数。"""
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "temperature": temperature,
            "input": self._normalize_messages(messages, responses=True),
            "tools": self._public_tools(tools, responses=True),
            "tool_choice": {"type": "function", "name": force_tool} if force_tool else "required" if require_call else "auto",
        }
        payload["max_output_tokens"] = self._output_limit(max_tokens)
        chosen_effort = self._effort(effort)
        if chosen_effort:
            payload["reasoning"] = {"effort": chosen_effort}
        headers = {"Authorization": f"Bearer {self.cfg.api_key}", "Content-Type": "application/json"}
        last_error = ""
        with httpx.Client(timeout=self.cfg.timeout, trust_env=False) as client:
            for url in self._response_urls():
                for attempt in range(2):
                    try:
                        response = client.post(url, headers=headers, json=payload)
                    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                        last_error = f"{url} 调用失败：{exc}"
                        if attempt == 0:
                            time.sleep(0.4)
                            continue
                        break
                    except httpx.TimeoutException as exc:
                        raise LlmError(f"{url} 模型响应超时：{type(exc).__name__}") from exc
                    except httpx.HTTPError as exc:
                        raise LlmError(f"{url} 调用失败：{type(exc).__name__}") from exc
                    if response.status_code in {404, 405}:
                        last_error = f"{url} 返回 {response.status_code}"
                        break
                    if response.status_code in {429, 500, 502, 503, 504} and attempt == 0:
                        self._sleep_retry(response.headers.get("Retry-After"))
                        continue
                    if response.status_code >= 400:
                        self._raise_http_error(response.status_code, response.text)
                    try:
                        data = response.json()
                    except (ValueError, json.JSONDecodeError) as exc:
                        raise LlmError("Responses API 没有返回合法 JSON") from exc
                    self.last_usage = self._responses_usage(data, messages)
                    self._check_completion(data)
                    actions: list[dict[str, Any]] = []
                    summary_parts: list[str] = []
                    calls: list[dict[str, Any]] = []
                    for item in data.get("output") or []:
                        if not isinstance(item, dict):
                            continue
                        if item.get("type") == "function_call":
                            arguments = self._tool_arguments(item.get("arguments", "{}"))
                            name = str(item.get("name") or "")
                            actions.append(self._native_action(name, arguments))
                            calls.append(self._native_call(item.get("call_id"), name, arguments))
                        elif item.get("type") == "message":
                            summary_parts.extend(
                                str(part.get("text") or "")
                                for part in item.get("content") or []
                                if isinstance(part, dict) and part.get("type") in {"output_text", "text"}
                            )
                    return self._tool_result(actions, "".join(summary_parts), calls)
        raise LlmError(last_error or "Responses API 接口不存在")

    def _chat_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        max_tokens: int | None,
        effort: str | None,
        force_tool: str | None = None,
        require_call: bool = False,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        """整理聊天协议使用的原生工具参数。"""
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "temperature": temperature,
            "messages": self._normalize_messages(messages, responses=False),
            "tools": self._public_tools(tools, responses=False),
            "tool_choice": {"type": "function", "function": {"name": force_tool}} if force_tool else "required" if require_call else "auto",
        }
        payload[self.chat_token_field()] = self._output_limit(max_tokens)
        payload.update(self._chat_reasoning(effort))
        if self.cfg.stream_tools:
            payload.update(stream=True, stream_options={"include_usage": True})
        headers = {"Authorization": f"Bearer {self.cfg.api_key}", "Content-Type": "application/json"}
        last_error = ""
        with httpx.Client(timeout=self.cfg.timeout, trust_env=False) as client:
            for url in self._urls():
                try:
                    if self.cfg.stream_tools:
                        with client.stream("POST", url, headers=headers, json=payload) as stream:
                            if stream.status_code >= 400:
                                stream.read()
                                response = stream
                            else:
                                response = httpx.Response(stream.status_code, json=self._stream_tool_data(stream))
                    else:
                        response = client.post(url, headers=headers, json=payload)
                except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                    last_error = f"{url} 调用失败：{exc}"
                    continue
                except httpx.TimeoutException as exc:
                    raise LlmError(f"{url} 模型响应超时：{type(exc).__name__}") from exc
                except httpx.HTTPError as exc:
                    raise LlmError(f"{url} 调用失败：{type(exc).__name__}") from exc
                if response.status_code in {404, 405}:
                    last_error = f"{url} 返回 {response.status_code}"
                    continue
                if response.status_code >= 400:
                    self._raise_http_error(response.status_code, response.text)
                try:
                    data = response.json()
                    message = data["choices"][0]["message"]
                except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    raise LlmError("Chat Completions 没有返回合法工具响应") from exc
                self.last_usage = self._usage(data, messages)
                self._check_completion(data)
                actions: list[dict[str, Any]] = []
                calls: list[dict[str, Any]] = []
                raw_calls = message.get("tool_calls") or []
                if not isinstance(raw_calls, list):
                    raise LlmError("原生工具调用必须是列表")
                for call in raw_calls:
                    if not isinstance(call, dict) or call.get("type", "function") != "function":
                        raise LlmError("模型返回了无效的原生函数调用")
                    function = call.get("function")
                    if not isinstance(function, dict):
                        raise LlmError("原生工具调用缺少函数对象")
                    try:
                        arguments = self._tool_arguments(function.get("arguments", "{}"))
                    except LlmError as exc:
                        if self.last_usage.completion >= int(self.effective_output_limit(max_tokens, effort) * 0.95):
                            raise LlmOutputLimitError("原生工具参数在有效生成预算处未完成，未执行任何动作") from exc
                        raise
                    name = str(function.get("name") or "")
                    actions.append(self._native_action(name, arguments))
                    calls.append(self._native_call(call.get("id"), name, arguments))
                return self._tool_result(
                    actions, self._content_text(message.get("content") or ""), calls,
                    reasoning=message.get("reasoning_content"),
                )
        raise LlmError(last_error or "没有可用的模型接口地址")

    def _stream_tool_data(self, response: httpx.Response) -> dict[str, Any]:
        """收齐流式原生调用后再交给同一参数校验，推理正文不进入日志。"""

        if "text/event-stream" not in response.headers.get("content-type", ""):
            response.read()
            return response.json()
        calls: dict[int, dict[str, Any]] = {}
        content: list[str] = []
        reasoning: list[str] = []
        usage = None
        finished = None
        deadline = time.monotonic() + self.cfg.timeout
        for line in response.iter_lines():
            if time.monotonic() > deadline:
                raise LlmError("模型响应超时：流式工具生成超过总时长")
            if not line.startswith("data:"):
                continue
            value = line[5:].strip()
            if value == "[DONE]":
                break
            if not value:
                continue
            try:
                item = json.loads(value)
            except (ValueError, json.JSONDecodeError) as exc:
                raise LlmError("模型流式工具响应不是合法 JSON") from exc
            if item.get("error"):
                self._raise_http_error(502, json.dumps(item["error"], ensure_ascii=False))
            if isinstance(item.get("usage"), dict):
                usage = item["usage"]
            for choice in item.get("choices") or []:
                if choice.get("index", 0) != 0:
                    continue
                delta = choice.get("delta") or {}
                if isinstance(delta.get("content"), str):
                    content.append(delta["content"])
                thought = delta.get("reasoning_content", delta.get("reasoning"))
                if isinstance(thought, str):
                    reasoning.append(thought)
                for call in delta.get("tool_calls") or []:
                    index = int(call.get("index", 0))
                    current = calls.setdefault(index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    if call.get("id"):
                        current["id"] = str(call["id"])
                    function = call.get("function") or {}
                    current["function"]["name"] += str(function.get("name") or "")
                    current["function"]["arguments"] += str(function.get("arguments") or "")
                if choice.get("finish_reason"):
                    finished = choice["finish_reason"]
        message: dict[str, Any] = {"role": "assistant", "content": "".join(content), "tool_calls": [calls[index] for index in sorted(calls)]}
        if reasoning:
            message["reasoning_content"] = "".join(reasoning)
        data = {"choices": [{"message": message, "finish_reason": finished}]}
        if usage is not None:
            data["usage"] = usage
        if finished is None:
            raise LlmError("模型流式工具响应缺少结束标记，未执行任何动作")
        return data

    @staticmethod
    def _native_action(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """原生调用的工具名称来自协议字段，MCP 参数保持原始结构。"""

        if name.startswith("mcp__"):
            return {"tool": name, "arguments": arguments}
        if not isinstance(arguments, dict) or "tool" in arguments:
            raise LlmError("原生工具调用参数必须是对象，且不得覆盖工具名称")
        return {"tool": name, **arguments}

    @staticmethod
    def _native_call(call_id: Any, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": str(call_id or f"call_{uuid.uuid4().hex}"),
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
        }

    @staticmethod
    def _tool_result(
        actions: list[dict[str, Any]], summary: str, calls: list[dict[str, Any]] | None = None,
        *, reasoning: Any = None,
    ) -> dict[str, Any]:
        """保留供应商调用 ID，只有有效的独立完成动作可以结束阶段。"""

        finishes = [item for item in actions if item.get("tool") == "finish"]
        if finishes:
            finish = finishes[0]
            if len(finishes) != 1 or set(finish) != {"tool", "summary"} or not isinstance(finish["summary"], str) or not finish["summary"].strip():
                raise LlmError("finish 必须只提供非空字符串 summary，且每批最多一次")
        executable = [item for item in actions if item.get("tool") != "finish"]
        done = bool(finishes and not executable)
        result = {"thought": "" if done else summary, "actions": executable, "done": done,
                  "summary": finishes[0]["summary"] if done else ""}
        if calls:
            if len({call["id"] for call in calls}) != len(calls):
                raise LlmError("原生工具调用 ID 重复，未执行任何动作")
            native: dict[str, Any] = {"role": "assistant", "content": summary, "tool_calls": calls}
            if isinstance(reasoning, str):
                native["reasoning_content"] = reasoning
            result["native_message"] = native
        return result

    def _chat_completions(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        *,
        json_mode: bool = False,
        max_tokens: int | None = None,
        effort: str | None = None,
    ) -> str:
        """调用模型并返回文本内容。"""

        payload = {
            "model": self.cfg.model,
            "messages": self._normalize_messages(messages, responses=False),
            "temperature": temperature,
        }
        payload.update(self._chat_reasoning(effort))
        payload[self.chat_token_field()] = self._output_limit(max_tokens)
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }
        last_error = ""
        json_mode_rejected = False
        use_stream = "longcat" in self.cfg.model.lower()
        if use_stream:
            payload["stream"] = True
        with httpx.Client(timeout=self.cfg.timeout, trust_env=False) as client:
            for url in self._urls():
                for attempt in range(2):
                    try:
                        if use_stream:
                            with client.stream("POST", url, headers=headers, json=payload) as resp:
                                status = resp.status_code
                                if status in {404, 405}:
                                    last_error = f"{url} 返回 {status}"
                                    break
                                if status in {429, 500, 502, 503, 504} and attempt == 0:
                                    self._sleep_retry(resp.headers.get("Retry-After"))
                                    continue
                                if status == 400 and json_mode:
                                    json_mode_rejected = True
                                    last_error = f"{url} 不支持 JSON 输出模式"
                                    break
                                if status >= 400:
                                    body = resp.read().decode("utf-8", errors="replace")
                                    self._raise_http_error(status, body)
                                self.working_urls[self.cfg.base_url.rstrip("/")] = url
                                return self._stream_text(resp, messages)

                        resp = client.post(url, headers=headers, json=payload)
                        if resp.status_code in {404, 405}:
                            last_error = f"{url} 返回 {resp.status_code}"
                            break
                        if resp.status_code in {429, 500, 502, 503, 504} and attempt == 0:
                            self._sleep_retry(resp.headers.get("Retry-After"))
                            continue
                        if resp.status_code == 400 and json_mode:
                            json_mode_rejected = True
                            last_error = f"{url} 不支持 JSON 输出模式"
                            break
                        if resp.status_code >= 400:
                            self._raise_http_error(resp.status_code, resp.text)
                        self.working_urls[self.cfg.base_url.rstrip("/")] = url
                        data = resp.json()
                        self.last_usage = self._usage(data, messages)
                        self._check_completion(data)
                        content = data["choices"][0]["message"]["content"]
                        return self._content_text(content)
                    except LlmError:
                        raise
                    except (httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout) as exc:
                        raise LlmError(f"{url} 模型响应超时：{exc}") from exc
                    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
                        last_error = f"{url} 调用失败：{exc}"
                        if attempt == 0 and isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
                            time.sleep(0.4)
                            continue
                        break
        if json_mode_rejected:
            raise LlmError("模型接口不支持 JSON 输出模式")
        raise LlmError(last_error or "没有可用的模型接口地址")

    def _responses(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float,
        json_mode: bool,
        max_tokens: int | None,
        effort: str | None,
    ) -> str:
        """调用 OpenAI-compatible Responses API 并提取文本。"""

        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "input": self._normalize_messages(messages, responses=True),
            "temperature": temperature,
        }
        payload["max_output_tokens"] = self._output_limit(max_tokens)
        chosen_effort = self._effort(effort)
        if chosen_effort:
            payload["reasoning"] = {"effort": chosen_effort}
        if json_mode:
            payload["text"] = {"format": {"type": "json_object"}}
        headers = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }
        last_error = ""
        with httpx.Client(timeout=self.cfg.timeout, trust_env=False) as client:
            for url in self._response_urls():
                for attempt in range(2):
                    try:
                        response = client.post(url, headers=headers, json=payload)
                    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                        last_error = f"{url} 调用失败：{exc}"
                        if attempt == 0:
                            time.sleep(0.4)
                            continue
                        break
                    except (httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout) as exc:
                        raise LlmError(f"{url} 模型响应超时：{exc}") from exc
                    if response.status_code in {404, 405}:
                        last_error = f"{url} 返回 {response.status_code}"
                        break
                    if response.status_code in {429, 500, 502, 503, 504} and attempt == 0:
                        self._sleep_retry(response.headers.get("Retry-After"))
                        continue
                    if response.status_code >= 400:
                        self._raise_http_error(response.status_code, response.text)
                    try:
                        data = response.json()
                    except (ValueError, json.JSONDecodeError) as exc:
                        raise LlmError("Responses API 没有返回合法 JSON") from exc
                    self.working_urls[f"responses:{self.cfg.base_url.rstrip('/')}"] = url
                    self.last_usage = self._responses_usage(data, messages)
                    self._check_completion(data)
                    text = data.get("output_text")
                    if isinstance(text, str) and text:
                        return text
                    parts: list[str] = []
                    for item in data.get("output") or []:
                        if not isinstance(item, dict) or item.get("type") != "message":
                            continue
                        for part in item.get("content") or []:
                            if isinstance(part, dict) and isinstance(part.get("text"), str):
                                parts.append(part["text"])
                    if parts:
                        return "".join(parts)
                    limit = min(max_tokens or self.cfg.max_output_tokens, self.cfg.max_output_tokens)
                    if self.last_usage.completion >= int(limit * 0.95):
                        raise LlmOutputLimitError("Responses API 推理耗尽输出预算，没有产出正文")
                    raise LlmError("Responses API 响应中没有可用文本")
        raise LlmError(last_error or "Responses API 接口不存在")

    def _normalize_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        responses: bool,
    ) -> list[dict[str, Any]]:
        """把文本和本地图片引用转换为供应商内容块。"""

        normalized: list[dict[str, Any]] = []
        for message in messages:
            role = str(message.get("role") or "user")
            content = message.get("content", "")
            if responses and role == "tool":
                normalized.append({
                    "type": "function_call_output",
                    "call_id": message["tool_call_id"],
                    "output": self._content_text(content or ""),
                })
                continue
            if responses and message.get("tool_calls"):
                if content:
                    normalized.append({"role": "assistant", "content": content})
                for call in message["tool_calls"]:
                    normalized.append({
                        "type": "function_call",
                        "call_id": call["id"],
                        "name": call["function"]["name"],
                        "arguments": call["function"]["arguments"],
                    })
                continue
            if not responses and (message.get("tool_calls") or role == "tool"):
                item = {"role": role, "content": self._content_text(content or "")}
                if role == "assistant":
                    item["tool_calls"] = message["tool_calls"]
                    if "reasoning_content" in message:
                        item["reasoning_content"] = message["reasoning_content"]
                elif role == "tool":
                    item["tool_call_id"] = str(message.get("tool_call_id") or "")
                normalized.append(item)
                continue
            if isinstance(content, str):
                normalized.append({"role": role, "content": content})
                continue
            if not isinstance(content, list):
                normalized.append({"role": role, "content": str(content)})
                continue
            parts: list[dict[str, Any]] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                kind = str(part.get("type") or "")
                if kind in {"text", "input_text"}:
                    text = str(part.get("text") or "")
                    parts.append(
                        {"type": "input_text" if responses else "text", "text": text}
                    )
                elif kind in {"image", "input_image"}:
                    url = str(part.get("image_url") or "")
                    path = str(part.get("path") or "")
                    if path:
                        raw = Path(path).read_bytes()
                        mime = str(part.get("mime") or "image/png")
                        url = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
                    if not url:
                        continue
                    parts.append(
                        {"type": "input_image", "image_url": url}
                        if responses
                        else {"type": "image_url", "image_url": {"url": url}}
                    )
            normalized.append({"role": role, "content": parts})
        return normalized

    def _chat_reasoning(self, effort: str | None) -> dict[str, Any]:
        """按照供应商思考合同转换参数，文本与原生工具请求保持一致。"""

        chosen = self._effort(effort)
        if not chosen:
            return {}
        style = self.cfg.reasoning_style
        if style == "none":
            # LongCat 在未显式关闭 Thinking 时会默认进入思考模式；该模式
            # 与强制 tool_choice 不兼容，还可能吞掉整个结构化输出预算。
            # 明确发送 disabled 只改变 LongCat 的供应商协议，不影响其他模型。
            if "longcat" in self.cfg.model.lower():
                return {"thinking": {"type": "disabled"}}
            return {}
        if style == "effort":
            return {"reasoning_effort": chosen}
        if style in {"thinking", "both"}:
            fields = {"thinking": {"type": "disabled" if chosen in {"none", "disabled"} else "enabled"}}
            if style == "both":
                fields["reasoning_effort"] = chosen
            return fields
        name = self.cfg.model.lower()
        if "mimo" in name:
            return {"thinking": {"type": "disabled" if chosen == "none" else "enabled"}}
        fields: dict[str, Any] = {"reasoning_effort": chosen}
        if "deepseek" in name or "glm-" in name:
            fields["thinking"] = {"type": "disabled" if chosen == "none" else "enabled"}
        return fields

    def _effort(self, value: str | None) -> str:
        """计算本次请求使用的思考等级。"""
        chosen = value or self.default_effort
        if chosen == "inherit":
            chosen = self.cfg.default_effort
        chosen = chosen if chosen in self.cfg.efforts else self.cfg.default_effort
        if self.cfg.effort_map:
            return self.cfg.effort_map.get(chosen, chosen)
        if "mimo" in self.cfg.model.lower():
            return "none" if chosen == "none" else "high"
        if "glm-5.3" in self.cfg.model.lower():
            return {"none": "low", "minimal": "low", "medium": "high"}.get(chosen, chosen)
        if "deepseek" in self.cfg.model.lower():
            return {"minimal": "low", "medium": "high"}.get(chosen, chosen)
        return chosen

    def _raise_http_error(self, status: int, body: str) -> None:
        """分类供应商错误并保证密钥不会通过错误正文进入日志。"""

        safe = body[:500]
        if self.cfg.api_key:
            safe = safe.replace(self.cfg.api_key, "[密钥已脱敏]")
        lower = safe.lower()
        if status in {400, 413, 422} and any(marker in lower for marker in (
            "context_length_exceeded", "context_window_exceeded", "maximum context length",
            "context window exceeded", "上下文长度超限",
        )):
            raise LlmContextLimitError("供应商报告输入超出模型上下文窗口")
        balance_markers = (
            "insufficient balance",
            "insufficient quota",
            "balance_not_enough",
            "余额不足",
            "额度不足",
            "账户余额",
        )
        if status == 402 or any(marker in lower for marker in balance_markers):
            raise LlmBalanceError("模型账户余额或额度不足，当前模型不可用")
        raise LlmError(f"模型接口错误 {status}: {safe}")

    def _responses_usage(
        self,
        data: dict[str, Any],
        messages: list[dict[str, Any]],
    ) -> LlmUsage:
        """解析响应协议返回的用量信息。"""
        usage = data.get("usage") or {}
        prompt = int(usage.get("input_tokens") or 0)
        completion = int(usage.get("output_tokens") or 0)
        input_details = usage.get("input_tokens_details") or {}
        output_details = usage.get("output_tokens_details") or {}
        cached = int(
            input_details.get("cached_tokens")
            or usage.get("prompt_cache_hit_tokens")
            or 0
        )
        cache_miss = int(
            usage.get("prompt_cache_miss_tokens")
            or max(prompt - cached, 0)
        )
        reasoning = int(output_details.get("reasoning_tokens") or 0)
        if prompt or completion:
            return LlmUsage(
                prompt=prompt,
                completion=completion,
                cached=min(cached, prompt),
                cache_miss=min(cache_miss, prompt),
                reasoning=min(reasoning, completion),
                reasoning_known=output_details.get("reasoning_tokens") is not None,
            )
        estimated_prompt = self.estimate_tokens(self._messages_text(messages))
        return LlmUsage(
            prompt=estimated_prompt,
            completion=self.estimate_tokens(str(data.get("output_text") or data.get("output") or "")),
            cache_miss=estimated_prompt,
            estimated=True,
        )

    @staticmethod
    def _check_completion(data: dict[str, Any]) -> None:
        """供应商明确报告截断时，部分正文不能伪装成完整结果。"""

        reason = (data.get("incomplete_details") or {}).get("reason")
        choices = data.get("choices") or []
        length_stop = any(isinstance(item, dict) and item.get("finish_reason") in {"length", "max_tokens"} for item in choices)
        if reason in {"max_output_tokens", "max_tokens"} or length_stop:
            raise LlmOutputLimitError("供应商报告输出预算耗尽，响应尚未完成")
        if reason in {"context_length_exceeded", "context_window_exceeded"}:
            raise LlmContextLimitError("供应商报告输入超出模型上下文窗口")
        if data.get("status") in {"incomplete", "failed", "cancelled"} or any(
            isinstance(item, dict) and item.get("finish_reason") == "content_filter" for item in choices
        ):
            raise LlmError("供应商未完整返回响应，未执行任何工具动作")

    @staticmethod
    def _messages_text(messages: list[dict[str, Any]]) -> str:
        """提取消息列表中的可读文本。"""
        parts: list[str] = []
        for message in messages:
            content = message.get("content", "")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                parts.extend(
                    str(item.get("text") or "")
                    for item in content
                    if isinstance(item, dict)
                )
        return "\n".join(parts)

    @staticmethod
    def _sleep_retry(value: str | None) -> None:
        """按服务端 Retry-After 做一次有上限的短退避。"""

        try:
            retry_after = min(float(value or "0.6"), 3.0)
        except ValueError:
            retry_after = 0.6
        time.sleep(max(retry_after, 0.1))

    def _stream_text(self, response: httpx.Response, messages: list[dict[str, Any]]) -> str:
        """读取 OpenAI-compatible SSE 分片并拼成普通文本。"""

        content_type = response.headers.get("content-type", "").lower()
        if "text/event-stream" not in content_type:
            data = json.loads(response.read())
            self.last_usage = self._usage(data, messages)
            return self._content_text(data["choices"][0]["message"]["content"])

        parts: list[str] = []
        usage_data: dict[str, Any] = {}
        deadline = time.monotonic() + max(self.cfg.timeout * 2, 300)
        text_size = 0
        length_stop = False
        for raw_line in response.iter_lines():
            if time.monotonic() > deadline:
                raise LlmError("模型流式响应超过总时长上限")
            line = raw_line.strip()
            if not line or line.startswith(":"):
                continue
            payload = line[5:].strip() if line.startswith("data:") else line
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(chunk.get("usage"), dict):
                usage_data = chunk
            choices = chunk.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                continue
            choice = choices[0]
            length_stop = length_stop or choice.get("finish_reason") in {"length", "max_tokens"}
            source = choice.get("delta") or choice.get("message") or {}
            if isinstance(source, dict):
                content = source.get("content")
                if content is not None and content != "":
                    piece = self._content_text(content)
                    parts.append(piece)
                    text_size += len(piece)
                    if text_size > 100_000:
                        raise LlmError("模型流式响应正文超过 100000 字符上限")
        text = "".join(parts)
        usage_source = usage_data or {"choices": [{"message": {"content": text}}]}
        self.last_usage = self._usage(usage_source, messages)
        if length_stop:
            raise LlmOutputLimitError("模型流式响应输出预算耗尽，正文尚未完成")
        if not text:
            raise LlmError("模型流式响应中没有可用的文本 content")
        return text

    def chat_json(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        *,
        plain_text: bool = False,
        max_tokens: int | None = None,
        structured_tools: bool = False,
    ) -> dict[str, Any]:
        """返回结构化对象，并兼容 JSON 代码块与 LongCat 原生工具标签。"""

        if structured_tools and "tools" in self.cfg.capabilities:
            spec = {"name": "return_json", "description": "返回调用方要求的完整 JSON 对象，不执行文件或命令操作。",
                    "parameters": {"type": "object", "properties": {"result": {"type": "object", "additionalProperties": True}},
                                   "required": ["result"], "additionalProperties": False}}
            instruction = {"role": "system", "content": "本次只调用 return_json，把原始要求的完整对象放进 result 参数；不要输出 JSON 正文或解释，不改变原始字段合同。"}
            try:
                result = self.chat_tools([*messages, instruction], [spec], max_tokens=max_tokens, force_tool="return_json", temperature=temperature)
            except LlmError as exc:
                # LongCat 的 Thinking 模式拒绝强制 tool_choice 时，保留同一
                # 请求合同，改用普通 JSON 文本协议。其他工具错误继续上抛，
                # 避免把真正的结构化响应缺陷伪装成成功。
                error_text = str(exc).lower()
                if "thinking mode does not support this tool_choice" not in error_text:
                    raise
                text_instruction = {
                    "role": "system",
                    "content": "工具调用不可用，请直接输出原始要求的完整 JSON 对象，不要输出 Markdown、解释或额外字段。",
                }
                return self.chat_json(
                    [*messages, text_instruction],
                    temperature=temperature,
                    plain_text=True,
                    max_tokens=max_tokens,
                    structured_tools=False,
                )
            actions = result.get("actions") or []
            if not actions:
                text = self._unwrap_json_fence(str(result.get("summary") or "").strip())
                try:
                    plain = self._strict_json(text)
                except json.JSONDecodeError:
                    plain = None
                if isinstance(plain, dict) and plain:
                    if set(plain) == {"result"} and isinstance(plain["result"], dict):
                        return plain["result"]
                    return plain
            if len(actions) != 1 or actions[0].get("tool") != "return_json" or not isinstance(actions[0].get("result"), dict):
                if self.last_usage.completion >= int(self.effective_output_limit(max_tokens) * 0.95):
                    raise LlmOutputLimitError("结构化函数在有效生成预算处未完成，未执行任何动作")
                facts = [{"name": str(action.get("tool") or "")[:64], "keys": [str(key)[:64] for key in list(action)[:10]]} for action in actions[:3]]
                raise LlmError("结构化函数没有返回唯一的 result 对象，未执行任何动作；调用结构：" + json.dumps(facts, ensure_ascii=False))
            return actions[0]["result"]

        chat_kwargs: dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            chat_kwargs["max_tokens"] = max_tokens
        if plain_text:
            raw_text = self.chat(messages, **chat_kwargs).strip()
        else:
            try:
                raw_text = self.chat(messages, json_mode=True, **chat_kwargs).strip()
            except LlmError as exc:
                error_text = str(exc)
                unsupported_markers = ("不支持 JSON 输出模式", "'content'", "没有可用的文本 content")
                if not any(marker in error_text for marker in unsupported_markers):
                    raise
                raw_text = self.chat(messages, **chat_kwargs).strip()
        text = self._unwrap_json_fence(raw_text)
        try:
            parsed = self._strict_json(text)
        except json.JSONDecodeError:
            pass
        else:
            if not isinstance(parsed, dict):
                raise LlmError("模型 JSON 顶层必须是对象")
            return parsed
        qwen_result = self._parse_qwen_tool_calls(text)
        if qwen_result:
            return qwen_result
        dsml_result = self._parse_dsml_tool_calls(text)
        if dsml_result:
            return dsml_result
        longcat_result = self._parse_longcat_tool_calls(text)
        if longcat_result:
            return longcat_result
        candidate = self._extract_json_object(text)
        if candidate:
            text = candidate
        try:
            parsed = self._strict_json(text)
            if not isinstance(parsed, dict):
                raise LlmError("模型 JSON 顶层必须是对象")
            if candidate and ("actions" in parsed or "done" in parsed):
                raise LlmError("模型在说明文字中嵌入了工具协议，请单独返回完整的动作对象")
            return parsed
        except json.JSONDecodeError as exc:
            limit = min(max_tokens or self.cfg.max_output_tokens, self.cfg.max_output_tokens)
            if self.last_usage.completion >= int(limit * 0.95):
                raise LlmOutputLimitError("模型输出达到预算上限，未返回完整 JSON") from exc
            raise LlmError(f"模型没有返回合法 JSON：{exc}\n{text[:1000]}") from exc

    def _parse_qwen_tool_calls(self, text: str) -> dict[str, Any] | None:
        """解析 Qwen XML 工具格式；严格校验完整边界，保留代码正文缩进。"""

        start = text.find("<tool_call>")
        if start < 0:
            return None
        suffix = text[start:]
        calls = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
        if calls.sub("", suffix).strip():
            raise LlmError("XML 工具调用边界不完整，未执行任何动作")
        actions: list[dict[str, Any]] = []
        for call in calls.finditer(suffix):
            body = call.group(1)
            function = re.fullmatch(r"<function=([\w.-]+)>\s*(.*?)\s*</function>", body, re.DOTALL)
            if function is None:
                raise LlmError("XML 工具函数格式无效")
            name, parameters_text = function.groups()
            parameters = re.compile(r"<parameter=([\w.-]+)>(.*?)</parameter>", re.DOTALL)
            if parameters.sub("", parameters_text).strip():
                raise LlmError("XML 工具参数边界不完整")
            arguments: dict[str, Any] = {}
            for parameter in parameters.finditer(parameters_text):
                key, value = parameter.groups()
                if key in arguments:
                    raise LlmError("XML 工具参数重复")
                value = value.removeprefix("\n").removesuffix("\n")
                if key in {"expected", "max_chars", "max_results", "start", "arguments", "paths", "texts"}:
                    try:
                        parsed: Any = self._strict_json(value)
                    except json.JSONDecodeError as exc:
                        raise LlmError("XML 工具类型参数不是合法 JSON") from exc
                    arguments[key] = parsed
                else:
                    arguments[key] = value
            actions.append({"tool": name, **arguments} if name.startswith("mcp__") and "tool" not in arguments
                           else self._native_action(name, arguments))
        if not actions:
            raise LlmError("XML 没有有效工具调用")
        return self._tool_result(actions, text[:start].strip())

    def _parse_dsml_tool_calls(self, text: str) -> dict[str, Any] | None:
        """把供应商 DSML 工具标记转为同一动作协议，参数正文按语法原样保留。"""

        marker = r"[|｜]+DSML[|｜]+"
        if not re.match(rf"\s*<{marker}\s*(?:calls|tool_calls|function_calls)>", text):
            if re.search(rf"<{marker}\s*(?:calls|tool_calls|function_calls)>", text):
                raise LlmError("DSML 工具调用前存在非协议文本，请返回完整 JSON 或纯 DSML；未执行任何动作")
            return None
        outer = re.fullmatch(rf"\s*<{marker}\s*(calls|tool_calls|function_calls)>\s*(.*?)\s*</{marker}\s*\1>\s*", text, re.DOTALL)
        if outer is None:
            raise LlmError("DSML 工具调用边界不完整，未执行任何动作")
        calls = re.compile(rf'<{marker}\s*invoke\s+name="([^\"]+)">\s*(.*?)</{marker}\s*invoke>', re.DOTALL)
        parameters = re.compile(rf'<{marker}\s*parameter\s+name="([^\"]+)"(?:\s+string="(true|false)")?>(.*?)</{marker}\s*parameter>', re.DOTALL)
        actions: list[dict[str, Any]] = []
        body = outer.group(2)
        if calls.sub("", body).strip():
            raise LlmError("DSML 工具调用含无法解析的内容，未执行任何动作")
        for call in calls.finditer(body):
            name, arguments_text = call.groups()
            if parameters.sub("", arguments_text).strip():
                raise LlmError("DSML 工具参数边界不完整，未执行任何动作")
            arguments: dict[str, Any] = {}
            for parameter in parameters.finditer(arguments_text):
                key, is_string, raw = parameter.groups()
                if key in arguments:
                    raise LlmError("DSML 工具参数重复，未执行任何动作")
                if is_string == "false":
                    try:
                        value = self._strict_json(raw)
                    except json.JSONDecodeError as exc:
                        raise LlmError("DSML 非字符串参数不是合法 JSON") from exc
                else:
                    value = raw
                arguments[key] = value
            actions.append({"tool": name, **arguments} if name.startswith("mcp__") and "tool" not in arguments
                           else self._native_action(name, arguments))
        if not actions:
            raise LlmError("DSML 没有包含有效工具动作")
        return self._tool_result(actions, "")

    def _parse_longcat_tool_calls(self, text: str) -> dict[str, Any] | None:
        """把 LongCat 原生工具标签转换为项目统一的 ReAct JSON。"""

        call_pattern = re.compile(
            r"<longcat_tool_call>\s*([^\r\n<]+)\s*(.*?)</longcat_tool_call>",
            re.DOTALL,
        )
        arg_pattern = re.compile(
            r"<longcat_arg_key>\s*(.*?)\s*</longcat_arg_key>\s*"
            r"<longcat_arg_value>\s*(.*?)\s*</longcat_arg_value>",
            re.DOTALL,
        )
        matches = list(call_pattern.finditer(text))
        if not matches:
            return None

        prefix = text[:matches[0].start()]
        suffix = text[matches[0].start():]
        if call_pattern.sub("", suffix).strip() or "```" in prefix or re.search(
            r"</?longcat_(?:tool_call|arg_key|arg_value)\b", prefix
        ):
            raise LlmError("LongCat 工具边界不完整，未执行任何动作")
        actions: list[dict[str, Any]] = []
        integer_keys = {"expected", "max_chars", "max_results", "start"}
        for match in matches:
            tool = unescape(match.group(1).strip())
            body = match.group(2)
            if arg_pattern.sub("", body).strip():
                raise LlmError("LongCat 工具参数边界不完整，未执行任何动作")
            arguments: dict[str, Any] = {}
            for arg_match in arg_pattern.finditer(body):
                key = unescape(arg_match.group(1).strip())
                if key in arguments or key == "tool":
                    raise LlmError("LongCat 工具参数重复或覆盖工具名称，未执行任何动作")
                value: Any = unescape(arg_match.group(2).strip())
                if key in integer_keys and not tool.startswith("mcp__"):
                    try:
                        value = int(value)
                    except ValueError:
                        pass
                arguments[key] = value
            if tool == "done":
                tool = "finish"
                if "content" in arguments and "summary" not in arguments:
                    arguments["summary"] = arguments.pop("content")
            actions.append({"tool": tool, **arguments})
        thought = prefix.strip() or "模型返回 LongCat 原生工具调用。"
        return {**self._tool_result(actions, thought), "thought": thought}

    def _content_text(self, content: Any) -> str:
        """把兼容接口返回的 content 统一转换为纯文本。"""

        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            if parts:
                return "".join(parts)
        raise LlmError("模型响应中没有可用的文本 content")

    def _extract_json_object(self, text: str) -> str:
        """提取唯一合法的完整对象，不从截断对象内部抢救出可执行动作。"""

        start = -1
        depth = 0
        in_string = False
        escaped = False
        candidates: list[str] = []
        for index, char in enumerate(text):
            if start < 0:
                if char == "{":
                    start = index
                    depth = 1
                continue
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : index + 1]
                    try:
                        parsed = json.loads(candidate)
                    except json.JSONDecodeError:
                        parsed = None
                    if isinstance(parsed, dict):
                        candidates.append(candidate)
                    start = -1
        return candidates[0] if start < 0 and len(candidates) == 1 else ""

    def test(self) -> dict[str, Any]:
        """用于前端设置页的连通性测试。"""
        text = self.chat(
            [
                {"role": "system", "content": "你只回答中文。"},
                {"role": "user", "content": "请只回复：连通成功"},
            ],
            temperature=0,
        )
        return {"ok": "连通" in text or "成功" in text, "reply": text, "tokens": self.last_usage.total}

    def _usage(self, data: dict[str, Any], messages: list[dict[str, Any]]) -> LlmUsage:
        """从模型响应中读取 usage；没有 usage 时用文本长度估算。"""

        usage = data.get("usage") or {}
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        prompt_details = usage.get("prompt_tokens_details") or {}
        completion_details = usage.get("completion_tokens_details") or {}
        cached = int(
            usage.get("prompt_cache_hit_tokens")
            or prompt_details.get("cached_tokens")
            or 0
        )
        cache_miss = int(
            usage.get("prompt_cache_miss_tokens")
            or max(prompt - cached, 0)
        )
        reasoning = int(completion_details.get("reasoning_tokens") or 0)
        if prompt or completion:
            return LlmUsage(
                prompt=prompt,
                completion=completion,
                cached=min(cached, prompt),
                cache_miss=min(cache_miss, prompt),
                reasoning=min(reasoning, completion),
                reasoning_known=completion_details.get("reasoning_tokens") is not None,
            )
        prompt_text = self._messages_text(messages)
        completion_text = json.dumps(data.get("choices", []), ensure_ascii=False)
        estimated_prompt = self.estimate_tokens(prompt_text)
        return LlmUsage(
            prompt=estimated_prompt,
            completion=self.estimate_tokens(completion_text),
            cache_miss=estimated_prompt,
            estimated=True,
        )
