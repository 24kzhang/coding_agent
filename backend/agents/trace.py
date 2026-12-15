# 作者：张又升
# 邮箱：1041586605@qq.com
# 单位：西北大学 电子信息学院(人工智能学院)

"""有界保存原生工具对话，调用与返回按供应商 ID 成对保留。"""

from __future__ import annotations

import json


def message_groups(messages: list[dict]) -> list[list[dict]]:
    """按完整调用组切分消息；丢弃孤立结果和缺少结果的原生调用组。"""

    groups: list[list[dict]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        index += 1
        if message.get("role") == "tool":
            continue
        calls = message.get("tool_calls") or []
        if message.get("role") != "assistant" or not calls:
            groups.append([message])
            continue
        end = index
        while end < len(messages) and messages[end].get("role") == "tool":
            end += 1
        outputs = messages[index:end]
        index = end
        ids = [call.get("id") for call in calls]
        result_ids = [item.get("tool_call_id") for item in outputs]
        if all(ids) and len(ids) == len(set(ids)) and sorted(ids) == sorted(str(value or "") for value in result_ids):
            groups.append([message, *outputs])
    return groups


class ToolTrace:
    """滚动缓存完整调用组；未执行动作明确返回取消结果，不能伪造成功。"""

    def __init__(self, limit: int = 120_000):
        """初始化当前对象及其运行状态。"""
        self.limit = limit
        self.groups: list[list[dict]] = []
        self.pending: dict | None = None
        self.results: dict[int, dict] = {}

    def start(self, message: dict | None) -> None:
        """开始记录一组原生工具调用。"""
        self.pending = message
        self.results = {}

    def record(self, index: int, result: dict) -> None:
        """记录指定工具调用的执行结果。"""
        self.results[index] = result

    def call_id(self, index: int) -> str:
        """查找原生动作的调用标识，用于执行证据。"""
        calls = (self.pending or {}).get("tool_calls", [])
        executable = [call for call in calls if call["function"]["name"] != "finish"]
        return executable[index]["id"] if index < len(executable) else ""

    def complete(self, notes: list[str]) -> None:
        """补齐并保存当前工具调用组。"""
        if not self.pending:
            return
        group = [self.pending]
        action_index = 0
        for call in self.pending.get("tool_calls", []):
            name = call.get("function", {}).get("name")
            result = None if name == "finish" else self.results.get(action_index)
            if name != "finish":
                action_index += 1
            if result is None:
                result = {"ok": False, "executed": False, "reason": "cancelled",
                          "text": "本批中止或需要修订，本动作未执行。", "note": notes[-1][:300] if notes else ""}
            content = json.dumps(result, ensure_ascii=False, default=str)
            if len(content) > 6_000:
                content = json.dumps({
                    "ok": result.get("ok"),
                    "executed": result.get("executed"),
                    "reason": result.get("reason"),
                    "outcome_unknown": result.get("outcome_unknown", False),
                    "truncated": True,
                    "text": str(result.get("text") or "")[:5_000],
                }, ensure_ascii=False)
            group.append({"role": "tool", "tool_call_id": call["id"], "content": content})
        self.groups.append(group)
        while len(self.groups) > 1 and sum(len(json.dumps(item, ensure_ascii=False)) for item in self.groups) > self.limit:
            self.groups.pop(0)
        self.pending = None
        self.results = {}

    def retain(self, messages: list[dict]) -> None:
        """应用压缩后的最近调用，避免下一步重新拼入已折叠的记录。"""

        self.groups = [group for group in message_groups(messages) if len(group) > 1]

    def messages(self) -> list[dict]:
        """按原始顺序返回缓存的工具对话消息。"""
        return [message for group in self.groups for message in group]
