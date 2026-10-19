"""训练计划领域逻辑：参数校验、规范化与预计时长计算。

数据可信边界：动作名称与 GIF 路径一律由后端依据 exerciseId 从真实数据集重新生成，
前端传入的名称/GIF 仅作展示辅助，不参与校验结论。
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import data

PLAN_VERSION = 1

# 单次动作默认耗时（秒），用于次数型动作换算
REP_SECONDS = 3

SETS_MIN, SETS_MAX = 1, 20
REPS_MIN, REPS_MAX = 1, 200
DURATION_MIN, DURATION_MAX = 1, 3600
REST_MIN, REST_MAX = 0, 600

# 字段中文名，用于错误消息
FIELD_LABELS = {
    "exerciseId": "动作编号",
    "sets": "组数",
    "reps": "每组次数",
    "durationSec": "每组时长",
    "restSec": "组间休息",
}


class PlanError(Exception):
    """计划校验失败：携带结构化错误列表。"""

    def __init__(self, errors: list[dict[str, Any]]) -> None:
        super().__init__("计划校验失败")
        self.errors = errors


def _err(index: int, field: str, message: str) -> dict[str, Any]:
    return {"index": index, "field": field, "message": message}


def _is_int(value: Any) -> bool:
    # 布尔是 int 的子类，需显式排除
    return isinstance(value, int) and not isinstance(value, bool)


def _check_range(
    index: int, field: str, value: Any, low: int, high: int, errors: list[dict[str, Any]]
) -> bool:
    label = FIELD_LABELS[field]
    if not _is_int(value):
        errors.append(_err(index, field, f"{label}必须是整数"))
        return False
    if value < low or value > high:
        errors.append(_err(index, field, f"{label}需在 {low} 到 {high} 之间"))
        return False
    return True


def _single_seconds(item: dict[str, Any]) -> int:
    """单次动作耗时：有时长字段用时长，否则按次数换算。"""
    if item.get("durationSec") is not None:
        return int(item["durationSec"])
    return int(item["reps"]) * REP_SECONDS


def item_seconds(item: dict[str, Any]) -> int:
    """单项预计时长：组数 * 单次时长 + 组间休息 * (组数 - 1)。"""
    sets = int(item["sets"])
    return sets * _single_seconds(item) + int(item["restSec"]) * (sets - 1)


def normalize(payload: Any) -> dict[str, Any]:
    """校验并规范化计划；失败抛出 PlanError。"""
    if not isinstance(payload, dict):
        raise PlanError([_err(-1, "items", "请求体必须是包含 items 的 JSON 对象")])
    items = payload.get("items")
    if items is None:
        raise PlanError([_err(-1, "items", "缺少 items 字段")])
    if not isinstance(items, list):
        raise PlanError([_err(-1, "items", "items 必须是数组")])

    errors: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    normalized: list[dict[str, Any]] = []

    for index, raw in enumerate(items):
        if not isinstance(raw, dict):
            errors.append(_err(index, "items", "计划项必须是 JSON 对象"))
            continue

        exercise_id = raw.get("exerciseId")
        if not isinstance(exercise_id, str) or not exercise_id.strip():
            errors.append(_err(index, "exerciseId", "动作编号不能为空"))
            continue
        exercise_id = exercise_id.strip()

        if exercise_id in seen:
            errors.append(
                _err(index, "exerciseId", f"动作与第 {seen[exercise_id] + 1} 项重复，同一动作不可重复加入")
            )
            continue

        exercise = data.get_exercise(exercise_id)
        if exercise is None:
            errors.append(_err(index, "exerciseId", f"未找到编号为 {exercise_id} 的动作"))
            continue

        before = len(errors)
        sets_ok = _check_range(index, "sets", raw.get("sets"), SETS_MIN, SETS_MAX, errors)
        rest_ok = _check_range(index, "restSec", raw.get("restSec"), REST_MIN, REST_MAX, errors)

        # 二选一：真实数据无 duration 字段，统一按次数型处理
        has_duration = raw.get("durationSec") is not None
        has_reps = raw.get("reps") is not None
        if has_duration and has_reps:
            errors.append(_err(index, "reps", "每组次数与每组时长只能填写一项"))
        elif has_duration:
            _check_range(index, "durationSec", raw.get("durationSec"), DURATION_MIN, DURATION_MAX, errors)
        elif has_reps:
            _check_range(index, "reps", raw.get("reps"), REPS_MIN, REPS_MAX, errors)
        else:
            errors.append(_err(index, "reps", "请填写每组次数或每组时长"))

        if len(errors) > before or not (sets_ok and rest_ok):
            continue

        item: dict[str, Any] = {
            "exerciseId": exercise_id,
            "name": exercise["name"],
            "gifUrl": "/media/" + exercise["gif_url"].split("/")[-1],
            "sets": int(raw["sets"]),
            "restSec": int(raw["restSec"]),
        }
        if has_duration:
            item["durationSec"] = int(raw["durationSec"])
            item["reps"] = None
        else:
            item["reps"] = int(raw["reps"])
            item["durationSec"] = None
        item["estimatedSeconds"] = item_seconds(item)
        seen[exercise_id] = index
        normalized.append(item)

    if errors:
        raise PlanError(errors)

    total = sum(item["estimatedSeconds"] for item in normalized)
    return {
        "version": PLAN_VERSION,
        "items": normalized,
        "itemCount": len(normalized),
        "estimatedSeconds": total,
        "updatedAt": datetime.now(timezone.utc).isoformat(),
    }
