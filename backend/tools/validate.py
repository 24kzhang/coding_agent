"""统一校验内置工具与 MCP 工具的模型参数。"""

from __future__ import annotations

import json
from typing import Any

from jsonschema import Draft202012Validator, exceptions
from jsonschema.validators import validator_for
from referencing import Registry
from referencing.exceptions import Unresolvable


def argument_issue(
    arguments: dict[str, Any], schema: dict[str, Any], *, external: bool = False
) -> str:
    """仅回传出错字段和约束，禁止解析远程 Schema 引用。"""

    try:
        json.dumps(arguments, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return "参数必须是可序列化的有限 JSON 值"
    try:
        validator = validator_for(schema) if external else Draft202012Validator
        if external:
            validator.check_schema(schema)
        error = next(validator(schema, registry=Registry()).iter_errors(arguments), None)
    except (exceptions.SchemaError, Unresolvable, RecursionError, TypeError, ValueError):
        return "工具输入 Schema 无效或引用无法在本地解析"
    if error is None:
        return ""
    field = ".".join(str(part) for part in error.absolute_path) or "参数对象"
    if error.validator == "required":
        missing = [key for key in error.validator_value if key not in error.instance]
        return "缺少必填字段 " + "、".join(missing)
    if error.validator == "additionalProperties":
        return f"{field}含未声明字段，请按工具 Schema 提供参数"
    if error.validator == "type":
        return f"{field}类型必须为 {error.validator_value}"
    return f"{field}不满足 {error.validator} 约束"
