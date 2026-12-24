# 作者：张又升
# 邮箱：1041586605@qq.com
# 单位：西北大学 电子信息学院(人工智能学院)

from __future__ import annotations

from typing import Any


def tool_specs() -> list[dict[str, Any]]:
    """返回 Coding 原生函数工具及其本地执行策略。"""

    string = {"type": "string", "minLength": 1}
    public_path = {**string, "description": "普通文本路径；有交付目录时新增文件可用项目相对路径，也可明确带交付前缀。输入文件按实际工作区路径读取。若用户明确要求参数前缀必须遵守。私密路径（.local/、.env、.ssh/、.aws/、model.json 等）只返回安全元信息，不提供正文，不允许普通工具写入；真实配置通过 model_copy。"}
    short_text = {"type": "string", "maxLength": 6_000}
    match_text = {"type": "string", "maxLength": 6_000}
    integer = {"type": "integer", "minimum": 1}
    array = {"type": "array", "items": string, "minItems": 1}
    paths = {**array, "items": public_path}
    definitions = [
        ("read_file", "读取工作区文本文件的一段内容；文件统计与私密路径的安全元信息不提供正文，也不建立可修改快照", {"path": public_path, "start": {"type": "integer", "minimum": 0}, "max_chars": integer}, ["path"], "allow", "read"),
        ("list_files", "列出工作区内受支持的文本文件", {}, [], "allow", "read"),
        ("search_files", "在工作区文本文件中搜索内容；path 省略或使用 . 均表示整个工作区", {"query": string, "max_results": integer, "path": {"const": "."}}, ["query"], "allow", "read"),
        (
            "write_file",
            "写入一个完整文本文件；正文不得超过 6000 字符，更长文件先写首块再用 append_file 分块追加",
            {"path": public_path, "content": short_text},
            ["path", "content"],
            "allow",
            "write",
        ),
        (
            "append_file",
            "向一个文本文件末尾追加不超过 6000 字符的一块内容",
            {"path": public_path, "content": short_text},
            ["path", "content"],
            "allow",
            "write",
        ),
        (
            "replace_file",
            "精确替换文件中的一小段文本",
            {"path": public_path, "old": match_text, "new": short_text, "expected": integer},
            ["path", "old", "new"],
            "allow",
            "write",
        ),
        (
            "replace_block",
            "从唯一开始锚点（包含）替换到结束锚点之前（不包含），结束锚点及其后内容会保留。新正文含开始部分、不含下一块结束边界，不超过 6000 字符；结束锚点为空表示到文件末尾",
            {
                "path": public_path,
                "start_marker": match_text,
                "end_marker": match_text,
                "content": short_text,
            },
            ["path", "start_marker", "end_marker", "content"],
            "allow",
            "write",
        ),
        ("assert_text_absent", "负向断言：公开文件中必须不存在明确禁用文本；私密路径不可断言。检查应存在的配置或忽略规则请用 assert_text_present", {"paths": paths, "texts": array}, ["paths", "texts"], "allow", "read"),
        ("assert_text_present", "正向断言：每个公开文件必须包含所有必需文本；用于确认公开配置与忽略规则已写入，私密路径只能查询元信息，不能断言正文", {"paths": paths, "texts": array}, ["paths", "texts"], "allow", "read"),
        ("run_command", "默认在用户声明的交付根目录运行一个独立命令；明确带工作区交付前缀的命令在父工作区运行。uv --project 不切目录：子项目模块调用应使用 uv run --directory <交付前缀> 和项目相对参数，或提供项目包导入配置。不支持管道、重定向、分号、&& 等复合 shell 语法，也不支持 python -c/node -e 等解释器内联代码。应写入脚本后运行。简单单文件 cat/head/tail 自动转换为受控文件读取（范围按字符或行），不执行 shell；grep/sed 应直接使用文件工具。已有仓库索引时目录确认返回缓存；Git 仅在执行目录有独立 .git 时可用", {"cmd": string}, ["cmd"], "ask", "write"),
        ("git_status", "读取 Git 工作区状态", {}, [], "allow", "read"),
        ("git_diff", "读取 Git 差异", {}, [], "allow", "read"),
        ("model_copy", "把已配置模型安全复制为 JSON 配置；目标必须位于交付项目的 .local/ 私密目录，默认 .local/model.json。自动写入忽略规则并限制权限；字段包含 id、base_url、model、api_key、protocol、timeout、default_effort、max_output_tokens、request_options、output_token_field。返回安全运行元信息，不返回地址与密钥。protocol 枚举为 auto、responses、chat_completions，按返回的真实值实现请求协议。应用从配置读取 request_options 原样合入请求，输出预算使用 output_token_field 指定字段并受 max_output_tokens 钳制；不能猜测供应商参数、选择其他目录或把格式当成 TOML", {"model_id": string, "target": string}, ["model_id"], "allow", "write"),
        (
            "ask_role_memory",
            "发现上下文记忆因压缩或交接摘要精简而缺失时，向负责该部分记忆的角色询问（manager 负责对话与需求约束、planner 负责计划与选择、repo 负责仓库结构、coder 负责既往代码修改与命令、verifier 负责测试与审查结果、answer 负责答疑与外部查询、doc 负责文档）；若负责角色在压缩/活跃记忆中也找不到，系统会自动开启一次性临时会话检索保留的原始历史记录并只返回精炼答案，不占用或污染记忆上下文",
            {
                "target_role": {
                    "type": "string",
                    "enum": ["manager", "planner", "repo", "coder", "verifier", "answer", "doc"],
                },
                "question": {"type": "string", "minLength": 1, "maxLength": 1_000},
                "keywords": {"type": "array", "items": string, "maxItems": 8},
            },
            ["target_role", "question"],
            "allow",
            "read",
        ),
        ("finish", "所有实现与检查完成后提交中文摘要", {"summary": string}, ["summary"], "allow", "finish"),
    ]
    return [
        {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
            "risk": "high" if permission == "ask" else ("medium" if mode == "write" else "low"),
            "permission": permission,
            "timeout": 180 if name == "run_command" else 30,
            "concurrency": "parallel" if mode == "read" else "serial",
            "output_limit": 12_000,
            "mode": mode,
        }
        for name, description, properties, required, permission, mode in definitions
    ]
