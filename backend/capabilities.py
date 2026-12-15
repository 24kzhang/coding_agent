# 作者：张又升
# 邮箱：1041586605@qq.com
# 单位：西北大学 电子信息学院(人工智能学院)

from __future__ import annotations

import asyncio
import atexit
import json
import os
import re
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import httpx
import yaml
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel, Field, ValidationError, model_validator

from api.schema import McpAuthStatus, McpInfo, McpToolInfo, SkillContext, SkillInfo
from mcp import ClientSession, StdioServerParameters
from mcp import types as mcp_types

ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = ROOT / "skills"
MCP_DIR = ROOT / "MCP"
MCP_CONFIG = MCP_DIR / "servers.json"
MCP_AUTH_CONFIG = MCP_DIR / "auth.json"
SKILL_FILE_LIMIT = 40_000
SKILL_TOTAL_LIMIT = 100_000
MCP_OUTPUT_LIMIT = 16_000
ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
PROXY_ENV_NAMES = {
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
}


class McpServerConfig(BaseModel):
    """从 MCP/servers.json 读取的单个 MCP 服务配置。"""

    id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9._-]+$")
    name: str = Field(default="", max_length=120)
    description: str = Field(default="", max_length=500)
    enabled: bool = True
    transport: Literal["stdio", "streamable_http"] = "stdio"
    command: str | None = Field(default=None, max_length=4000)
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    cwd: str | None = Field(default=None, max_length=4000)
    url: str | None = Field(default=None, max_length=4000)
    headers: dict[str, str] = Field(default_factory=dict)
    timeout: int = Field(default=60, ge=3, le=1800)
    persistent: bool = False
    always_on: bool = False
    shared: bool = False
    auth_tool: str | None = Field(default=None, max_length=120, pattern=r"^[A-Za-z0-9._-]+$")
    auth_mode: Literal["mcp", "github_device"] | None = None
    oauth_client_id: str | None = Field(default=None, max_length=200)
    oauth_scopes: str = Field(default="", max_length=1000)
    auth_token_env: str | None = Field(
        default=None,
        max_length=120,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
    )

    @model_validator(mode="after")
    def validate_transport_fields(self) -> McpServerConfig:
        """保证不同 transport 的必填连接字段完整。"""

        if self.transport == "stdio" and not (self.command or "").strip():
            raise ValueError("stdio MCP 必须配置 command")
        if self.transport == "streamable_http" and not (self.url or "").strip():
            raise ValueError("streamable_http MCP 必须配置 url")
        if self.auth_mode == "github_device" and not (self.oauth_client_id or "").strip():
            raise ValueError("github_device 授权必须配置 oauth_client_id")
        if self.auth_mode == "github_device" and not (self.auth_token_env or "").strip():
            raise ValueError("github_device 授权必须配置 auth_token_env")
        if not self.name.strip():
            self.name = self.id
        return self


class CapabilityStore:
    """发现本 Agent 已安装的 Skills，并读取 MCP 服务配置。"""

    def __init__(self, skills_dir: Path | None = None, mcp_config: Path | None = None):
        """初始化当前对象及其运行状态。"""
        self.skills_dir = (skills_dir or SKILLS_DIR).resolve()
        self.mcp_config = (mcp_config or MCP_CONFIG).resolve()
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self.mcp_config.parent.mkdir(parents=True, exist_ok=True)
        if not self.mcp_config.exists():
            self.mcp_config.write_text('{\n  "servers": []\n}\n', encoding="utf-8")

    def list_skills(self) -> list[SkillInfo]:
        """扫描 skills/**/SKILL.md，并返回不含完整正文的前端摘要。"""

        result: dict[str, SkillInfo] = {}
        for path in sorted(self.skills_dir.glob("*/SKILL.md")):
            if path.parent.name.startswith(".") or not self._is_under(path.resolve(), self.skills_dir):
                continue
            try:
                text = path.read_text(encoding="utf-8")[:SKILL_FILE_LIMIT]
                metadata, _body = self._parse_skill(text)
            except (OSError, UnicodeError, ValueError, yaml.YAMLError):
                continue
            skill_id = str(metadata.get("name") or path.parent.name).strip()
            if not ID_PATTERN.fullmatch(skill_id) or skill_id in result:
                continue
            description = self._clean_text(metadata.get("description"), 500)
            result[skill_id] = SkillInfo(
                id=skill_id,
                name=skill_id,
                description=description or "未提供说明",
                path=str(path.relative_to(self.skills_dir.parent)),
            )
        return sorted(result.values(), key=lambda item: item.id.lower())

    def load_skills(self, selected_ids: list[str]) -> list[SkillContext]:
        """读取用户明确选择的 Skill 正文，并按总预算构造模型上下文。"""

        available = {item.id: item for item in self.list_skills()}
        unique_ids = list(dict.fromkeys(selected_ids))
        unknown = [skill_id for skill_id in unique_ids if skill_id not in available]
        if unknown:
            raise ValueError("未找到 Skill：" + "、".join(unknown))
        contexts: list[SkillContext] = []
        remaining = SKILL_TOTAL_LIMIT
        for skill_id in unique_ids:
            info = available[skill_id]
            path = (self.skills_dir.parent / info.path).resolve()
            if not self._is_under(path, self.skills_dir):
                raise ValueError(f"Skill 路径越界：{skill_id}")
            content = self._skill_content(path)
            if len(content) > remaining:
                if remaining < 1000:
                    raise ValueError("所选 Skills 总内容过大，请减少选择数量")
                content = content[:remaining] + "\n\n[Skill 内容因总预算被截断]"
            remaining -= len(content)
            contexts.append(
                SkillContext(
                    id=info.id,
                    name=info.name,
                    description=info.description,
                    content=content,
                )
            )
        return contexts

    def _skill_content(self, path: Path) -> str:
        """读取 Skill 入口，并按预算附加 references 文档或编译后的 AGENTS.md。"""

        root = path.parent.resolve()
        content = path.read_text(encoding="utf-8")
        if len(content) >= SKILL_FILE_LIMIT:
            return content[:SKILL_FILE_LIMIT] + "\n\n[Skill 内容因单包上限被截断]"

        candidates = sorted(root.glob("references/**/*.md"))
        compiled = root / "AGENTS.md"
        if compiled.is_file():
            candidates.append(compiled)

        for candidate in candidates:
            resolved = candidate.resolve()
            if not candidate.is_file() or not self._is_under(resolved, root):
                continue
            relative = candidate.relative_to(root).as_posix()
            header = f"\n\n---\n\n## Skill 附属资料：{relative}\n\n"
            room = SKILL_FILE_LIMIT - len(content)
            if room <= len(header) + 100:
                break
            try:
                auxiliary = candidate.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                continue
            if len(header) + len(auxiliary) <= room:
                content += header + auxiliary
                continue
            marker = "\n\n[Skill 附属资料因单包上限被截断]"
            available = max(0, room - len(header) - len(marker))
            content += header + auxiliary[:available] + marker
            break
        return content

    def list_mcp_configs(self) -> list[McpServerConfig]:
        """读取并校验 MCP 配置，兼容 servers 数组和 mcpServers 对象格式。"""

        try:
            raw = json.loads(self.mcp_config.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"MCP 配置读取失败：{exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError("MCP 配置根节点必须是 JSON 对象")

        entries: list[dict[str, Any]] = []
        if isinstance(raw.get("servers"), list):
            entries = [dict(item) for item in raw["servers"] if isinstance(item, dict)]
        elif isinstance(raw.get("mcpServers"), dict):
            for server_id, item in raw["mcpServers"].items():
                if isinstance(item, dict):
                    entries.append({"id": str(server_id), "name": str(server_id), **item})

        result: list[McpServerConfig] = []
        seen: set[str] = set()
        for entry in entries:
            normalized = self._normalize_mcp_entry(entry)
            try:
                config = McpServerConfig.model_validate(normalized)
            except ValidationError as exc:
                server_id = str(entry.get("id") or "未命名")
                raise ValueError(f"MCP 配置 {server_id} 无效：{exc.errors()[0]['msg']}") from exc
            if config.id in seen:
                raise ValueError(f"MCP 服务 id 重复：{config.id}")
            seen.add(config.id)
            if config.enabled:
                result.append(config)
        return sorted(result, key=lambda item: item.id.lower())

    def list_mcps(self) -> list[McpInfo]:
        """返回可安全展示给前端的 MCP 服务摘要，不泄露命令环境变量或请求头。"""

        return [
            McpInfo(
                id=config.id,
                name=config.name,
                description=config.description or "未提供说明",
                transport=config.transport,
                enabled=config.enabled,
                auth=bool(config.auth_tool),
                always_on=config.always_on,
                shared=config.shared,
            )
            for config in self.list_mcp_configs()
        ]

    def select_mcps(
        self,
        selected_ids: list[str],
        *,
        include_always_on: bool = True,
    ) -> list[McpServerConfig]:
        """返回手动选择和常驻服务，并拒绝未知或禁用的服务 id。"""

        available = {item.id: item for item in self.list_mcp_configs()}
        unique_ids = list(dict.fromkeys(selected_ids))
        unknown = [server_id for server_id in unique_ids if server_id not in available]
        if unknown:
            raise ValueError("未找到或未启用 MCP：" + "、".join(unknown))
        if include_always_on:
            unique_ids.extend(
                server_id
                for server_id, config in available.items()
                if config.always_on and server_id not in unique_ids
            )
        return [available[server_id] for server_id in unique_ids]

    def _parse_skill(self, text: str) -> tuple[dict[str, Any], str]:
        """使用 YAML 解析 SKILL.md front matter，返回元数据和正文。"""

        if not text.startswith("---"):
            return {}, text
        parts = text.split("---", 2)
        if len(parts) < 3:
            raise ValueError("Skill front matter 没有结束标记")
        metadata = yaml.safe_load(parts[1]) or {}
        if not isinstance(metadata, dict):
            raise ValueError("Skill front matter 必须是 YAML 对象")
        return metadata, parts[2].lstrip()

    def _normalize_mcp_entry(self, entry: dict[str, Any]) -> dict[str, Any]:
        """把不同客户端常见字段名规范成 McpServerConfig。"""

        normalized = dict(entry)
        if "transport" not in normalized and "type" in normalized:
            normalized["transport"] = normalized.pop("type")
        if "transport" not in normalized:
            normalized["transport"] = "streamable_http" if normalized.get("url") else "stdio"
        if normalized.get("transport") in {"http", "streamable-http", "streamableHttp"}:
            normalized["transport"] = "streamable_http"
        return normalized

    def _clean_text(self, value: Any, limit: int) -> str:
        """压缩摘要中的换行和多余空白。"""

        return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]

    def _is_under(self, path: Path, root: Path) -> bool:
        """判断解析后的路径是否仍在指定根目录中。"""

        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False


@dataclass
class _McpAuthFlow:
    """一个仅存在于后端内存中的 MCP 浏览器授权流程。"""

    status: Literal["starting", "authorization_required", "authorized", "error"] = "starting"
    msg: str = "正在准备浏览器授权"
    url: str | None = None
    code: str | None = None
    ready: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    cancelled: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def require_authorization(self, url: str, message: str, code: str | None = None) -> None:
        """记录官方授权地址并通知等待中的 HTTP 请求。"""

        with self.lock:
            self.status = "authorization_required"
            self.msg = message or "请在浏览器中完成 GitHub 授权"
            self.url = url
            self.code = code
            self.ready.set()

    def finish(self, status: Literal["authorized", "error"], message: str) -> None:
        """记录授权检查终态并清除不再需要展示的一次性地址。"""

        with self.lock:
            self.status = status
            self.msg = message
            self.url = None
            self.code = None
            self.ready.set()
            self.done.set()

    def snapshot(self) -> McpAuthStatus:
        """复制可安全返回前端的状态。"""

        with self.lock:
            return McpAuthStatus(status=self.status, msg=self.msg, url=self.url, code=self.code)


class McpClient:
    """通过官方 MCP Python SDK 发现并调用用户选择的 MCP 服务。"""

    def __init__(self, auth_config: Path | None = None) -> None:
        """初始化当前对象及其运行状态。"""
        self.auth_config = (auth_config or MCP_AUTH_CONFIG).resolve()
        self.auth_tokens = self._load_auth_tokens()
        self.connections: dict[str, _PersistentMcpSession] = {}
        self.connection_lock = threading.Lock()
        self.auth_flows: dict[str, _McpAuthFlow] = {}
        self.runtime_env: dict[str, dict[str, str]] = {}
        self.verified_auth: set[str] = set()
        self.auth_lock = threading.Lock()
        atexit.register(self.close)

    @staticmethod
    def _process_env() -> dict[str, str]:
        """复制进程环境，并移除格式损坏的代理地址，避免 MCP 子进程启动即失败。"""

        env = dict(os.environ)
        for name in PROXY_ENV_NAMES:
            value = env.get(name)
            if not value:
                continue
            try:
                parsed = httpx.URL(value)
                if not parsed.scheme or not parsed.host:
                    raise ValueError("代理地址缺少协议或主机")
                _ = parsed.port
            except (TypeError, ValueError, httpx.InvalidURL):
                env.pop(name, None)
        return env

    def list_tools(self, config: McpServerConfig, workdir: str) -> list[McpToolInfo]:
        """连接 MCP 服务并返回标准化工具定义。"""

        if config.persistent:
            return self._connection(config, workdir).list_tools()
        return asyncio.run(self._list_tools(config, workdir))

    def call_tool(
        self,
        config: McpServerConfig,
        workdir: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """调用一个 MCP 工具，并把多模态结果压缩成可反馈给模型的结构。"""

        if config.persistent:
            result = self._connection(config, workdir).call_tool(tool_name, arguments)
            return self._tool_result(result)
        return asyncio.run(self._call_tool(config, workdir, tool_name, arguments))

    def test(self, config: McpServerConfig, workdir: str) -> dict[str, Any]:
        """使用初始化和 tools/list 测试 MCP 连通性，不执行有副作用的工具。"""

        tools = self.list_tools(config, workdir)
        return {
            "ok": True,
            "msg": f"连接成功，发现 {len(tools)} 个工具",
            "tools": [tool.model_dump() for tool in tools],
        }

    def start_auth(self, config: McpServerConfig, workdir: str) -> McpAuthStatus:
        """启动身份检查工具，并等待 MCP 返回浏览器授权地址。"""

        if not config.auth_tool:
            raise ValueError(f"MCP 服务 {config.id} 未配置浏览器授权")
        if not config.persistent:
            raise ValueError(f"MCP 服务 {config.id} 必须启用 persistent 才能保持 OAuth 登录")

        key = self._connection_key(config, workdir)
        with self.auth_lock:
            flow = self.auth_flows.get(key)
            if key in self.verified_auth:
                if flow is None:
                    flow = _McpAuthFlow()
                    self.auth_flows[key] = flow
                flow.cancelled.set()
                flow.finish("authorized", f"{config.name}授权成功")
                return flow.snapshot()
            if flow is None or flow.done.is_set():
                flow = _McpAuthFlow()
                self.auth_flows[key] = flow
                saved_token = self.auth_tokens.get(config.id)
                if saved_token and config.auth_token_env:
                    target = self._run_saved_auth
                    args = (config, workdir, flow, saved_token)
                else:
                    target = (
                        self._run_github_device_auth
                        if config.auth_mode == "github_device"
                        else self._run_auth
                    )
                    args = (config, workdir, flow)
                threading.Thread(
                    target=target,
                    args=args,
                    name=f"mcp-auth-{config.id}",
                    daemon=True,
                ).start()

        flow.ready.wait(timeout=min(config.timeout, 15))
        return flow.snapshot()

    def auth_status(self, config: McpServerConfig, workdir: str) -> McpAuthStatus:
        """返回授权状态；未发起过授权时返回 idle。"""

        key = self._connection_key(config, workdir)
        with self.auth_lock:
            flow = self.auth_flows.get(key)
            authorized = key in self.verified_auth
        if authorized:
            if flow is None:
                flow = _McpAuthFlow()
                with self.auth_lock:
                    self.auth_flows[key] = flow
            flow.cancelled.set()
            flow.finish("authorized", f"{config.name}授权成功")
            return flow.snapshot()
        if flow is None:
            return McpAuthStatus(status="idle", msg="尚未发起授权")
        return flow.snapshot()

    def _run_auth(
        self,
        config: McpServerConfig,
        workdir: str,
        flow: _McpAuthFlow,
    ) -> None:
        """后台调用只读身份工具，授权期间不占用 FastAPI 请求线程。"""

        try:
            result = self.call_tool(config, workdir, config.auth_tool or "", {})
            if result["ok"]:
                flow.finish("authorized", f"{config.name}授权成功")
            else:
                flow.finish("error", f"{config.name}身份检查失败")
        except Exception as exc:
            flow.finish("error", f"{config.name}授权失败：{exc}")

    def _run_saved_auth(
        self,
        config: McpServerConfig,
        workdir: str,
        flow: _McpAuthFlow,
        token: str,
    ) -> None:
        """验证重启前保存的 token；无效时清除凭据并自动启动新的设备流。"""

        try:
            token_env = config.auth_token_env or ""
            if not token_env:
                raise ValueError("MCP 未配置 token 环境变量")
            self._set_runtime_env(config, workdir, {token_env: token})
            result = self.call_tool(config, workdir, config.auth_tool or "", {})
            if not result["ok"]:
                raise RuntimeError("已保存的身份凭据无效")
            key = self._connection_key(config, workdir)
            with self.auth_lock:
                self.verified_auth.add(key)
            flow.finish("authorized", f"{config.name}授权成功")
        except Exception:
            self._delete_auth_token(config.id)
            self._clear_runtime_env(config, workdir)
            if config.auth_mode == "github_device":
                self._run_github_device_auth(config, workdir, flow)
            else:
                flow.finish("error", f"{config.name}已保存授权失效，请重新授权")

    def _run_github_device_auth(
        self,
        config: McpServerConfig,
        workdir: str,
        flow: _McpAuthFlow,
    ) -> None:
        """执行 GitHub 设备授权，验证成功后把 token 保存到本机 MCP 凭据配置。"""

        headers = {"Accept": "application/json", "User-Agent": "coding-agent-github-mcp"}
        try:
            start = httpx.post(
                "https://github.com/login/device/code",
                data={
                    "client_id": config.oauth_client_id or "",
                    "scope": config.oauth_scopes,
                },
                headers=headers,
                timeout=30,
            )
            start.raise_for_status()
            payload = start.json()
            device_code = str(payload["device_code"])
            user_code = str(payload["user_code"])
            verification_uri = str(payload["verification_uri"])
            interval = max(5, int(payload.get("interval", 5)))
            expires_at = time.monotonic() + min(int(payload.get("expires_in", 900)), config.timeout)
            flow.require_authorization(
                verification_uri,
                f"请在 GitHub 页面输入设备码：{user_code}",
                user_code,
            )

            token = ""
            while time.monotonic() < expires_at:
                time.sleep(interval)
                if flow.cancelled.is_set():
                    return
                response = httpx.post(
                    "https://github.com/login/oauth/access_token",
                    data={
                        "client_id": config.oauth_client_id or "",
                        "device_code": device_code,
                        "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                    },
                    headers=headers,
                    timeout=30,
                )
                response.raise_for_status()
                result = response.json()
                if result.get("access_token"):
                    token = str(result["access_token"])
                    break
                error = str(result.get("error") or "")
                if error == "authorization_pending":
                    continue
                if error == "slow_down":
                    interval += 5
                    continue
                raise RuntimeError(str(result.get("error_description") or error or "设备授权失败"))
            if not token:
                raise TimeoutError("等待 GitHub 设备授权超时")

            token_env = config.auth_token_env or ""
            self._set_runtime_env(config, workdir, {token_env: token})
            result = self.call_tool(config, workdir, config.auth_tool or "", {})
            if not result["ok"]:
                raise RuntimeError("GitHub 身份检查失败")
            self._save_auth_token(config.id, token)
            key = self._connection_key(config, workdir)
            with self.auth_lock:
                self.verified_auth.add(key)
            flow.finish("authorized", f"{config.name}授权成功")
        except Exception as exc:
            flow.finish("error", f"{config.name}授权失败：{exc}")

    def _load_auth_tokens(self) -> dict[str, str]:
        """读取 MCP/auth.json 中的 token；配置缺失或损坏时按未授权启动。"""

        try:
            raw = json.loads(self.auth_config.read_text(encoding="utf-8"))
            entries = raw.get("tokens", {}) if isinstance(raw, dict) else {}
            if not isinstance(entries, dict):
                return {}
            return {
                str(server_id): token
                for server_id, token in entries.items()
                if ID_PATTERN.fullmatch(str(server_id))
                and isinstance(token, str)
                and token.strip()
            }
        except (FileNotFoundError, OSError, UnicodeError, json.JSONDecodeError):
            return {}

    def _save_auth_token(self, server_id: str, token: str) -> None:
        """原子写入单个服务 token，并在 POSIX 系统上限制为当前用户可读写。"""

        if not ID_PATTERN.fullmatch(server_id) or not token:
            raise ValueError("MCP OAuth 凭据无效")
        with self.auth_lock:
            self.auth_tokens[server_id] = token
            snapshot = dict(self.auth_tokens)
        self._write_auth_tokens(snapshot)

    def _delete_auth_token(self, server_id: str) -> None:
        """删除失效的服务 token，同时保留其他 MCP 服务的凭据。"""

        with self.auth_lock:
            if server_id not in self.auth_tokens:
                return
            self.auth_tokens.pop(server_id, None)
            snapshot = dict(self.auth_tokens)
        self._write_auth_tokens(snapshot)

    def _write_auth_tokens(self, tokens: dict[str, str]) -> None:
        """把完整凭据快照写入临时文件后替换目标文件，避免中断产生半截 JSON。"""

        self.auth_config.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.auth_config.with_suffix(self.auth_config.suffix + ".tmp")
        temporary.write_text(
            json.dumps({"tokens": tokens}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if os.name != "nt":
            temporary.chmod(0o600)
        temporary.replace(self.auth_config)
        if os.name != "nt":
            self.auth_config.chmod(0o600)

    def _set_runtime_env(
        self,
        config: McpServerConfig,
        workdir: str,
        values: dict[str, str],
    ) -> None:
        """更新服务临时环境并关闭旧进程，使下一次连接使用新凭据。"""

        key = self._connection_key(config, workdir)
        with self.auth_lock:
            self.runtime_env[key] = dict(values)
        with self.connection_lock:
            connection = self.connections.pop(key, None)
        if connection is not None:
            connection.close()

    def _clear_runtime_env(self, config: McpServerConfig, workdir: str) -> None:
        """清除指定连接的临时凭据并关闭旧进程，供失效授权重新登录。"""

        key = self._connection_key(config, workdir)
        with self.auth_lock:
            self.runtime_env.pop(key, None)
            self.verified_auth.discard(key)
        with self.connection_lock:
            connection = self.connections.pop(key, None)
        if connection is not None:
            connection.close()

    async def _elicitation(
        self,
        config: McpServerConfig,
        workdir: str,
        _context: Any,
        params: mcp_types.ElicitRequestParams,
    ) -> mcp_types.ElicitResult | mcp_types.ErrorData:
        """接收 MCP 安全带外提示，只处理 URL 模式浏览器授权。"""

        if getattr(params, "mode", "") != "url" or not getattr(params, "url", ""):
            return mcp_types.ErrorData(
                code=mcp_types.INVALID_REQUEST,
                message="当前客户端仅支持 MCP URL 授权提示",
            )
        key = self._connection_key(config, workdir)
        with self.auth_lock:
            flow = self.auth_flows.setdefault(key, _McpAuthFlow())
        flow.require_authorization(str(params.url), str(params.message))
        return mcp_types.ElicitResult(action="accept")

    async def _list_tools(self, config: McpServerConfig, workdir: str) -> list[McpToolInfo]:
        """异步执行 MCP initialize 和 tools/list。"""

        async with self._session(config, workdir) as session:
            return await asyncio.wait_for(self._list_tool_pages(session), timeout=config.timeout)

    async def _list_tool_pages(self, session: ClientSession) -> list[McpToolInfo]:
        tools: list[McpToolInfo] = []
        cursors: set[str] = set()
        page = await session.list_tools()
        while True:
            tools.extend(self._tool_infos(page))
            cursor = page.nextCursor
            if not cursor:
                return tools
            if cursor in cursors:
                raise ValueError("MCP 工具列表的分页游标重复")
            cursors.add(cursor)
            page = await session.list_tools(cursor=cursor)

    def _tool_infos(self, result: Any) -> list[McpToolInfo]:
        """把 MCP SDK 的工具列表转换成项目稳定使用的接口模型。"""

        return [
            McpToolInfo(
                name=tool.name,
                description=tool.description or "",
                input_schema=tool.inputSchema,
            )
            for tool in result.tools
        ]

    async def _call_tool(
        self,
        config: McpServerConfig,
        workdir: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """异步连接服务并执行 tools/call。"""

        async with self._session(config, workdir) as session:
            result = await session.call_tool(
                tool_name,
                arguments=arguments,
                read_timeout_seconds=timedelta(seconds=config.timeout),
            )
        return self._tool_result(result)

    def _tool_result(self, result: Any) -> dict[str, Any]:
        """把 MCP SDK 工具结果转换成可记录、可截断的结构化对象。"""

        blocks: list[Any] = []
        for item in result.content:
            if getattr(item, "type", "") == "text":
                blocks.append(getattr(item, "text", ""))
            else:
                blocks.append(item.model_dump(mode="json", by_alias=True, exclude_none=True))
        payload = {
            "content": blocks,
            "structured_content": result.structuredContent,
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        if len(text) > MCP_OUTPUT_LIMIT:
            text = text[:MCP_OUTPUT_LIMIT] + "\n... MCP 工具结果已按长度上限截断"
        quota_failure = any(
            isinstance(block, str) and re.match(
                r"(?is)^\s*(?:you[’']ve hit.{0,100}rate limit|rate limit (?:exceeded|reached)|"
                r"quota (?:exceeded|exhausted)|insufficient (?:quota|balance)|(?:已达到|超出|超过).{0,30}(?:额度|调用上限))",
                block,
            )
            for block in blocks
        )
        structured_error = isinstance(result.structuredContent, dict) and bool(result.structuredContent.get("error"))
        return {
            "ok": not result.isError and not quota_failure and not structured_error,
            "text": text,
            "result": payload,
            **({"reason": "upstream_quota", "retryable": False} if quota_failure else {}),
        }

    def _connection(self, config: McpServerConfig, workdir: str) -> _PersistentMcpSession:
        """获取或创建与配置和工作目录绑定的持久 MCP 会话。"""

        key = self._connection_key(config, workdir)
        with self.connection_lock:
            connection = self.connections.get(key)
            if connection is None or not connection.alive:
                if connection is not None:
                    connection.close()
                connection = _PersistentMcpSession(self, config, workdir)
                self.connections[key] = connection
            return connection

    def _connection_key(self, config: McpServerConfig, workdir: str) -> str:
        """生成持久连接与 OAuth 状态共用的进程内键。"""

        return config.model_dump_json() + "\n" + str(Path(workdir).resolve())

    def close(self) -> None:
        """关闭当前客户端持有的全部持久 MCP 会话。"""

        with self.connection_lock:
            connections = list(self.connections.values())
            self.connections.clear()
        for connection in connections:
            connection.close()

    @asynccontextmanager
    async def _session(
        self,
        config: McpServerConfig,
        workdir: str,
    ) -> AsyncIterator[ClientSession]:
        """按配置 transport 创建并初始化短生命周期 MCP ClientSession。"""

        timeout = timedelta(seconds=config.timeout)
        if config.transport == "stdio":
            credential_env = self._credential_env(config)
            key = self._connection_key(config, workdir)
            with self.auth_lock:
                temporary_env = dict(self.runtime_env.get(key, {}))
            command, args = self._stdio_process(config, workdir)
            params = StdioServerParameters(
                command=command,
                args=args,
                env={
                    **self._process_env(),
                    **{key: self._expand(value, workdir) for key, value in config.env.items()},
                    **credential_env,
                    **temporary_env,
                },
                cwd=self._expand(config.cwd, workdir) if config.cwd else workdir,
            )
            with Path(os.devnull).open("w", encoding="utf-8") as errlog:
                async with stdio_client(params, errlog=errlog) as (read_stream, write_stream):
                    async with ClientSession(
                        read_stream,
                        write_stream,
                        read_timeout_seconds=timeout,
                        elicitation_callback=lambda context, params: self._elicitation(
                            config,
                            workdir,
                            context,
                            params,
                        ),
                    ) as session:
                        await session.initialize()
                        yield session
            return

        async with httpx.AsyncClient(
            headers={key: self._expand(value, workdir) for key, value in config.headers.items()},
            timeout=config.timeout,
            trust_env=False,
        ) as http_client:
            async with streamable_http_client(
                self._expand(config.url or "", workdir),
                http_client=http_client,
            ) as (read_stream, write_stream, _session_id):
                async with ClientSession(
                    read_stream,
                    write_stream,
                    read_timeout_seconds=timeout,
                    elicitation_callback=lambda context, params: self._elicitation(
                        config,
                        workdir,
                        context,
                        params,
                    ),
                ) as session:
                    await session.initialize()
                    yield session

    def _credential_env(self, config: McpServerConfig) -> dict[str, str]:
        """把持久化 token 转成仅供目标 MCP 子进程使用的环境变量。"""

        if not config.auth_token_env:
            return {}
        with self.auth_lock:
            token = self.auth_tokens.get(config.id, "")
        return {config.auth_token_env: token} if token else {}

    def _stdio_process(
        self,
        config: McpServerConfig,
        workdir: str,
        *,
        windows: bool | None = None,
    ) -> tuple[str, list[str]]:
        """生成跨平台 stdio 启动参数，Windows 自动包装 npm/npx 批处理命令。"""

        command = self._expand(config.command or "", workdir)
        args = [self._expand(item, workdir) for item in config.args]
        is_windows = os.name == "nt" if windows is None else windows
        executable = Path(command).name.lower()
        if is_windows and executable in {"npm", "npm.cmd", "npx", "npx.cmd"}:
            batch_name = executable.removesuffix(".cmd")
            return "cmd.exe", ["/c", batch_name, *args]
        return command, args

    def _expand(self, value: str, workdir: str) -> str:
        """展开 MCP 配置中允许的两个路径占位符。"""

        return (
            str(value)
            .replace("${workspace}", str(Path(workdir).resolve()))
            .replace("${agent_root}", str(ROOT))
        )


class _PersistentMcpSession:
    """在独立事件循环线程中维持一个可重复调用的 MCP ClientSession。"""

    def __init__(self, client: McpClient, config: McpServerConfig, workdir: str) -> None:
        """初始化当前对象及其运行状态。"""
        self.client = client
        self.config = config
        self.workdir = str(Path(workdir).resolve())
        self.loop = asyncio.new_event_loop()
        self.ready = threading.Event()
        self.stop_event: asyncio.Event | None = None
        self.session: ClientSession | None = None
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, name=f"mcp-{config.id}", daemon=True)
        self.thread.start()

    @property
    def alive(self) -> bool:
        """连接线程是否仍可接受调用。"""

        return self.thread.is_alive() and self.error is None

    def list_tools(self) -> list[McpToolInfo]:
        """在持久会话的事件循环中执行 tools/list。"""

        session = self._wait_session()
        future = asyncio.run_coroutine_threadsafe(self.client._list_tool_pages(session), self.loop)
        try:
            return future.result(timeout=self.config.timeout)
        except TimeoutError:
            future.cancel()
            raise

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        """在同一持久会话中执行工具，保留服务进程内的 OAuth 状态。"""

        session = self._wait_session()
        future = asyncio.run_coroutine_threadsafe(
            session.call_tool(
                tool_name,
                arguments=arguments,
                read_timeout_seconds=timedelta(seconds=self.config.timeout),
            ),
            self.loop,
        )
        try:
            return future.result(timeout=self.config.timeout)
        except TimeoutError:
            future.cancel()
            raise

    def close(self) -> None:
        """通知连接协程退出并等待子进程清理。"""

        if self.loop.is_running() and self.stop_event is not None:
            self.loop.call_soon_threadsafe(self.stop_event.set)
        if self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join(timeout=5)

    def _wait_session(self) -> ClientSession:
        """等待初始化完成，并把后台异常转换成同步调用异常。"""

        if not self.ready.wait(timeout=self.config.timeout):
            raise TimeoutError(f"MCP 服务 {self.config.id} 初始化超时")
        if self.error is not None:
            raise RuntimeError(f"MCP 服务 {self.config.id} 启动失败") from self.error
        if self.session is None or not self.thread.is_alive():
            raise RuntimeError(f"MCP 服务 {self.config.id} 已断开")
        return self.session

    def _run(self) -> None:
        """运行持久连接专用事件循环。"""

        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self._hold())
        finally:
            self.loop.close()

    async def _hold(self) -> None:
        """保持异步上下文打开，直到客户端显式关闭连接。"""

        try:
            async with self.client._session(self.config, self.workdir) as session:
                self.session = session
                self.stop_event = asyncio.Event()
                self.ready.set()
                await self.stop_event.wait()
        except BaseException as exc:
            self.error = exc
            self.ready.set()
