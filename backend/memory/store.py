# 作者：张又升
# 邮箱：1041586605@qq.com
# 单位：西北大学 电子信息学院(人工智能学院)

from __future__ import annotations

import hashlib
import json
import mimetypes
import re
import shutil
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from backend.clock import utc_stamp


class MemoryStore:
    """管理会话记忆、项目长期记忆和全局长期记忆。

    会话记忆使用 jsonl，便于持续追加和故障恢复；长期记忆使用 md，便于用户直接阅读。
    """

    def __init__(self, root: Path | None = None):
        """初始化当前对象及其运行状态。"""
        project_root = Path(__file__).resolve().parents[2]
        self.root = root or project_root / "memory" / "data"
        self.lock = threading.RLock()
        self.last_ids: dict[Path, int] = {}
        self.session_index: dict[str, str] = {}
        self.root.mkdir(parents=True, exist_ok=True)
        self._archive_legacy_sessions()
        self.global_path = self.root / "global.md"
        if not self.global_path.exists():
            self.global_path.write_text("# 全局长期记忆\n\n暂无。\n", encoding="utf-8")
        self._rebuild_session_index()
        self._normalize_existing_timestamps()

    def project_id(self, workdir: str) -> str:
        """根据项目绝对路径生成稳定项目 id。"""

        digest = hashlib.sha1(str(Path(workdir).resolve()).encode("utf-8")).hexdigest()[:12]
        return digest

    def project_path(self, workdir: str) -> Path:
        """返回项目 memory 目录路径，但不主动创建目录。"""

        return self.root / "projects" / self.project_id(workdir)

    def project_dir(self, workdir: str) -> Path:
        """返回项目 memory 目录，并确保 project.md 和 sessions 目录存在。"""

        with self.lock:
            path = self.project_path(workdir)
            (path / "sessions").mkdir(parents=True, exist_ok=True)
            meta_path = path / "meta.json"
            if not meta_path.exists():
                self._atomic_write(
                    meta_path,
                    json.dumps({"workdir": str(Path(workdir).resolve())}, ensure_ascii=False, indent=2) + "\n",
                )
            project_md = path / "project.md"
            if not project_md.exists():
                self._atomic_write(project_md, "# 项目长期记忆\n\n暂无。\n")
            return path

    def session_dir(self, workdir: str, session_id: str) -> Path:
        """返回新版会话目录，并创建各类独立记忆容器。"""

        safe_id = self._safe_session_id(session_id)
        path = self.project_dir(workdir) / "sessions" / safe_id
        (path / "agents").mkdir(parents=True, exist_ok=True)
        (path / "files").mkdir(parents=True, exist_ok=True)
        meta = path / "meta.json"
        if not meta.exists():
            self._atomic_write(
                meta,
                json.dumps(
                    {"version": 2, "id": safe_id, "workdir": str(Path(workdir).resolve())},
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
            )
        return path

    def session_path(self, workdir: str, session_id: str) -> Path:
        """返回会话的用户对话日志路径，保留旧调用方使用的接口名。"""

        return self.session_dir(workdir, session_id) / "chat.jsonl"

    def delete_session(self, workdir: str, session_id: str) -> bool:
        """删除某个会话的 memory 文件，不删除真实项目文件。"""

        safe_id = self._safe_session_id(session_id)
        path = self.project_path(workdir) / "sessions" / safe_id
        self._ensure_under_projects(path)
        with self.lock:
            if not path.exists():
                return False
            shutil.rmtree(path)
            self.last_ids = {
                item: value
                for item, value in self.last_ids.items()
                if item != path and path not in item.parents
            }
            self.session_index.pop(safe_id, None)
            return True

    def delete_project(self, workdir: str) -> bool:
        """删除某个项目的全部 memory 目录，不删除用户真实项目目录。"""

        path = self.project_path(workdir)
        self._ensure_under_projects(path)
        with self.lock:
            if not path.exists():
                return False
            session_ids = [session_path.name for session_path in (path / "sessions").glob("*") if session_path.is_dir()]
            shutil.rmtree(path)
            for session_id in session_ids:
                self.session_index.pop(session_id, None)
            self.last_ids = {item: value for item, value in self.last_ids.items() if path not in item.parents}
            return True

    def rename_session(self, workdir: str, session_id: str, title: str) -> dict[str, Any]:
        """写入一条会话重命名记录，历史列表会优先读取最新 rename。"""

        clean_title = " ".join(title.strip().split())[:60]
        if not clean_title:
            raise ValueError("会话名称不能为空")
        return self.append(
            workdir,
            session_id,
            "manager",
            "session",
            "rename",
            f"会话重命名：{clean_title}",
            {"title": clean_title},
        )

    def session_title(self, workdir: str, session_id: str) -> str:
        """读取会话展示名称；没有自定义名称时返回 session_id。"""

        safe_id = self._safe_session_id(session_id)
        path = self.project_path(workdir) / "sessions" / safe_id
        if not path.exists():
            return ""
        return self._session_title(self._read_all_records(path)) or session_id

    def session_capabilities(self, workdir: str, session_id: str) -> dict[str, Any]:
        """读取会话最近一次任务选择的 Skills、MCP 服务和 Shell 模式。"""

        safe_id = self._safe_session_id(session_id)
        path = self.project_path(workdir) / "sessions" / safe_id
        if not path.exists():
            return {"skills": [], "mcps": [], "container_shell": True}
        return self._session_capabilities(self._read_all_records(path))

    def append(
        self,
        workdir: str,
        session_id: str,
        agent: str,
        tool: str,
        kind: str,
        out: str,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """追加一条短字段记忆，字段名短但可辨识。"""
        with self.lock:
            session_dir = self.session_dir(workdir, session_id)
            if tool == "task" or kind in {"handoff", "outcome", "needs_clarification"}:
                path = session_dir / "tasks.jsonl"
            elif agent == "user" or tool in {"session", "input", "guidance", "capability", "run", "final", "memory_notice"}:
                path = session_dir / "chat.jsonl"
            else:
                safe_agent = re.sub(r"[^A-Za-z0-9._-]+", "-", str(agent)).strip("-")[:40] or "unknown"
                path = session_dir / "agents" / safe_agent / "log.jsonl"
                path.parent.mkdir(parents=True, exist_ok=True)
            last_id = self.last_ids.get(session_dir)
            if last_id is None:
                records = self._read_all_records(session_dir)
                last_id = max((int(rec.get("id", 0)) for rec in records), default=0)
            rec = {
                "id": last_id + 1,
                "ts": utc_stamp(),
                "ag": str(agent)[:40],
                "tl": str(tool)[:40],
                "k": str(kind)[:40],
                "out": str(out),
                "m": meta or {},
            }
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                fh.flush()
            self.last_ids[session_dir] = rec["id"]
            self.session_index[self._safe_session_id(session_id)] = str(Path(workdir).resolve())
            return rec

    def read_session(self, workdir: str, session_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        """读取会话 jsonl；limit 为空读全部，否则只返回最后 limit 条。"""

        path = self.session_dir(workdir, session_id)
        with self.lock:
            records = self._active_records(path)
            return records[-limit:] if limit else records

    def list_history(self) -> list[dict[str, Any]]:
        """按项目聚合历史会话，供前端恢复对话使用。"""
        projects: list[dict[str, Any]] = []
        for project_dir in sorted((self.root / "projects").glob("*")):
            if not project_dir.is_dir():
                continue
            workdir = self._read_project_workdir(project_dir)
            if not workdir:
                continue
            sessions = [
                self._session_summary(workdir, path)
                for path in sorted((project_dir / "sessions").glob("*"))
                if path.is_dir()
            ]
            sessions = [session for session in sessions if session is not None]
            sessions.sort(key=lambda item: item["updated_at"], reverse=True)
            projects.append(
                {
                    "id": project_dir.name,
                    "name": Path(workdir).name or workdir,
                    "workdir": workdir,
                    "sessions": sessions,
                }
            )
        projects.sort(key=lambda item: item["sessions"][0]["updated_at"] if item["sessions"] else "", reverse=True)
        return projects

    def find_session_workdir(self, session_id: str) -> str:
        """从记忆目录中反查会话所属项目路径。"""

        safe_id = self._safe_session_id(session_id)
        with self.lock:
            indexed = self.session_index.get(safe_id, "")
            if indexed:
                return indexed
            for project in (self.root / "projects").glob("*"):
                session_file = project / "sessions" / safe_id
                if session_file.is_dir():
                    workdir = self._read_project_workdir(project)
                    if workdir:
                        self.session_index[safe_id] = workdir
                    return workdir
            return ""

    def interrupted(self, workdir: str, session_id: str) -> bool:
        """判断会话最后一次运行是否可能异常中断。"""

        records = self.read_session(workdir, session_id)
        return self._records_interrupted(records)

    def state_records(self, workdir: str, session_id: str, agent: str) -> list[dict[str, Any]]:
        """控制状态读取完整 Agent 原始日志，独立于模型上下文的裁剪与压缩。"""

        if not re.fullmatch(r"[A-Za-z0-9_-]+", agent):
            raise ValueError("非法智能体名称")
        safe_id = self._safe_session_id(session_id)
        path = self.project_path(workdir) / "sessions" / safe_id / "agents" / agent / "log.jsonl"
        with self.lock:
            records = [rec for rec in self._read_session_file(path) if rec.get("ag") == agent and rec.get("tl") == "state"]
        return sorted(records, key=lambda rec: int(rec.get("id", 0)))

    def latest_agent_record_id(self, workdir: str, session_id: str, agent: str) -> int:
        """读取某个 Agent 原始日志的最新全局 id。"""

        if not re.fullmatch(r"[A-Za-z0-9_-]+", str(agent)):
            raise ValueError("非法智能体名称")
        path = self.session_dir(workdir, session_id) / "agents" / str(agent) / "log.jsonl"
        with self.lock:
            records = self._read_session_file(path)
        return max((int(rec.get("id", 0)) for rec in records), default=0)

    def conversation_context(
        self,
        workdir: str,
        session_id: str,
        limit: int = 12,
        *,
        exclude_latest_user: bool = False,
        max_chars: int = 24_000,
    ) -> list[str]:
        """提取最近的用户与 Agent 对话，过滤事件流和工具日志。

        管理者把这个结果放进 Context Package，使“继续修改”“按刚才的方案”等
        追问能够看到真正的对话上下文，而不会被大量工具事件挤掉。
        """

        records = self.read_session(workdir, session_id)
        history_messages = self._history_messages(records)
        if exclude_latest_user and history_messages and history_messages[-1]["role"] == "user":
            history_messages = history_messages[:-1]
        recent_messages = history_messages[-max(limit, 1) :]
        reversed_result: list[str] = []
        remaining = max(int(max_chars), 1000)
        for message in reversed(recent_messages):
            role = "用户" if message["role"] == "user" else "Agent"
            content = str(message["content"])
            content = content if len(content) <= 6000 else "…" + content[-5999:]
            item = f"{role}：{content}"
            if len(item) > remaining:
                if not reversed_result:
                    reversed_result.append(item[-remaining:])
                break
            reversed_result.append(item)
            remaining -= len(item)
        return list(reversed(reversed_result))

    def project_memory(self, workdir: str) -> str:
        """读取当前项目长期记忆 Markdown。"""

        return (self.project_dir(workdir) / "project.md").read_text(encoding="utf-8")

    def global_memory(self) -> str:
        """读取全局长期记忆 Markdown。"""

        return self.global_path.read_text(encoding="utf-8")

    def update_project_memory(self, workdir: str, text: str) -> None:
        """覆盖写入当前项目长期记忆。"""

        path = self.project_dir(workdir) / "project.md"
        with self.lock:
            self._atomic_write(path, text.strip() + "\n")

    def update_global_memory(self, text: str) -> None:
        """覆盖写入全局长期记忆。"""

        with self.lock:
            self._atomic_write(self.global_path, text.strip() + "\n")

    def remember(self, workdir: str, text: str, *, global_scope: bool = False) -> str:
        """按用户明确指令追加一条长期记忆，不根据模型推断自动写入。"""

        clean = re.sub(r"\s+", " ", text).strip()[:500]
        if not clean:
            raise ValueError("长期记忆内容不能为空")
        path = self.global_path if global_scope else self.project_dir(workdir) / "project.md"
        with self.lock:
            current = path.read_text(encoding="utf-8") if path.exists() else ""
            current = current.replace("\n暂无。\n", "\n")
            entry = f"- {utc_stamp()[:10]}：{clean}"
            remembered_contents = {
                line.split("：", 1)[1].strip()
                for line in current.splitlines()
                if line.startswith("- ") and "：" in line
            }
            if clean not in remembered_contents:
                current = current.rstrip() + "\n\n" + entry + "\n"
                self._atomic_write(path, current)
        return "全局长期记忆" if global_scope else "项目长期记忆"

    @staticmethod
    def _log_summary(record: dict[str, Any]) -> bool:
        """旧版本请求摘要也没有可靠的日志覆盖边界。"""
        meta = record.get("m") or {}
        return meta.get("scope") != "request" and "message_count" not in meta

    def latest_agent_summary(
        self,
        workdir: str,
        session_id: str,
        agent: str,
        *,
        log_only: bool = False,
    ) -> dict[str, Any] | None:
        """读取角色摘要，日志投影只接收具有真实覆盖边界的摘要。"""

        if not re.fullmatch(r"[A-Za-z0-9_-]+", str(agent)):
            raise ValueError("非法智能体名称")
        path = self.session_dir(workdir, session_id) / "agents" / str(agent) / "sum.jsonl"
        with self.lock:
            records = self._read_session_file(path)
        return next((
            rec for rec in reversed(records)
            if rec.get("tl") == "memory" and rec.get("k") == "summary"
            and (rec.get("m") or {}).get("agent") == agent
            and (not log_only or self._log_summary(rec))
        ), None)

    def write_agent_summary(
        self,
        workdir: str,
        session_id: str,
        agent: str,
        summary: str,
        *,
        cutoff: int = 0,
        context_tokens: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """追加由摘要器生成的 Agent 记忆，原始日志永不删除。"""

        if not re.fullmatch(r"[A-Za-z0-9_-]+", str(agent)):
            raise ValueError("非法智能体名称")
        clean = str(summary).strip()
        if not clean:
            raise ValueError("Agent 摘要不能为空")
        with self.lock:
            session_dir = self.session_dir(workdir, session_id)
            all_records = self._read_all_records(session_dir)
            summary_id = max((int(rec.get("id", 0)) for rec in all_records), default=0) + 1
            payload = {
                "scope": "agent",
                "agent": str(agent),
                "cutoff": int(cutoff),
                "context_tokens": max(0, int(context_tokens)),
                **(metadata or {}),
            }
            record = {
                "id": summary_id,
                "ts": utc_stamp(),
                "ag": str(agent),
                "tl": "memory",
                "k": "summary",
                "out": clean,
                "m": payload,
            }
            path = session_dir / "agents" / str(agent) / "sum.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                fh.flush()
            self.last_ids[session_dir] = summary_id
            self.session_index[self._safe_session_id(session_id)] = str(Path(workdir).resolve())
            return record

    def archive_raw_messages(
        self,
        workdir: str,
        session_id: str,
        agent: str,
        messages: list[dict[str, Any]],
        *,
        summary_id: int | None = None,
    ) -> dict[str, Any] | None:
        """在请求级压缩替换活动上下文前，把原始消息完整归档到独立文件。

        ``raw.jsonl`` 不进入活动读取视图和前端历史列表，只在缺失记忆回查时
        由一次性历史查找会话按需检索。
        """

        if not re.fullmatch(r"[A-Za-z0-9_-]+", str(agent)):
            raise ValueError("非法智能体名称")
        if not messages:
            return None
        record = {
            "ts": utc_stamp(),
            "ag": str(agent),
            "tl": "memory",
            "k": "raw_archive",
            "summary_id": summary_id,
            "messages": messages,
        }
        with self.lock:
            path = self.session_dir(workdir, session_id) / "agents" / str(agent) / "raw.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                fh.flush()
            self.session_index[self._safe_session_id(session_id)] = str(Path(workdir).resolve())
        return record

    def has_recallable_memory(self, workdir: str, session_id: str) -> bool:
        """在不创建目录的前提下判断当前会话是否存在可询问的角色历史或压缩记忆。"""

        try:
            safe_id = self._safe_session_id(session_id)
        except ValueError:
            return False
        session_dir = self.project_path(workdir) / "sessions" / safe_id
        if not session_dir.is_dir():
            return False
        candidates = [
            session_dir / "chat.jsonl",
            session_dir / "tasks.jsonl",
            *(p for p in session_dir.glob("agents/*/sum.jsonl") if p.parent.name != "llm"),
            *(p for p in session_dir.glob("agents/*/log.jsonl") if p.parent.name != "llm"),
            *(p for p in session_dir.glob("agents/*/raw.jsonl") if p.parent.name != "llm"),
        ]
        return any(path.is_file() and path.stat().st_size > 0 for path in candidates)

    def has_compressed_memory(self, workdir: str, session_id: str) -> bool:
        """判断当前会话是否已产生角色压缩摘要或原始消息归档。"""

        try:
            safe_id = self._safe_session_id(session_id)
        except ValueError:
            return False
        session_dir = self.project_path(workdir) / "sessions" / safe_id
        if not session_dir.is_dir():
            return False
        candidates = [
            *session_dir.glob("agents/*/sum.jsonl"),
            *session_dir.glob("agents/*/raw.jsonl"),
        ]
        return any(path.is_file() and path.stat().st_size > 0 for path in candidates)

    def active_agent_memory(
        self,
        workdir: str,
        session_id: str,
        agent: str,
        *,
        recent_limit: int = 12,
        max_chars: int = 12_000,
    ) -> dict[str, Any]:
        """读取负责角色当前持有的压缩记忆与未压缩活跃尾部，不含已折叠的原始历史。"""

        if not re.fullmatch(r"[A-Za-z0-9_-]+", str(agent)):
            raise ValueError("非法智能体名称")
        safe_id = self._safe_session_id(session_id)
        session_dir = self.project_path(workdir) / "sessions" / safe_id
        if not session_dir.is_dir():
            return {
                "agent": str(agent),
                "log_summary": "",
                "request_summary": "",
                "cutoff": 0,
                "recent_entries": [],
                "has_memory": False,
                "has_compressed_history": False,
            }
        with self.lock:
            sum_path = session_dir / "agents" / str(agent) / "sum.jsonl"
            log_path = session_dir / "agents" / str(agent) / "log.jsonl"
            raw_path = session_dir / "agents" / str(agent) / "raw.jsonl"
            summaries = [
                rec
                for rec in self._read_session_file(sum_path)
                if rec.get("tl") == "memory"
                and rec.get("k") == "summary"
                and (rec.get("m") or {}).get("agent") == str(agent)
            ]
            log_summary = next((rec for rec in reversed(summaries) if self._log_summary(rec)), None)
            request_summary = next((rec for rec in reversed(summaries) if not self._log_summary(rec)), None)
            cutoff = int((log_summary.get("m") or {}).get("cutoff", 0)) if log_summary else 0
            agent_logs = self._read_session_file(log_path)
            active_tail = [rec for rec in agent_logs if int(rec.get("id", 0)) > cutoff]
            recent_records = active_tail[-max(1, int(recent_limit)) :]
            has_compressed = bool(log_summary or request_summary or (raw_path.is_file() and raw_path.stat().st_size > 0))
            if not has_compressed and len(active_tail) > len(recent_records):
                has_compressed = True
            entries: list[str] = []
            remaining = max(1_000, int(max_chars))

            def add_entry(text: str) -> None:
                nonlocal remaining
                clean = str(text or "").strip()
                if not clean or remaining <= 0:
                    return
                piece = clean[:remaining]
                entries.append(piece)
                remaining -= len(piece)

            if str(agent) == "manager":
                chat_records = self._read_session_file(session_dir / "chat.jsonl")
                history_messages = self._history_messages(chat_records)
                if len(history_messages) > recent_limit:
                    has_compressed = True
                for item in history_messages[-max(1, int(recent_limit)) :]:
                    role = "用户" if item["role"] == "user" else "Agent"
                    add_entry(f"[对话/{item['id']}] {role}：{str(item['content'])[:1_200]}")

            for rec in recent_records:
                add_entry(self._format_memory_record(rec, max_len=1_200))

            if str(agent) == "planner":
                states = [rec for rec in agent_logs if rec.get("tl") == "state" and int(rec.get("id", 0)) > cutoff]
                for rec in states[-2:]:
                    meta = rec.get("m") if isinstance(rec.get("m"), dict) else {}
                    md = str(meta.get("markdown") or "")
                    if md and remaining > 200:
                        add_entry(f"[计划状态/{rec.get('id')}] {md[:min(2_400, remaining)]}")

        log_text = str(log_summary.get("out") or "").strip() if log_summary else ""
        req_text = str(request_summary.get("out") or "").strip() if request_summary else ""
        if req_text == log_text:
            req_text = ""
        return {
            "agent": str(agent),
            "log_summary": log_text,
            "request_summary": req_text,
            "cutoff": cutoff,
            "recent_entries": entries,
            "has_memory": bool(log_text or req_text or entries),
            "has_compressed_history": has_compressed,
        }

    def read_raw_history(
        self,
        workdir: str,
        session_id: str,
        *,
        agent: str | None = None,
    ) -> list[dict[str, Any]]:
        """只读读取保留在磁盘上的全部原始历史记录，不写入或创建任何文件。"""

        if agent is not None and not re.fullmatch(r"[A-Za-z0-9_-]+", str(agent)):
            raise ValueError("非法智能体名称")
        safe_id = self._safe_session_id(session_id)
        session_dir = self.project_path(workdir) / "sessions" / safe_id
        if not session_dir.is_dir():
            return []
        with self.lock:
            log_paths: list[tuple[str, Path]] = []
            raw_paths: list[tuple[str, Path]] = []
            if agent is None:
                log_paths.append(("chat", session_dir / "chat.jsonl"))
                log_paths.append(("tasks", session_dir / "tasks.jsonl"))
                for path in sorted(session_dir.glob("agents/*/log.jsonl")):
                    log_paths.append((f"agent:{path.parent.name}", path))
                for path in sorted(session_dir.glob("agents/*/raw.jsonl")):
                    raw_paths.append((f"raw:{path.parent.name}", path))
            else:
                safe_agent = str(agent)
                if safe_agent == "manager":
                    log_paths.append(("chat", session_dir / "chat.jsonl"))
                    log_paths.append(("tasks", session_dir / "tasks.jsonl"))
                log_paths.append((f"agent:{safe_agent}", session_dir / "agents" / safe_agent / "log.jsonl"))
                raw_paths.append((f"raw:{safe_agent}", session_dir / "agents" / safe_agent / "raw.jsonl"))

            entries: list[dict[str, Any]] = []
            for source, path in log_paths:
                for rec in self._read_session_file(path):
                    if rec.get("tl") == "memory" and rec.get("k") == "summary":
                        continue
                    entries.append({**rec, "_source": source})
            for source, path in raw_paths:
                for batch_idx, rec in enumerate(self._read_session_file(path), start=1):
                    messages = rec.get("messages")
                    if not isinstance(messages, list):
                        continue
                    summary_id = rec.get("summary_id")
                    for msg_idx, message in enumerate(messages, start=1):
                        if not isinstance(message, dict):
                            continue
                        text = self._raw_message_text(message)
                        if not text:
                            continue
                        entries.append(
                            {
                                "id": f"raw-{rec.get('ag', 'unknown')}-{summary_id or batch_idx}-{msg_idx}",
                                "ts": str(rec.get("ts") or ""),
                                "ag": str(rec.get("ag") or ""),
                                "tl": "raw_archive",
                                "k": str(message.get("role") or "message"),
                                "out": text,
                                "m": {"summary_id": summary_id, "role": message.get("role")},
                                "_source": source,
                            }
                        )
        entries.sort(key=lambda item: (str(item.get("ts") or ""), str(item.get("id") or "")))
        return entries

    def search_raw_history(
        self,
        workdir: str,
        session_id: str,
        query: str,
        *,
        agent: str | None = None,
        keywords: list[str] | None = None,
        max_chars: int = 24_000,
        max_hits: int = 24,
    ) -> list[dict[str, Any]]:
        """按关键词和语义片段在原始历史记录中检索最相关摘录。"""

        terms = self._extract_search_terms(query, keywords or [])
        primary = self.read_raw_history(workdir, session_id, agent=agent)
        scored = self._score_raw_records(primary, terms, preferred_agent=agent)
        matched = [item for item in scored if item["score"] > 0]
        if agent is not None and len(matched) < 3:
            seen_keys = {(str(item["id"]), str(item["source"])) for item in matched}
            full = self.read_raw_history(workdir, session_id, agent=None)
            for item in self._score_raw_records(full, terms, preferred_agent=agent):
                key = (str(item["id"]), str(item["source"]))
                if item["score"] > 0 and key not in seen_keys:
                    seen_keys.add(key)
                    matched.append(item)
            matched.sort(key=lambda item: (-item["score"], item["order"]))

        if matched:
            selected = matched[: max(1, int(max_hits))]
        else:
            fallback_pool = primary or self.read_raw_history(workdir, session_id, agent=None)
            selected = self._fallback_raw_samples(fallback_pool, max_hits=max_hits)

        results: list[dict[str, Any]] = []
        remaining = max(1_000, int(max_chars))
        for item in selected:
            if remaining <= 0:
                break
            excerpt = str(item["excerpt"])[: min(remaining, 2_200)]
            if not excerpt:
                continue
            results.append(
                {
                    "id": item["id"],
                    "ts": item["ts"],
                    "ag": item["ag"],
                    "tl": item["tl"],
                    "k": item["k"],
                    "source": item["source"],
                    "score": item["score"],
                    "excerpt": excerpt,
                }
            )
            remaining -= len(excerpt)
        return results

    @staticmethod
    def _raw_message_text(message: dict[str, Any]) -> str:
        """把归档的原始对话消息展开为可检索文本。"""

        content = message.get("content", "")
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") in {"text", "input_text"}:
                    parts.append(str(item.get("text") or ""))
                elif isinstance(item, dict) and item.get("type") in {"image", "input_image", "image_url"}:
                    parts.append("[图片附件]")
            content = "\n".join(parts)
        text = str(content or "").strip()
        tool_calls = message.get("tool_calls")
        if tool_calls:
            text += "\n工具调用：" + json.dumps(tool_calls, ensure_ascii=False)
        return text.strip()

    @staticmethod
    def _format_memory_record(rec: dict[str, Any], *, max_len: int = 1_600) -> str:
        """将单条记忆记录格式化为可供角色阅读或检索的文本。"""

        out = str(rec.get("out") or "").strip()
        meta = rec.get("m") if isinstance(rec.get("m"), dict) else {}
        extras: list[str] = []
        for key in ("goal", "summary", "markdown", "questions", "answers", "tests", "issues", "data", "commands", "title"):
            value = meta.get(key)
            if value:
                serialized = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                if serialized and serialized not in out:
                    extras.append(f"{key}={serialized}")
        body = out if not extras else (f"{out}\n" + "\n".join(extras) if out else "\n".join(extras))
        header = f"[{rec.get('id')}] {rec.get('ag')}/{rec.get('tl')}/{rec.get('k')}"
        return f"{header}\n{body[:max_len]}"

    @staticmethod
    def _extract_search_terms(query: str, keywords: list[str]) -> list[str]:
        """从中文与英文问题中提取用于原始历史检索的关键词。"""

        stop_words = {
            "什么", "怎么", "如何", "为什么", "是否", "哪些", "哪个", "哪里", "多少",
            "之前", "刚才", "以前", "历史", "记录", "记忆", "上下文", "缺失", "内容",
            "信息", "详情", "具体", "一下", "一下吗", "请问", "帮忙", "查询", "查找",
            "负责", "角色", "部分", "这个", "那个", "需要", "可以", "关于",
        }
        terms: list[str] = []
        for kw in keywords:
            clean = str(kw or "").strip()
            if clean and clean.lower() not in {item.lower() for item in terms}:
                terms.append(clean)
        raw_query = str(query or "").strip()
        for token in re.findall(r"[A-Za-z0-9_./:-]{2,}", raw_query):
            if token.lower() not in {item.lower() for item in terms}:
                terms.append(token)
        for span in re.findall(r"[\u4e00-\u9fff]{2,}", raw_query):
            if span not in stop_words and len(span) <= 8 and span not in terms:
                terms.append(span)
            for size in (4, 3, 2):
                for idx in range(0, max(0, len(span) - size + 1)):
                    gram = span[idx : idx + size]
                    if gram not in stop_words and gram not in terms:
                        terms.append(gram)
                        if len(terms) >= 36:
                            return terms
        return terms[:36]

    def _score_raw_records(
        self,
        records: list[dict[str, Any]],
        terms: list[str],
        *,
        preferred_agent: str | None = None,
    ) -> list[dict[str, Any]]:
        """计算每条原始历史记录与查询词的相关性，并截取命中点附近上下文。"""

        scored: list[dict[str, Any]] = []
        lower_terms = [term.lower() for term in terms if term]
        for order, rec in enumerate(records):
            text = self._format_memory_record(rec, max_len=24_000)
            lower_text = text.lower()
            score = 0.0
            first_pos = -1
            for term in lower_terms:
                pos = lower_text.find(term)
                if pos != -1:
                    score += 3.0 if len(term) >= 4 else 1.5
                    if first_pos == -1 or pos < first_pos:
                        first_pos = pos
            if score <= 0:
                continue
            if preferred_agent and str(rec.get("ag") or "") == preferred_agent:
                score += 1.5
            if rec.get("tl") in {"input", "guidance", "final", "state", "raw_archive"}:
                score += 1.0
            if first_pos >= 0 and len(text) > 2_000:
                start = max(0, first_pos - 400)
                end = min(len(text), first_pos + 1_600)
                excerpt = ("…" if start > 0 else "") + text[start:end] + ("…" if end < len(text) else "")
            else:
                excerpt = text[:2_000]
            scored.append(
                {
                    "id": rec.get("id"),
                    "ts": str(rec.get("ts") or ""),
                    "ag": str(rec.get("ag") or ""),
                    "tl": str(rec.get("tl") or ""),
                    "k": str(rec.get("k") or ""),
                    "source": str(rec.get("_source") or ""),
                    "score": score,
                    "order": order,
                    "excerpt": excerpt,
                }
            )
        scored.sort(key=lambda item: (-item["score"], item["order"]))
        return scored

    def _fallback_raw_samples(
        self,
        records: list[dict[str, Any]],
        *,
        max_hits: int = 16,
    ) -> list[dict[str, Any]]:
        """关键词未直接命中时，抽取关键状态及首尾原始记录交给查找会话判别。"""

        if not records:
            return []
        picked_indices: list[int] = []
        for idx, rec in enumerate(records):
            if self._critical(rec) or rec.get("tl") == "raw_archive":
                picked_indices.append(idx)
        for idx in list(range(min(4, len(records)))) + list(range(max(0, len(records) - 6), len(records))):
            if idx not in picked_indices:
                picked_indices.append(idx)
        picked_indices = sorted(dict.fromkeys(picked_indices))[-max(1, int(max_hits)) :]
        samples: list[dict[str, Any]] = []
        for order, idx in enumerate(picked_indices):
            rec = records[idx]
            samples.append(
                {
                    "id": rec.get("id"),
                    "ts": str(rec.get("ts") or ""),
                    "ag": str(rec.get("ag") or ""),
                    "tl": str(rec.get("tl") or ""),
                    "k": str(rec.get("k") or ""),
                    "source": str(rec.get("_source") or ""),
                    "score": 0.0,
                    "order": order,
                    "excerpt": self._format_memory_record(rec, max_len=1_600),
                }
            )
        return samples

    def maybe_compress(
        self,
        workdir: str,
        session_id: str,
        ctx: int,
        *,
        agent: str | None = None,
        summarize: Callable[[list[dict[str, Any]], str], str] | None = None,
    ) -> dict[str, Any] | None:
        """按上下文窗口追加压缩视图，同时保留原始记录。

        ``agent`` 为空时保留旧的整会话压缩行为，兼容历史调用方；Harness
        运行时会传入具体角色，使每个角色只压缩自己的 ``log.jsonl``，并写入
        对应的 ``agents/<role>/sum.jsonl``。运行时传入 ``summarize`` 后，摘要由
        摘要模型生成；没有摘要器时保留旧的规则型兼容路径。
        """

        with self.lock:
            session_dir = self.session_dir(workdir, session_id)
            session_identity = session_dir.stat().st_ino
            max_chars = max(int(ctx * 4 * 0.65), 1000)
            if agent is None:
                records = self._read_all_records(session_dir, include_summaries=False)
                summary_path = session_dir / "agents" / "manager" / "sum.jsonl"
                previous = [
                    rec
                    for rec in self._read_all_records(session_dir)
                    if rec.get("tl") == "memory" and rec.get("k") == "summary"
                    and not (rec.get("m") or {}).get("agent")
                ]
                scope = "session"
                summary_agent = "manager"
            else:
                if not re.fullmatch(r"[A-Za-z0-9_-]+", str(agent)):
                    raise ValueError("非法智能体名称")
                safe_agent = str(agent)
                log_path = session_dir / "agents" / safe_agent / "log.jsonl"
                records = self._read_session_file(log_path)
                summary_path = session_dir / "agents" / safe_agent / "sum.jsonl"
                previous = [
                    rec
                    for rec in self._read_session_file(summary_path)
                    if rec.get("tl") == "memory" and rec.get("k") == "summary"
                    and self._log_summary(rec) and (rec.get("m") or {}).get("agent") == safe_agent
                ]
                scope = "agent"
                summary_agent = safe_agent

            latest_cutoff = max((int(rec.get("id", 0)) for rec in records), default=0)
            previous_cutoff = int((previous[-1].get("m") or {}).get("cutoff", 0)) if previous else 0
            if previous_cutoff >= latest_cutoff:
                return None
            eligible = [rec for rec in records if int(rec.get("id", 0)) > previous_cutoff]
            previous_text = str(previous[-1].get("out") or "") if previous else ""
            record_size = self._records_size(eligible) + len(previous_text)
            if not eligible or record_size <= max_chars:
                return None

            # 限制的是待处理记录和摘要本身；已覆盖的日志不会计入下一次阈值。
            keep_recent = min(20, max(2, len(eligible) // 5))
            tail_budget = max(500, max_chars // 3)
            recent_size = 0
            recent_count = 0
            for record in reversed(eligible):
                cost = self._records_size([record])
                if recent_count >= keep_recent or recent_size + cost > tail_budget:
                    break
                recent_size += cost
                recent_count += 1
            candidates = eligible[:len(eligible) - recent_count]
            if not candidates:
                return None
            latest_cutoff = int(candidates[-1]["id"])
            previous_id = int(previous[-1]["id"]) if previous else 0

        # 远程摘要期间其他会话可以读写；提交时检查是否已有更新的摘要。
        summary_text = summarize(candidates, previous_text).strip() if summarize else ""
        summary_source = "llm" if summary_text else "heuristic"
        runtime_counts: dict[str, int] = {}
        runtime_latest: dict[str, str] = {}
        for rec in candidates:
            if self._critical(rec):
                continue
            key = f"{rec.get('ag', '')}/{rec.get('tl', '')}/{rec.get('k', '')}"
            runtime_counts[key] = runtime_counts.get(key, 0) + 1
            runtime_latest[key] = str(rec.get("out", ""))[-240:]
        detail = [
            {"key": key, "count": runtime_counts[key], "latest": runtime_latest[key]}
            for key in sorted(runtime_counts)[:16]
        ]
        if not summary_text:
            evidence = [
                f"[{rec.get('id')}] {rec.get('k')}：{str(rec.get('out') or '')[:320]}"
                for rec in candidates[-6:]
            ]
            summary_text = "\n".join(
                part for part in [f"{summary_agent} 旧运行过程已折叠，原始日志可回查。",
                                 previous_text[:950], *evidence] if part
            )
        summary_text = summary_text[:4_000]

        with self.lock:
            if not session_dir.is_dir() or session_dir.stat().st_ino != session_identity:
                return None
            latest = [
                rec for rec in self._read_session_file(summary_path)
                if rec.get("tl") == "memory" and rec.get("k") == "summary"
                and self._log_summary(rec)
                and (rec.get("m") or {}).get("agent") == agent
            ]
            if (int(latest[-1]["id"]) if latest else 0) != previous_id:
                return None
            if scope == "agent":
                summary = self.write_agent_summary(
                    workdir,
                    session_id,
                    summary_agent,
                    summary_text,
                    cutoff=latest_cutoff,
                    context_tokens=int(ctx),
                    metadata={
                        "scope": scope,
                        "old_count": len(candidates),
                        "record_chars": record_size,
                        "threshold_chars": max_chars,
                        "runtime": detail,
                        "summary_source": summary_source,
                        "kept_recent": recent_count,
                    },
                )
            else:
                # 兼容旧的无 agent 调用：它仍表示整会话摘要，不能被新
                # 角色摘要读取器误认为是 manager 的独立摘要。
                all_records = self._read_all_records(session_dir)
                summary_id = max((int(rec.get("id", 0)) for rec in all_records), default=0) + 1
                summary = {
                    "id": summary_id,
                    "ts": utc_stamp(),
                    "ag": "manager",
                    "tl": "memory",
                    "k": "summary",
                    "out": summary_text,
                    "m": {
                        "scope": "session",
                        "agent": None,
                        "old_count": len(candidates),
                        "cutoff": latest_cutoff,
                        "record_chars": record_size,
                        "context_tokens": int(ctx),
                        "threshold_chars": max_chars,
                        "runtime": detail,
                        "summary_source": summary_source,
                        "kept_recent": recent_count,
                    },
                }
                summary_path.parent.mkdir(parents=True, exist_ok=True)
                with summary_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(summary, ensure_ascii=False, separators=(",", ":")) + "\n")
                    fh.flush()
                self.last_ids[session_dir] = summary_id
            return {
                "agent": summary_agent,
                "scope": scope,
                "summary_id": summary["id"],
                "cutoff": latest_cutoff,
                "old_count": len(candidates),
                "record_chars": record_size,
                "context_tokens": int(ctx),
                "threshold_chars": max_chars,
                "summary_source": summary_source,
                "kept_recent": recent_count,
                "summary_path": str(summary_path.relative_to(self.root)),
            }

    def _read_project_workdir(self, project_dir: Path) -> str:
        """从项目 project.md 中读取真实项目路径。"""

        meta_path = project_dir / "meta.json"
        if meta_path.exists():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                workdir = str(data.get("workdir") or "").strip()
                if workdir:
                    return workdir
            except (OSError, json.JSONDecodeError, TypeError):
                pass

        project_md = project_dir / "project.md"
        if not project_md.exists():
            return ""
        text = project_md.read_text(encoding="utf-8")
        marker = "项目路径：`"
        if marker not in text:
            return ""
        start = text.find(marker) + len(marker)
        end = text.find("`", start)
        return text[start:end] if end != -1 else ""

    def _session_summary(self, workdir: str, path: Path) -> dict[str, Any] | None:
        """把一个会话 jsonl 文件转换成历史弹窗需要的摘要。"""

        records = self._read_all_records(path, include_summaries=False)
        if not records:
            return None
        messages = self._history_messages(records)
        records_by_id = {str(rec.get("id", "")): rec for rec in records}
        for message in messages:
            if message["role"] != "user":
                continue
            rec = records_by_id.get(message["id"], {})
            meta = rec.get("m") if isinstance(rec.get("m"), dict) else {}
            attachments = []
            for file_id in meta.get("attachments", []) if isinstance(meta.get("attachments"), list) else []:
                try:
                    info = self.file_info(workdir, path.name, str(file_id))
                except (ValueError, FileNotFoundError, OSError, KeyError, TypeError, json.JSONDecodeError):
                    continue
                attachments.append({key: info[key] for key in ("id", "name", "mime", "size")})
                attachments[-1]["url"] = f"/api/sessions/{path.name}/files/{info['id']}"
            if attachments:
                message["attachments"] = attachments
        events = self._history_events(records)
        title = self._session_title(records) or path.name
        last = records[-1]
        from api.schema import TaskResult

        result = None
        for rec in reversed(records):
            if rec.get("ag") == "manager" and rec.get("tl") == "final" and rec.get("k") == "result":
                try:
                    result = TaskResult.model_validate(rec.get("m") or {}).model_dump()
                except ValueError:
                    pass
                break
        return {
            "id": path.name,
            "title": title,
            "workdir": workdir,
            "updated_at": str(last.get("ts", "")),
            "interrupted": self._records_interrupted(records),
            "messages": messages,
            "events": events,
            "result": result,
            **self._session_capabilities(records),
        }

    def _read_session_file(self, path: Path) -> list[dict[str, Any]]:
        """直接读取指定 jsonl 文件，不根据 workdir/session_id 重新计算路径。"""

        records: list[dict[str, Any]] = []
        if not path.exists():
            return records
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(record, dict):
                        records.append(record)
        return records

    def _read_all_records(
        self,
        session_dir: Path,
        *,
        include_summaries: bool = True,
    ) -> list[dict[str, Any]]:
        """合并会话内各独立日志，仅在读取视图时按全局 id 排序。"""

        if not session_dir.is_dir():
            return []
        paths = [session_dir / "chat.jsonl", session_dir / "tasks.jsonl"]
        paths.extend(session_dir.glob("agents/*/log.jsonl"))
        if include_summaries:
            paths.extend(session_dir.glob("agents/*/sum.jsonl"))
        records: list[dict[str, Any]] = []
        for path in paths:
            records.extend(self._read_session_file(path))
        records.sort(key=lambda rec: (int(rec.get("id", 0)), str(rec.get("ts", ""))))
        return records

    def _active_records(self, session_dir: Path) -> list[dict[str, Any]]:
        """返回压缩后的逻辑视图，原始文件不会被删除或重写。"""

        records = self._read_all_records(session_dir)
        summaries = [
            rec for rec in records if rec.get("tl") == "memory" and rec.get("k") == "summary" and self._log_summary(rec)
        ]
        raw = [rec for rec in records if rec.get("tl") != "memory" or rec.get("k") != "summary"]
        if not summaries:
            return raw

        # 旧版本的整会话摘要优先沿用旧视图，保证已有会话恢复语义不变。
        session_summaries = [
            rec for rec in summaries
            if not (rec.get("m") or {}).get("agent")
        ]
        legacy = session_summaries[-1] if session_summaries else None

        # 新版本按角色分别压缩。没有该角色摘要的日志保持完整，角色之间互不
        # 折叠；这样每个 Agent 都可以依据自己的模型 ctx 独立控制上下文预算。
        latest_by_agent: dict[str, dict[str, Any]] = {}
        for summary in summaries:
            agent = str((summary.get("m") or {}).get("agent") or "").strip()
            if agent:
                previous = latest_by_agent.get(agent)
                if previous is None or int(summary.get("id", 0)) > int(previous.get("id", 0)):
                    latest_by_agent[agent] = summary
        active: list[dict[str, Any]] = []
        covered_agents = set(latest_by_agent)
        for agent, summary in latest_by_agent.items():
            cutoff = int((summary.get("m") or {}).get("cutoff", 0))
            agent_raw = [rec for rec in raw if str(rec.get("ag", "")) == agent]
            critical = [rec for rec in agent_raw if int(rec.get("id", 0)) <= cutoff and self._critical(rec)]
            recent = [rec for rec in agent_raw if int(rec.get("id", 0)) > cutoff]
            if len(recent) < 20:
                recent_ids = {int(rec.get("id", 0)) for rec in agent_raw[-(20 - len(recent)) :]}
                recent = [
                    self._compact_record(rec)
                    for rec in agent_raw
                    if int(rec.get("id", 0)) in recent_ids and rec not in critical
                ] + recent
            active.extend([summary] + critical[-16:] + recent)
        other = [rec for rec in raw if str(rec.get("ag", "")) not in covered_agents]
        if legacy:
            cutoff = int((legacy.get("m") or {}).get("cutoff", 0))
            # 对话原文用于历史恢复和上下文构造，旧摘要只折叠运行细节。
            active.append(legacy)
            other = [rec for rec in other if int(rec.get("id", 0)) > cutoff or self._critical(rec)]
        active.extend(other)
        unique: dict[int, dict[str, Any]] = {}
        for rec in active:
            unique[int(rec.get("id", 0))] = rec
        summaries_first = [
            rec for _, rec in sorted(unique.items()) if rec.get("k") == "summary"
        ]
        return summaries_first + [
            rec for _, rec in sorted(unique.items()) if rec.get("k") != "summary"
        ]

    @staticmethod
    def _critical(rec: dict[str, Any]) -> bool:
        """在临界区内安全执行记忆存储操作。"""
        return bool(
            rec.get("tl") in {"session", "input", "final", "state", "run", "capability", "task"}
            or rec.get("k")
            in {"message", "result", "pending_plan", "plan_done", "handoff", "outcome", "needs_clarification"}
        )

    def append_task(
        self,
        workdir: str,
        session_id: str,
        agent: str,
        kind: str,
        text: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """写入只包含任务或结果的 Agent 交接记录。"""

        if kind not in {"handoff", "outcome", "needs_clarification"}:
            raise ValueError("非法任务交接类型")
        return self.append(workdir, session_id, agent, "task", kind, text, payload)

    def save_file(
        self,
        workdir: str,
        session_id: str,
        name: str,
        mime: str,
        content: bytes,
    ) -> dict[str, Any]:
        """保存图片附件，返回不含二进制内容的元数据。"""

        if not content or len(content) > 20 * 1024 * 1024:
            raise ValueError("单张图片必须在 1 字节到 20 MiB 之间")
        allowed = {
            "image/png": b"\x89PNG\r\n\x1a\n",
            "image/jpeg": b"\xff\xd8\xff",
            "image/gif": b"GIF8",
            "image/webp": b"RIFF",
        }
        if mime not in allowed or not content.startswith(allowed[mime]):
            raise ValueError("仅支持真实的 PNG、JPEG、WebP 或 GIF 图片")
        if mime == "image/webp" and content[8:12] != b"WEBP":
            raise ValueError("WebP 文件头无效")
        try:
            with Image.open(BytesIO(content)) as image:
                width, height = image.size
                actual_mime = Image.MIME.get(image.format or "", "")
                image.verify()
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
            raise ValueError("图片内容损坏或无法解码") from exc
        if actual_mime != mime or width <= 0 or height <= 0:
            raise ValueError("图片真实格式或尺寸无效")
        if width * height > 100_000_000:
            raise ValueError("图片像素尺寸过大")
        digest = hashlib.sha256(content).hexdigest()
        ext = mimetypes.guess_extension(mime) or ".bin"
        if ext == ".jpe":
            ext = ".jpg"
        folder = self.session_dir(workdir, session_id) / "files"
        path = folder / f"{digest}{ext}"
        if not path.exists():
            path.write_bytes(content)
        index_path = folder / "index.json"
        index = {}
        if index_path.exists():
            try:
                index = json.loads(index_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                index = {}
        info = {
            "id": digest,
            "name": Path(name).name[:160] or f"image{ext}",
            "mime": mime,
            "size": len(content),
            "width": width,
            "height": height,
            "file": path.name,
        }
        index[digest] = info
        self._atomic_write(index_path, json.dumps(index, ensure_ascii=False, indent=2) + "\n")
        return info

    def file_info(self, workdir: str, session_id: str, file_id: str) -> dict[str, Any]:
        """读取附件元数据并返回真实路径。"""

        if not re.fullmatch(r"[0-9a-f]{64}", file_id):
            raise ValueError("非法附件 id")
        folder = self.session_dir(workdir, session_id) / "files"
        index_path = folder / "index.json"
        if not index_path.exists():
            raise FileNotFoundError(file_id)
        index = json.loads(index_path.read_text(encoding="utf-8"))
        info = dict(index.get(file_id) or {})
        if not info:
            raise FileNotFoundError(file_id)
        path = (folder / str(info["file"])).resolve()
        if folder.resolve() not in path.parents or not path.is_file():
            raise FileNotFoundError(file_id)
        info["path"] = path
        return info

    def delete_file(self, workdir: str, session_id: str, file_id: str) -> bool:
        """删除会话附件及索引项。"""

        try:
            info = self.file_info(workdir, session_id, file_id)
        except FileNotFoundError:
            return False
        folder = self.session_dir(workdir, session_id) / "files"
        Path(info["path"]).unlink(missing_ok=True)
        index_path = folder / "index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        index.pop(file_id, None)
        self._atomic_write(index_path, json.dumps(index, ensure_ascii=False, indent=2) + "\n")
        return True

    def _history_messages(self, records: list[dict[str, Any]]) -> list[dict[str, str]]:
        """从完整会话记录中提取前端对话窗口需要恢复的消息。"""

        messages: list[dict[str, str]] = []
        run_index = 0
        seen_compression_notices: set[str] = set()
        for rec in records:
            if rec.get("ag") == "manager" and rec.get("tl") == "run" and rec.get("k") == "start":
                run_index += 1
            if (
                rec.get("ag") == "user"
                and rec.get("tl") in {"input", "guidance"}
                and rec.get("k") == "message"
            ):
                messages.append({"id": str(rec.get("id", "")), "role": "user", "content": str(rec.get("out", ""))})
            if rec.get("ag") == "manager" and rec.get("tl") == "final" and rec.get("k") == "result":
                messages.append(
                    {
                        "id": str(rec.get("id", "")),
                        "role": "agent",
                        "content": self._format_result(rec),
                    }
                )
            if rec.get("ag") == "manager" and rec.get("tl") == "memory_notice" and rec.get("k") == "message":
                meta = rec.get("m") if isinstance(rec.get("m"), dict) else {}
                agent = str(meta.get("agent") or "manager")
                # 新记录带有运行级 key；旧记录没有该字段时按最近的
                # manager/run/start 和角色生成兼容 key。这样历史会话即使
                # 曾经写入多条重复提示，恢复到聊天窗口也只显示一次。
                notice_key = str(meta.get("notice_key") or f"legacy:{run_index}:{agent}")
                if notice_key in seen_compression_notices:
                    continue
                seen_compression_notices.add(notice_key)
                messages.append(
                    {
                        "id": str(rec.get("id", "")),
                        "role": "agent",
                        "content": str(rec.get("out", "")),
                    }
                )
        return messages

    def _history_events(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """从会话记录中恢复全部事件流摘要。"""

        event_records = [rec for rec in records if rec.get("tl") == "event"]
        events: list[dict[str, Any]] = []
        for event_id, rec in enumerate(event_records, start=1):
            meta = rec.get("m") if isinstance(rec.get("m"), dict) else {}
            events.append(
                {
                    "id": event_id,
                    "ts": str(meta.get("event_ts") or rec.get("ts", "")),
                    "agent": str(rec.get("ag", "manager")),
                    "kind": str(rec.get("k", "event")),
                    "msg": str(rec.get("out", "")),
                    "tokens": int(meta.get("tokens", 0) or 0),
                    "data": meta.get("data") if isinstance(meta.get("data"), dict) else (meta.get("usage") if isinstance(meta.get("usage"), dict) else {}),
                }
            )
        return events

    def _session_title(self, records: list[dict[str, Any]]) -> str:
        """从会话记录中计算展示名称，最新 rename 优先。"""

        for rec in reversed(records):
            if rec.get("ag") == "manager" and rec.get("tl") == "session" and rec.get("k") == "rename":
                title = str((rec.get("m") or {}).get("title") or "").strip()
                if title:
                    return title[:60]
        for rec in records:
            if rec.get("ag") == "manager" and rec.get("tl") == "session" and rec.get("k") == "start":
                title = str((rec.get("m") or {}).get("title") or "").strip()
                if title and (rec.get("m") or {}).get("custom"):
                    return title[:60]
                break
        return ""

    def _session_capabilities(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        """从会话记录倒序提取最近一次能力选择。"""

        for rec in reversed(records):
            if rec.get("ag") != "manager" or rec.get("tl") != "capability" or rec.get("k") != "selection":
                continue
            meta = rec.get("m") if isinstance(rec.get("m"), dict) else {}
            skills_raw = meta.get("skills") if isinstance(meta.get("skills"), list) else []
            mcps_raw = meta.get("mcps") if isinstance(meta.get("mcps"), list) else []
            return {
                "skills": list(dict.fromkeys(str(item) for item in skills_raw if str(item))),
                "mcps": list(dict.fromkeys(str(item) for item in mcps_raw if str(item))),
                "container_shell": bool(meta.get("container_shell", True)),
            }
        return {"skills": [], "mcps": [], "container_shell": True}

    def _format_result(self, rec: dict[str, Any]) -> str:
        """把 manager/final/result 记录转换成前端历史对话中的 Agent 文本。"""

        result = rec.get("m") or {}
        lines = [str(result.get("summary") or rec.get("out") or "")]
        files = result.get("files") or []
        tests = result.get("tests") or []
        if files:
            lines.append(f"文件变更：{'、'.join(str(item) for item in files)}")
        if tests:
            checks = []
            for item in tests:
                checks.append(f"{item.get('cmd', '检查')}：{'通过' if item.get('ok') else '失败'}")
            lines.append(f"验证结果：{'；'.join(checks)}")
        if result.get("doc_path"):
            lines.append(f"文档：{result['doc_path']}")
        if result.get("plan_path"):
            lines.append(f"计划：{result['plan_path']}")
        return "\n".join(line for line in lines if line)

    def _ensure_under_projects(self, path: Path) -> None:
        """确认待删除路径位于 memory/data/projects 内，防止误删真实项目。"""

        projects_root = (self.root / "projects").resolve()
        resolved = path.resolve()
        if projects_root != resolved and projects_root not in resolved.parents:
            raise ValueError("非法记忆路径")

    def _safe_session_id(self, session_id: str) -> str:
        """校验会话 id 只包含可安全用于文件名的短字符。"""

        clean = str(session_id).strip()
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", clean) or ".." in clean:
            raise ValueError("非法会话 id")
        return clean

    def _archive_legacy_sessions(self) -> None:
        """把旧版单文件会话移动到独立归档，绝不导入新版活动记忆。"""

        legacy_files = sorted((self.root / "projects").glob("*/sessions/*.jsonl"))
        if not legacy_files:
            return
        archive_root = self.root.parent / "legacy"
        archive_id = utc_stamp().replace(":", "").replace("-", "")
        destination_root = archive_root / archive_id
        manifest: list[dict[str, Any]] = []
        for source in legacy_files:
            relative = source.relative_to(self.root)
            destination = destination_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            content = source.read_bytes()
            manifest.append(
                {
                    "source": relative.as_posix(),
                    "target": destination.relative_to(archive_root).as_posix(),
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "size": len(content),
                }
            )
            source.replace(destination)
        self._atomic_write(
            destination_root / "index.json",
            json.dumps(
                {"version": 1, "archived_at": utc_stamp(), "files": manifest},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )

    def _rebuild_session_index(self) -> None:
        """启动时扫描已有项目，建立会话到工作目录的内存索引。"""

        with self.lock:
            projects_root = self.root / "projects"
            projects_root.mkdir(parents=True, exist_ok=True)
            self.session_index.clear()
            for project_dir in projects_root.glob("*"):
                if not project_dir.is_dir():
                    continue
                workdir = self._read_project_workdir(project_dir)
                if not workdir:
                    continue
                for session_path in (project_dir / "sessions").glob("*"):
                    if session_path.is_dir():
                        self.session_index[session_path.name] = workdir

    def _normalize_existing_timestamps(self) -> None:
        """把已有 JSONL 中的长 ISO 时间迁移为紧凑 UTC 时间。"""

        with self.lock:
            for path in (self.root / "projects").glob("*/sessions/**/*.jsonl"):
                if path.name == "index.json":
                    continue
                records = self._read_session_file(path)
                changed = False
                for rec in records:
                    raw = str(rec.get("ts") or "")
                    if not raw or re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", raw):
                        continue
                    try:
                        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                        if parsed.tzinfo is None:
                            parsed = parsed.replace(tzinfo=UTC)
                        rec["ts"] = parsed.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
                        changed = True
                    except ValueError:
                        continue
                if changed:
                    lines = [json.dumps(rec, ensure_ascii=False, separators=(",", ":")) for rec in records]
                    self._atomic_write(path, "\n".join(lines) + "\n")

    def _records_interrupted(self, records: list[dict[str, Any]]) -> bool:
        """根据已读取记录判断最近一轮运行是否没有正常收尾。"""

        if not records:
            return False
        for rec in reversed(records):
            if rec.get("ag") == "manager" and rec.get("tl") == "run":
                return rec.get("k") == "start"
        last_user = -1
        last_result = -1
        for index, rec in enumerate(records):
            if rec.get("ag") == "user" and rec.get("tl") == "input" and rec.get("k") == "message":
                last_user = index
            if rec.get("ag") == "manager" and rec.get("tl") == "final" and rec.get("k") == "result":
                last_result = index
        if last_user >= 0:
            return last_user > last_result
        has_runtime_record = any(rec.get("tl") != "session" for rec in records)
        return has_runtime_record and last_result < 0

    def _compact_record(self, rec: dict[str, Any]) -> dict[str, Any]:
        """截断一条运行记录中的大文本和工具数据。"""

        compact = dict(rec)
        compact["out"] = str(compact.get("out", ""))[-500:]
        meta = compact.get("m") if isinstance(compact.get("m"), dict) else {}
        compact["m"] = {key: value for key, value in meta.items() if key in {"tokens", "status", "title"}}
        return compact

    def _records_size(self, records: list[dict[str, Any]]) -> int:
        """返回记录序列化后的字符数，用于上下文窗口近似计算。"""

        return sum(len(json.dumps(rec, ensure_ascii=False, separators=(",", ":"))) + 1 for rec in records)

    def _atomic_write(self, path: Path, content: str) -> None:
        """在目标文件同目录写临时文件，再原子替换正式文件。"""

        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(f".{path.name}.{threading.get_ident()}.tmp")
        temp_path.write_text(content, encoding="utf-8")
        temp_path.replace(path)
