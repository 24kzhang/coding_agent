"""E2E 测试共享配置：确保残留服务进程被清理，避免端口占用导致假阴性。"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
PORT = 8125


def _port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _kill_port(port: int) -> None:
    """清理占用目标端口的残留进程（上一次测试残留的 uvicorn）。"""
    if sys.platform == "darwin" or sys.platform.startswith("linux"):
        try:
            out = subprocess.check_output(
                ["lsof", "-ti", f"tcp:{port}"], stderr=subprocess.DEVNULL
            )
            for pid in out.decode().strip().split():
                if pid:
                    subprocess.run(["kill", "-9", pid], stderr=subprocess.DEVNULL)
        except (subprocess.CalledProcessError, FileNotFoundError):
            pass


def pytest_sessionstart(session) -> None:
    """会话启动时清理残留端口，避免新 server 启动失败。"""
    if _port_in_use(PORT):
        _kill_port(PORT)
        time.sleep(0.5)