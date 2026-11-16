"""以本地原生窗口启动 AI 个人健康与用药安全助手（后台拉起 Streamlit，前台用 pywebview 展示）。"""
import socket
import subprocess
import sys
import time
from pathlib import Path

import webview

APP_DIR = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = 8765


def port_is_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def wait_for_server(host: str, port: int, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if port_is_open(host, port):
            return
        time.sleep(0.3)
    raise TimeoutError(f"Streamlit 服务未能在 {timeout} 秒内启动")


def main() -> None:
    streamlit_proc = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.address", HOST,
            "--server.port", str(PORT),
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false",
        ],
        cwd=APP_DIR,
    )

    try:
        wait_for_server(HOST, PORT)
        webview.create_window(
            "AI 个人健康与用药安全助手",
            f"http://{HOST}:{PORT}",
            width=1280,
            height=860,
            min_size=(960, 640),
        )
        webview.start()
    finally:
        streamlit_proc.terminate()
        try:
            streamlit_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            streamlit_proc.kill()


if __name__ == "__main__":
    main()
