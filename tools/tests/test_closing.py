"""로봇이 움직이는 중에 프로그램을 끄는 여러 방법: Ctrl+C, kill, 터미널 창 닫기. 모두 정지를 보내고 멈춘 기록을 남겨야 한다. 모의 서버만 쓴다."""
import json
import os
import pty
import shutil
import signal
import socket
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def ask(port: int, path: str, body=None) -> dict:
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=5) as f:
        return json.loads(f.read())


@pytest.mark.parametrize("how", ["ctrl_c", "kill", "window"])
def test_the_server_stops_the_arm_however_it_is_closed(how, tmp_path):
    """창을 닫거나 kill하면 정지 없이 죽어, 로봇이 마지막에 받은 길을 감시 없이 끝까지 갔다 (2026-12-25 코드 검토)."""
    for p in ("ros2_ws/src/bedside_bringup/config", "ros2_ws/src/bedside_robot/config", "ros2_ws/src/bedside_perception/config", "ros2_ws/src/bedside_voice/config"):
        shutil.copytree(ROOT / p, tmp_path / p)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    pid, tty = pty.fork()                                        # 터미널 창 하나를 연 것과 같다
    if not pid:
        signal.signal(signal.SIGHUP, signal.SIG_DFL)              # 시험을 nohup으로 돌리면 창 닫힘을 무시하게 된다
        os.execv(sys.executable, [sys.executable, str(ROOT / "tools/act/fetch_server.py"), "--port", str(port), "--root", str(tmp_path)])
    os.set_blocking(tty, False)
    code, end = None, time.monotonic() + 60
    try:
        while time.monotonic() < end:
            try:
                ask(port, "/state")
                break
            except OSError:
                time.sleep(0.1)
        ask(port, "/fetch", {"item": "휴지"})
        while ask(port, "/state")["state"] not in ("working", "handover") and time.monotonic() < end:
            time.sleep(0.02)
        time.sleep(0.3)
        assert ask(port, "/state")["state"] in ("working", "handover")
        if how == "window":
            os.close(tty)
        else:
            os.kill(pid, signal.SIGINT if how == "ctrl_c" else signal.SIGTERM)
        while code is None and time.monotonic() < end:
            done, status = os.waitpid(pid, os.WNOHANG)
            code = os.waitstatus_to_exitcode(status) if done else time.sleep(0.05)
    finally:
        if code is None:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
    assert code == 0
    last = json.loads((tmp_path / "logs/fetch_server.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert last["result"] == "halted", last


def test_the_robot_node_ends_cleanly_when_its_window_is_closed():
    pytest.importorskip("rclpy")
    pid, tty = pty.fork()
    if not pid:
        signal.signal(signal.SIGHUP, signal.SIG_DFL)              # 시험을 nohup으로 돌리면 창 닫힘을 무시하게 된다
        env = {**os.environ, "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST", "ROS_DOMAIN_ID": str(100 + os.getpid() % 100)}
        env["PYTHONPATH"] = ":".join([str(ROOT / "ros2_ws/src/bedside_robot"), str(ROOT / "ros2_ws/src/bedside_core"), env.get("PYTHONPATH", "")])
        os.execve(sys.executable, [sys.executable, "-m", "bedside_robot.robot_node", "--ros-args", "-p", "arm:=mock", "-p", f"root:={ROOT}"], env)
    time.sleep(5)
    code, end = None, time.monotonic() + 20
    os.close(tty)
    while code is None and time.monotonic() < end:
        done, status = os.waitpid(pid, os.WNOHANG)
        code = os.waitstatus_to_exitcode(status) if done else time.sleep(0.05)
    if code is None:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
    assert code == 0
