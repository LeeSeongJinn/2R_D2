"""Ctrl+C·종료 신호 처리: 정지 명령 → 멈춤 확인 → ROS 종료 → 프로그램 종료.

rclpy 기본 처리(SignalHandlerOptions.ALL)는 Ctrl+C 때 ROS를 먼저 꺼서 정지 명령을 보낼 수 없다.
확인함: 2026-12-15, 가짜 서비스로 실측 (docs/RESULTS.md P1). 그래서 rclpy 처리는 끄고(NO) 여기서 받는다.
"""
from __future__ import annotations

import signal
import sys
import threading
from contextlib import contextmanager

_state = {"hold": 0, "pending": False}


def _on_signal(signum, frame):
    if _state["hold"]:
        _state["pending"] = True                 # 정지 중에 또 누른 Ctrl+C가 정지를 끊지 못하게 미룬다
        return
    raise KeyboardInterrupt


def install() -> None:
    """Ctrl+C, 종료(SIGTERM), 터미널 창 닫기(SIGHUP)를 모두 KeyboardInterrupt로 바꾼다."""
    if threading.current_thread() is not threading.main_thread():
        return
    signal.signal(signal.SIGINT, _on_signal)     # 스크립트에서 &로 실행하면 '무시' 상태로 시작되므로 항상 새로 건다
    signal.signal(signal.SIGTERM, _on_signal)
    if signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN:      # nohup으로 일부러 무시한 경우만 그대로 둔다
        signal.signal(signal.SIGHUP, _on_signal)


@contextmanager
def hold_signals():
    """이 안에서는 신호를 미뤘다가 끝나면 KeyboardInterrupt를 낸다 (이동 명령 전송, 정지 확인처럼 끊기면 안 되는 구간)."""
    _state["hold"] += 1
    try:
        yield
    finally:
        _state["hold"] -= 1
        if _state["hold"] == 0 and _state["pending"]:
            _state["pending"] = False
            raise KeyboardInterrupt


def guarded(main) -> int:
    """로봇을 움직이는 프로그램의 시작점. 정지는 로봇·실행기 코드가 하고, 여기서는 그 뒤에 ROS를 끈다."""
    install()
    try:
        return main()
    except KeyboardInterrupt:
        print("\n중단했습니다. 로봇이 멈췄는지 눈으로 확인하세요", flush=True)
        return 130
    finally:
        rclpy = sys.modules.get("rclpy")
        if rclpy is not None and rclpy.ok():
            rclpy.shutdown()
