"""시선 자식 프로그램을 띄우고 지키는 쪽. 죽으면 restart_s 뒤에 다시 띄운다. set_enabled(False)면 내리고 띄우지 않는다. ROS를 모른다."""
from __future__ import annotations

import itertools
import json
import subprocess
import threading

GONE = {"ok": False, "msg": "시선 프로그램이 응답하지 않아요"}


class GazeProcess:
    def __init__(self, cmd: list, env: dict, restart_s: float):
        """env: 지금 환경에 더할 값."""
        import os
        self.cmd, self.env, self.restart_s = cmd, {**os.environ, **env}, restart_s
        self.lock = threading.Lock()
        self.proc, self.gaze, self.waiting = None, None, {}
        self.ids = itertools.count(1)
        self.closed = threading.Event()
        self.enabled = True
        self.wake = threading.Event()      # 기다리던 것을 깨운다 (다시 켬, 끝냄)
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _run(self) -> None:
        while not self.closed.is_set():
            self.wake.clear()
            if not self.enabled:
                self.wake.wait()
                continue
            try:
                proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=self.env)
            except OSError as e:
                print("시선 프로그램을 못 띄웠어요:", e, flush=True)
                self.wake.wait(self.restart_s)
                continue
            with self.lock:
                self.proc = proc
                off = not self.enabled or self.closed.is_set()     # 띄우는 사이에 껐다
            if off:
                self._end(proc)
            for line in proc.stdout:
                self._receive(line)
            proc.wait()
            with self.lock:
                self.proc, self.gaze = None, None
                for slot in self.waiting.values():     # 기다리는 요청은 바로 실패시킨다
                    slot[0].set()
            if self.enabled:
                self.wake.wait(self.restart_s)

    def _receive(self, line: str) -> None:
        try:
            msg = json.loads(line)
            kind = msg["type"]
        except (ValueError, KeyError, TypeError):
            return
        with self.lock:
            if kind == "gaze":
                self.gaze = msg
            elif kind == "reply" and msg.get("id") in self.waiting:
                slot = self.waiting[msg["id"]]
                slot[1] = msg
                slot[0].set()

    def latest(self):
        with self.lock:
            return self.gaze if self.enabled else None

    def set_enabled(self, on: bool) -> None:
        """끄면 자식을 내려 카메라를 놓는다 (최대 2초). 켜면 바로 다시 띄운다."""
        with self.lock:
            self.enabled = on
            proc = self.proc
        if on:
            self.wake.set()
        elif proc:
            self._end(proc)

    @staticmethod
    def _end(proc) -> None:
        try:
            proc.stdin.close()
            proc.wait(timeout=2)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            proc.kill()

    def request(self, cmd: str, timeout: float = 5.0, **kw) -> dict:
        slot = [threading.Event(), None]
        with self.lock:
            proc = self.proc
            if proc is None:
                return dict(GONE)
            rid = next(self.ids)
            self.waiting[rid] = slot
            try:
                proc.stdin.write(json.dumps({"id": rid, "cmd": cmd, **kw}) + "\n")
                proc.stdin.flush()
            except (OSError, ValueError):     # 방금 끈 자식
                self.waiting.pop(rid)
                return dict(GONE)
        slot[0].wait(timeout)
        with self.lock:
            self.waiting.pop(rid, None)
        return slot[1] or dict(GONE)

    def close(self) -> None:
        self.closed.set()
        self.wake.set()
        with self.lock:
            proc = self.proc
        if proc:
            self._end(proc)
