"""시선 자식 프로그램을 띄우고 지키는 쪽. 켜 둔 동안 죽으면 restart_s 뒤에 다시 띄운다. 끄면 웹캠도 꺼진다. ROS를 모른다."""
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
        self.closed = None              # 켤 때마다 새로 만든다. None이면 꺼져 있다

    def start(self) -> None:
        with self.lock:
            if self.closed is not None:
                return
            self.closed = threading.Event()
        threading.Thread(target=self._run, args=(self.closed,), daemon=True).start()

    def _run(self, closed) -> None:
        while not closed.is_set():
            try:
                proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=self.env)
            except OSError as e:
                print("시선 프로그램을 못 띄웠어요:", e, flush=True)
                closed.wait(self.restart_s)
                continue
            with self.lock:
                if closed.is_set():                    # 띄우는 사이에 꺼졌다
                    proc.kill()
                else:
                    self.proc = proc
            for line in proc.stdout:
                if not closed.is_set():
                    self._receive(line)
            proc.wait()
            with self.lock:
                if self.proc is proc:
                    self._gone()
            closed.wait(self.restart_s)

    def _gone(self) -> None:
        self.proc, self.gaze = None, None
        for slot in self.waiting.values():             # 기다리는 요청은 바로 실패시킨다
            slot[0].set()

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
            return self.gaze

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
        with self.lock:
            if self.closed is None:
                return
            self.closed.set()
            self.closed, proc = None, self.proc
            self._gone()
        if proc:
            try:
                proc.stdin.close()
                proc.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                proc.kill()
