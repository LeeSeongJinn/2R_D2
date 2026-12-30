"""집어서 건네는 일을 로봇 서버(tools/act/fetch_server.py)에 맡기는 팔. 두산 드라이버를 import하지 않는다.

음성으로 온 전달도 화면으로 온 것과 같은 코드(재기, 모델, 길 검사, 건네기)로 움직이게 한다. 환자 카드, 사람 감시, 정지 유지는 robot 노드가 그대로 맡는다.
서버의 상태를 poll_s마다 물어 손끝 위치와 남은 길을 받는다. 이 물음이 끊기면 서버가 스스로 멈춘다.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import quote

from .real_arm import RobotError

RUNNING = ("working", "handover", "returning", "stopping")


class FetchArm:
    can_deliver = fetches = True

    def __init__(self, c: dict, mode: str, token: str = ""):
        """c: common.yaml의 fetch_link. mode: "mock" 또는 "real". 서버가 다른 쪽이면 전달을 거부한다."""
        self.c, self.mode, self.token = c, mode, token or os.environ.get("ROBOT_TOKEN", "")
        self.lock, self.wake, self.closed = threading.Lock(), threading.Event(), False
        self.last, self.at = {}, 0.0                 # 마지막으로 받은 상태와 받은 시각
        self.near = False                            # robot 노드가 정한 '손이 가까이 있음'. 서버가 물러나지 않고 기다린다
        self.stops = 0                               # 아직 전하지 못한 정지
        self.stop_why = ""                           # 마지막 정지의 이유
        self.why = ""                                # 전달이 안 된 이유
        self.tables, self.tables_rev = [], ""        # 저장한 테이블들 (memory/tables.py brief)
        self.gone = False                            # 마지막 일에서 물건이 환자에게 갔는지 (그 뒤에 멈췄더라도)
        threading.Thread(target=self._watch, daemon=True).start()
        threading.Thread(target=self._stopper, daemon=True).start()

    # ── 서버와 주고받기 ──
    def _call(self, path: str, body=None, timeout: float | None = None, headers: dict | None = None) -> tuple:
        """(HTTP 코드, JSON). 연결이 안 되면 (0, {})."""
        h = {"Content-Type": "application/json", **({"X-Robot-Token": self.token} if self.token else {}), **(headers or {})}
        req = urllib.request.Request(self.c["url"] + path, None if body is None else json.dumps(body, ensure_ascii=False).encode(), h)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.c["timeout_s"]) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, {}
        except (OSError, ValueError):
            return 0, {}

    def _ask(self) -> dict:
        t = time.monotonic()                         # 물은 때의 위치로 친다 (답이 늦으면 그만큼 오래된 값)
        code, d = self._call(f"/state?who=robot&where=1&near={int(self.near)}")
        if code == 200:
            with self.lock:
                self.last, self.at = d, t
        return d if code == 200 else {}

    def _watch(self) -> None:
        while not self.closed:
            rev = self._ask().get("tables", self.tables_rev)
            if rev != self.tables_rev:
                code, got = self._call("/tables")
                if code == 200 and isinstance(got, list):
                    self.tables, self.tables_rev = got, rev
            time.sleep(self.c["poll_s"])

    def _stopper(self) -> None:
        """정지는 전해질 때까지 다시 보낸다."""
        while not self.closed:
            self.wake.wait(0.5)
            self.wake.clear()
            n = self.stops
            # 이유는 헤더로 보낸다. 주소는 그대로라 이유를 모르는 예전 서버도 멈춘다
            if n and self._call("/stop", {}, None, {"X-Stop-Reason": quote(self.stop_why, errors="replace")})[0] == 200:
                with self.lock:
                    self.stops -= n
            elif n:
                time.sleep(self.c["poll_s"])
                self.wake.set()

    def state(self) -> dict:
        """지금 상태. 오래됐으면 {}."""
        with self.lock:
            return dict(self.last) if time.monotonic() - self.at <= self.c["stale_s"] else {}

    def close(self) -> None:
        self.closed = True
        self.wake.set()

    # ── robot 노드가 쓰는 것 ──
    @property
    def fault(self) -> str:
        """비어 있지 않으면 정지를 풀 수 없고 새 일을 받지 않는다."""
        if self.stops:
            return "로봇 서버에 정지를 전하지 못했어요. 비상정지를 누르세요"
        d = self.state()
        if not d:
            return "로봇 서버와 연결이 끊겼어요"
        if d.get("mode") != self.mode:
            return f"로봇 서버가 {d.get('mode')}로 켜져 있어요 ({self.mode}이어야 함)"
        if d.get("state") in RUNNING:                # 화면으로 온 일을 하는 중
            return "로봇이 다른 일을 하고 있어요. 잠시 뒤에 다시 말씀해 주세요"
        return "" if d.get("state") == "idle" else "로봇 터미널에서 확인이 필요해요"

    @property
    def still(self) -> bool:
        """물건을 들고 서서 환자가 받기를 기다리는 중."""
        return bool(self.state().get("waiting"))

    @property
    def feeding(self) -> bool:
        """과자를 들고 입 앞에 선 때부터 제자리에 둘 때까지."""
        return bool(self.state().get("feeding"))

    def finish(self) -> None:
        """다 드셨다고 알린다 (기다리지 않는다). 전하지 못해도 서버가 정한 시간(feeding.yaml wait_s) 뒤에 물러난다."""
        threading.Thread(target=self._call, args=("/done", {}), daemon=True).start()

    def position(self):
        with self.lock:
            tip = self.last.get("tip")
            return None if tip is None else (tuple(tip), self.at)

    def remaining(self) -> list:
        with self.lock:
            return [tuple(p) for p in self.last.get("ahead", [])]

    def bones(self) -> tuple:
        """(지금과 앞으로 지날 자세들의 팔 뼈대, 팔 굵기의 절반). 손끝뿐 아니라 팔꿈치와 손목도 사람에게서 떨어져 있는지 보는 데 쓴다."""
        with self.lock:
            return self.last.get("arm", []), self.last.get("thick", 0.0)

    def can_look(self, place: str) -> bool:
        """테이블 보기는 카메라를 돌려 둔 동안만 (홈으로 되돌린다). 홈에서는 카메라가 이미 테이블을 본다."""
        return place == "table" and bool(self.state().get("turned"))

    def can_look_at(self, point) -> bool:
        return not self.fault                        # 팔이 갈 수 있는지는 서버가 본다 (여기는 lock 안이라 묻지 않는다)

    def look(self, place: str, halt: threading.Event) -> bool:
        return self._job("/home", {"who": "robot"}, halt, lambda phase, holding: None)

    def look_at(self, point, halt: threading.Event) -> bool:
        return self._job("/look", {"point": [float(v) for v in point], "who": "robot"}, halt, lambda phase, holding: None)

    def stop(self, why: str = "") -> None:
        """정지 요청만 남긴다 (기다리지 않는다). why: 서버가 화면과 터미널에 말할 이유."""
        with self.lock:
            self.stop_why = why[:60]                 # 오류 문구는 아주 길 수 있다
            self.stops += 1
        self.wake.set()

    def refuse(self, label: str, destination: str) -> str:
        to = next((x for x in (self.c, self.c["closer"]) if x["destination"] == destination), None)
        if to is None:
            return "모르는 자리"
        if label not in to["items"]:
            return "아직 가져올 수 없는 물건" if to is self.c else "옮길 수 없는 물건"
        return self.fault

    @property
    def undo(self) -> tuple:
        """되돌릴 수 있는 마지막 일의 (id, 이름). 없으면 ("", "")."""
        u = self.state().get("undo") or {}
        return u.get("id", ""), u.get("name", "")

    def put_back(self, i: str, halt: threading.Event, note=lambda phase, holding: None) -> bool:
        """마지막으로 건넨 물건을 원래 자리로. 나머지는 deliver와 같다."""
        return self._job("/undo", {"id": i, "who": "robot"}, halt, note)

    def save_table(self, name: str, halt: threading.Event, note=lambda phase, holding: None) -> bool:
        return self._job("/table/save", {"name": name, "who": "robot"}, halt, note)

    def restore(self, i: str, halt: threading.Event, note=lambda phase, holding: None) -> bool:
        """저장한 테이블대로. 여러 번 옮긴다. 나머지는 deliver와 같다."""
        return self._job("/table/restore", {"id": i, "who": "robot"}, halt, note)

    def deliver(self, label: str, halt: threading.Event, note=lambda phase, holding: None, destination: str = "") -> bool:
        """집어서 건넨다 (destination이 closer면 가까이 민다). 건넸으면 True, 정지·취소·못 집음은 False (이유는 why). 로봇이 멈춰 선 채로 끝났으면 예외.
        note(단계 이름, 쥐고 있는지): 단계가 바뀔 때."""
        to = self.c["closer"] if destination == self.c["closer"]["destination"] else self.c
        return self._job("/fetch", {"item": to["items"][label], "who": "robot"}, halt, note)

    def _job(self, path: str, body: dict, halt, note) -> bool:
        self.why, self.near, self.gone = "", False, False
        code, d = self._call(path, body, self.c["timeout_s"] * 4)
        if code != 202:
            self.why = d.get("error") or "로봇 서버에 연결이 안 돼요"
            if not code:
                self.stop("로봇 서버의 답을 받지 못했어요")      # 답만 잃어버렸을 수 있다. 서버가 일을 시작했더라도 멈추게 한다
                raise RobotError(self.why)
            return False
        if halt.is_set():
            self.stop(self.stop_why)                 # 요청보다 먼저 닿은 정지는 서버가 새 일을 시작하며 지웠다. 다시 보낸다
        job, told, halted_at, asked = d["job"], None, 0.0, time.monotonic()
        while True:
            d = self.state()
            if d.get("done", {}).get("job") == job:      # 끝나자마자 화면이 다음 일을 시켰을 수도 있어 job보다 먼저 본다
                held = d["done"].get("holding", d.get("holding"))      # 끝난 때 쥐고 있는지. 모르면(예전 서버) 알던 대로 둔다
                if held is not None and bool(held) != bool(told and told[1]):
                    note(told[0] if told else "", bool(held))
                break
            if d and d["job"] != job and self.at > asked:
                raise RobotError("맡긴 일의 결과를 받지 못했어요. 로봇 터미널에서 확인해 주세요")      # 서버가 다시 켜졌거나 결과를 놓쳤다
            if d.get("job") == job:
                step = "waiting" if d["state"] == "handover" and d.get("waiting") else d["state"]
                now = (self.c["phases"].get(step, step), d["state"] == "handover" or bool(d.get("holding", told and told[1])))
                if now != told:
                    note(*now)
                    told = now
            if halt.is_set():
                halted_at = halted_at or time.monotonic()
                if time.monotonic() - halted_at > self.c["stop_timeout_s"]:
                    raise RobotError("정지가 확인되지 않습니다. 비상정지 버튼을 누르세요")
            time.sleep(self.c["poll_s"] / 2)
        self.why, self.gone = d["done"]["message"], d["done"]["result"] in ("handed", "gone")
        if d["done"]["result"] in ("handed", "returned", "already", "looked", "saved", "restored"):
            return True
        if d["done"]["result"] in ("halted", "gone") and not halt.is_set():
            raise RobotError(self.why)
        return False
