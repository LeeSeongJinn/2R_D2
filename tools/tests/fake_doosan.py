"""두산 드라이버(DSR_ROBOT2)와 RG2의 Modbus를 흉내 낸다. 실제 연결 코드(RealBackend, ActArm, RealArm, Rg2)를 장비 없이 끝까지 돌려 보는 시험용. 로봇을 움직이지 않는다.

모의 팔(act_mock)과 다른 점: 실제 시간으로 움직이고, 명령마다 답이 늦고, 속도가 올랐다 내리고, 출발이 늦고, 정지해도 바로 서지 않고, get_current_posj는 0.1초마다만 바뀌고, 힘에 잡음과 든 물건의 무게가 있다.
여기 숫자는 docs/RESULTS.md와 act.yaml에 적힌 실측을 따른 것이고, 실물이 이렇다는 보장은 아니다.
"""
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
from bedside_core.safety import joint_path  # noqa: E402
from bedside_core.safety.joint_path import split  # noqa: E402
from fake_scene import FakeCamera, FakeWorld  # noqa: E402

RAMP = 0.2                       # 속도를 올리고 내리는 데 쓰는 시간의 비율. 가장 빠를 때가 평균의 1.25배 (act.yaml의 계산 120 → 150mm/s)


def travel(s: float) -> float:
    """시간 비율 0~1 → 간 거리 비율 (사다리꼴 속도)."""
    v = 1 / (1 - RAMP)
    if s < RAMP:
        return v * s * s / (2 * RAMP)
    if s > 1 - RAMP:
        return 1 - v * (1 - s) ** 2 / (2 * RAMP)
    return v * (s - RAMP / 2)


class World(FakeWorld):
    """실제 시간으로 움직이는 팔과 테이블 위 물건."""

    def __init__(self, start, links, bodies, weight_n: float = 5.0):
        super().__init__(start, links, bodies, fast=1.0)
        self.late, self.brake_s, self.weight, self.state = 0.12, 0.25, weight_n, 1       # 출발이 늦는 시간, 서는 데 걸리는 시간
        self.braking, self.rng = None, np.random.default_rng(3)
        self.kick, self.moves = 3.0, []                                                 # 출발할 때 튀는 힘 (N), 움직인 (시작, 끝) 시각

    def _update(self) -> None:
        with self.turn:
            if self.path is None:
                return
            t = time.monotonic()
            r = travel(float(np.clip((t - self.t0 - self.late) / self.seconds, 0.0, 1.0)))
            if self.braking:                                    # 달리던 속도에서 고르게 줄인다
                at, r0, v0 = self.braking
                b = min(t - at, self.brake_s)
                r = min(1.0, r0 + v0 * (b - b * b / (2 * self.brake_s)))
            i = r * (len(self.path) - 1)
            k = min(int(i), len(self.path) - 2) if len(self.path) > 1 else 0
            self.q = self.path[k] + (self.path[k + 1] - self.path[k]) * (i - k) if len(self.path) > 1 else self.path[0].copy()
            if self.w < 0.02 and not self.got:                  # 닫은 손가락으로 상자를 민다
                for q in self.path[self.seen:k + 1:4]:
                    self._shove(joint_path.frame(q, self.links)[0])
            self.seen = max(self.seen, k)
            if r >= 1.0 or (self.braking and t - self.braking[0] >= self.brake_s):
                self.path, self.braking = None, None
                self.moves[-1][1] = t

    def go(self, points, seconds: float) -> None:
        with self.turn:
            now = self.joints()
            self.path, self.t0, self.seconds, self.braking = split(now, points, 0.002), time.monotonic(), seconds, None
            self.seen, self.was = 0, None
            self.moves.append([self.t0, None])
            self.log.append((now, np.array(points), seconds))

    def running(self) -> bool:
        with self.turn:
            self._update()
            return self.path is not None and time.monotonic() - self.t0 > self.late

    def brake(self) -> None:
        with self.turn:
            self._update()
            self.stops += 1
            if self.path is None or self.braking:
                return
            t, h = time.monotonic(), 0.01
            s = float(np.clip((t - self.t0 - self.late) / self.seconds, 0.0, 1.0))
            r = travel(s)
            self.braking = (t, r, (travel(min(1.0, s + h / self.seconds)) - r) / h)

    def pull(self) -> np.ndarray:
        """손목 힘 센서: 잡음, 든 물건, 출발할 때 튀는 힘, 사람이 당기는 힘."""
        f = self.rng.normal(0, 0.4, 3) + self.push + [0, 0, self.hit]
        with self.turn:
            self._update()
            if self.got and self.got[0].up > 0.002 or self.got and self.path is not None:
                f = f - [0, 0, self.weight]
            if self.path is not None and 0 < time.monotonic() - self.t0 - self.late < 0.15:
                f = f + [self.kick, 0, 0]
        return f


def driver(w: World, slow: float = 0.004) -> dict:
    """sys.modules에 넣을 가짜 모듈들: DR_init, DSR_ROBOT2, dsr_msgs2.srv. slow: 한 번 부르는 데 걸리는 시간."""
    dr, init, msgs, srv = (types.ModuleType(n) for n in ("DSR_ROBOT2", "DR_init", "dsr_msgs2", "dsr_msgs2.srv"))
    dr.hang, dr.who, seen = 0.0, set(), {"t": -1.0, "q": None}      # hang: 다음에 부를 때 이만큼 답이 늦다. who: 부른 스레드

    def call(f):
        def go(*a, **k):
            dr.who.add(threading.current_thread().name)
            wait, dr.hang = slow + dr.hang, 0.0
            time.sleep(wait)
            return f(*a, **k)
        return go

    def posj():
        t = time.monotonic()
        if t - seen["t"] > 0.1:                                  # 0.1초마다만 새 값 (2026-12-24 기록)
            seen.update(t=t, q=w.joints())
        return np.degrees(seen["q"]).tolist()

    def move(points, vel, acc, time):                            # noqa: A002 두산 함수의 인자 이름
        assert vel > 0 and acc > 0 and time > 0 and w.state == 1 and w.path is None, "움직이는 중에 또 명령"
        w.go([np.radians(p) for p in points], time)
        return 0

    def tip(extra: float):
        p, r = joint_path.frame(w.joints(), w.links)
        return ([*((p + r @ [0, 0, extra]) * 1000).tolist(), 0.0, 180.0, 0.0], 2)
    dr.posj = lambda *a: list(a)
    dr.amovej = call(lambda p, vel, acc, time: move([p], vel, acc, time))
    dr.amovesj = call(lambda ps, vel, acc, time: move(ps, vel, acc, time))
    dr.check_motion = call(lambda: 2 if w.running() else 0)
    dr.get_robot_state = call(lambda: 2 if w.running() else w.state)
    dr.get_current_posj = call(posj)
    dr.get_tool_force = call(lambda: [*w.pull().tolist(), 0.0, 0.0, 0.0])
    dr.get_current_posx = call(lambda: tip(0.0))
    dr.get_current_tool_flange_posx = call(lambda: tip(-0.213)[0])
    dr.get_tool, dr.get_tcp = call(lambda: "Tool Weight"), call(lambda: "GripperDA_v2")

    class MoveStop:
        class Request:
            stop_mode = None
    srv.MoveStop = MoveStop
    msgs.srv = srv
    return {"DSR_ROBOT2": dr, "DR_init": init, "dsr_msgs2": msgs, "dsr_msgs2.srv": srv}


class StopClient:
    """motion/move_stop 서비스."""
    srv_name = "/dsr01/dsr_controller2/motion/move_stop"

    def __init__(self, w: World):
        self.w, self.at = w, []

    def wait_for_service(self, timeout_sec=None) -> bool:
        return True

    def service_is_ready(self) -> bool:
        return True

    def call_async(self, req):
        from concurrent.futures import Future
        assert req.stop_mode == 1
        f = Future()
        self.at.append(time.monotonic())

        def do():
            self.w.brake()
            f.set_result(types.SimpleNamespace(success=True))
        threading.Timer(0.02, do).start()
        return f


class Modbus:
    """RG2 레지스터. 0 힘, 1 폭, 2 명령, 268 상태, 275 지금 폭. 초당 10cm로 여닫는다."""

    def __init__(self, w: World):
        self.w, self.reg, self.wide, self.to, self.t, self.force = w, {}, 0.1, 0.1, 0.0, []

    def connect(self) -> bool:
        return True

    def _step(self) -> float:
        t = time.monotonic()
        far = min(abs(self.to - self.wide), (t - self.t) * 0.1)
        self.wide, self.t = self.wide + np.sign(self.to - self.wide) * far, t
        return self.wide

    def write_register(self, address, value, *, device_id=1):
        assert device_id == 65
        time.sleep(0.005)
        self.reg[address] = value
        if address == 2 and value == 16:
            self._step()
            want = self.reg[1] / 10000
            self.force.append(self.reg[0] / 10)
            if want < self.wide - 0.02:
                self.w.close_gripper()                           # 손가락 사이의 것을 붙인다
                want = max(want, self.w.w if self.w.got else 0.0008)
            elif want > self.wide + 0.02:
                self.w.open_gripper()
            self.to = want
        return types.SimpleNamespace(isError=lambda: False)

    def read_holding_registers(self, address, *, count=1, device_id=1):
        time.sleep(0.005)
        wide = self._step()
        v = {268: int(abs(self.to - wide) > 1e-4) | (2 if self.w.got else 0), 275: round(wide * 10000)}[address]
        return types.SimpleNamespace(isError=lambda: False, registers=[v])


class Camera(FakeCamera):
    """초당 몇 장씩 계속 찍는 카메라. 물으면 마지막 것을 준다 (cam.TopicCamera처럼)."""

    def __init__(self, arm, pose, scene, dt: float = 0.15):
        super().__init__(arm, pose, scene, dt)
        self.new, self.shot, self.run, self.off = threading.Condition(), super()._shot(), True, False
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        drawn = None
        while self.run:
            t = time.monotonic()
            if not self.off:
                w = self.arm                                     # 그리기가 느려(0.2초) 바쁜 컴퓨터에서 "카메라 끊김"이 된다. 움직이는 동안과 아무것도 안 바뀐 동안은 앞의 그림에 시각만 새로 붙인다
                key = (w.joints().round(6).tolist(), [(b.x, b.y, b.yaw, b.up) for b in w.bodies])
                got = (*self.shot[:2], t, *self.shot[3:]) if w.running() or key == drawn else super()._shot()
                drawn = drawn if w.running() else key
                with self.new:
                    self.shot = got
                    self.new.notify_all()
            time.sleep(max(0.005, self.dt - (time.monotonic() - t)))

    def _shot(self) -> tuple:
        return self.shot

    def read(self, wait_s: float = 1.0) -> tuple:
        with self.new:
            if not self.new.wait_for(lambda: self.shot[2] > self.given, wait_s):
                raise RuntimeError("카메라 사진이 오지 않아요")
            self.given = self.shot[2]
            return self.shot

    def close(self) -> None:
        self.run = False
