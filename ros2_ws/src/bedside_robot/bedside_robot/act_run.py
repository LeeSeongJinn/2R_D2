"""학습한 모델로 티슈 한 번 뽑기: 멈춰서 본다 → 모델에 묻는다 → 구간 전체를 검사한다 → 움직인다 → 멈춘다, 를 되풀이한다.

두산 드라이버를 import하지 않는다. 팔(arm)이 가져야 할 것:
  joints() rad 6개, width() m, force() N 3개, start_path(points, seconds), moving(), stop() 멈춤 확인까지, close_gripper()
검사에 걸리면 고쳐서 가지 않고 그 자리에 멈춘다. 스스로 다시 시작하지 않는다.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from bedside_core.safety import joint_path


class Halt(RuntimeError):
    """그만둔 이유."""


@dataclass
class Result:
    ok: bool
    reason: str
    closed_at: list = field(default_factory=list)      # 그리퍼를 닫은 손끝 위치 (m)
    segments: int = 0
    peak_n: float = 0.0


def choose(path: np.ndarray, grip: np.ndarray, now, closed: bool, c: dict) -> tuple:
    """답에서 이번에 지나갈 점들과, 그 끝에서 그리퍼를 닫을지. 닫으라는 때가 있으면 거기까지만 간다."""
    n, shut = min(c["use_steps"], len(path)), False
    if not closed:
        k = np.flatnonzero(grip[:n] < 0.5)
        if len(k):
            n, shut = int(k[0]) + 1, True
    out, last = [], np.asarray(now, float)
    for i in sorted(range(n - 1, -1, -c["every"])):
        if np.abs(path[i] - last).max() > c["same"] or not np.isfinite(path[i]).all():
            out.append(path[i])
            last = path[i]
    return out, shut


class ActRun:
    def __init__(self, cfg: dict, arm, camera, policy, watch=lambda: "", say=lambda s: None, before=lambda text: ""):
        """camera(): (BGR 그림, 찍힌 시각 monotonic). watch(): 밖에서 멈춰야 할 이유 (정지 명령, 사람 감시). 없으면 "".
        before(text): 구간을 움직이기 직전에 부른다. 그만둘 이유를 돌려주면 움직이지 않는다."""
        self.c, self.arm, self.camera, self.policy, self.watch, self.say, self.before = cfg, arm, camera, policy, watch, say, before
        self.r = Result(False, "")

    def _tip(self, q):
        return joint_path.pose(q, self.c["limits"]["links"])

    def _stop_if(self) -> None:
        why = self.watch()
        if why:
            raise Halt(why)
        if time.monotonic() > self.end:
            raise Halt("너무 오래 걸려요")

    def _look(self):
        """멈춘 뒤에 찍힌 사진만 쓴다."""
        c = self.c["loop"]
        since = time.monotonic() + c["settle_s"]
        until = since + c["frame_age_s"]
        while True:
            self._stop_if()
            img, t = self.camera()
            if t >= since:
                return img
            if time.monotonic() > until:
                raise Halt("카메라 사진이 오지 않아요")
            time.sleep(c["poll_s"])

    def _move(self, now, points) -> None:
        c, f = self.c, self.c["force"]
        z0, z1 = self._tip(now)[0][2], min(self._tip(p)[0][2] for p in points)
        limit = f["down"] if z1 < z0 and z1 < c["limits"]["low"]["max"][2] else f["travel"]
        base = np.asarray(self.arm.force(), float)
        seconds = joint_path.duration(now, points, c["limits"], c["speed"])
        self._stop_if()
        t0 = time.monotonic()
        self.arm.start_path(points, seconds)
        started, seen_t, seen_p = False, time.monotonic(), self._tip(now)[0]
        while True:
            moving = self.arm.moving()
            started = started or moving
            if not moving and (started or time.monotonic() - t0 > c["loop"]["start_wait_s"]):
                break
            self._stop_if()
            ft = np.asarray(self.arm.force(), float)
            push, total = float(np.linalg.norm(ft - base)), float(np.linalg.norm(ft - self.force0))
            self.r.peak_n = max(self.r.peak_n, total)
            if not np.isfinite(total) or push > limit or total > f["total"]:
                raise Halt(f"무언가에 닿은 것 같아요 ({max(push, total):.1f}N)")
            t = time.monotonic()
            if t - seen_t >= 0.1:                        # 예상보다 빠르면 멈춘다
                p = self._tip(self.arm.joints())[0]
                if np.linalg.norm(p - seen_p) / (t - seen_t) > c["speed"]["tip_max"]:
                    raise Halt("예상보다 빨리 움직여요")
                seen_t, seen_p = t, p
            if time.monotonic() - t0 > seconds * 2 + c["loop"]["start_wait_s"]:
                raise Halt("이동이 끝나지 않아요")
            time.sleep(c["loop"]["poll_s"])
        if np.abs(np.asarray(self.arm.joints()) - points[-1]).max() > c["loop"]["start_tol"]:
            raise Halt("목표에 도착하지 못하고 멈췄어요")

    def _close(self) -> None:
        g = self.c["gripper"]
        p, tilt = self._tip(self.arm.joints())
        if p[2] > g["close_z_max"] or tilt > g["close_tilt"]:
            raise Halt(f"티슈가 있을 자리가 아닌데 닫으려 해요 (높이 {p[2]:.3f}m)")
        self._stop_if()
        self.r.closed_at = p.tolist()
        self.arm.close_gripper()
        if self.arm.width() <= g["held_width"]:
            raise Halt("빈손이에요")

    def _loop(self) -> None:
        c, lc, closed, still = self.c, self.c["loop"], False, 0
        if np.abs(np.asarray(self.arm.joints()) - c["start_joints"]).max() > lc["start_tol"]:
            raise Halt("홈 자세가 아니에요")
        if self.arm.width() < c["gripper"]["open_min"]:
            raise Halt("그리퍼가 열려 있지 않아요")
        self.force0 = np.asarray(self.arm.force(), float)
        while self.r.segments < lc["max_segments"]:
            img = self._look()
            now = np.asarray(self.arm.joints(), float)
            path, grip = self.policy.ask(img, now, self.arm.width())
            points, shut = choose(path, grip, now, closed, lc)
            self.r.segments += 1
            if points:
                why = joint_path.check(now, points, c["limits"])
                if why:
                    raise Halt(why)
                goal = self._tip(points[-1])[0] * 1000
                why = self.before(f"손끝을 ({goal[0]:.0f}, {goal[1]:.0f}, {goal[2]:.0f})mm로" + (" 옮긴 뒤 닫기" if shut else ""))
                if why:
                    raise Halt(why)
                self._move(now, points)
            tip = self._tip(self.arm.joints())[0]
            self.say(f"{self.r.segments}: 손끝 {tip[0] * 1000:.0f}, {tip[1] * 1000:.0f}, {tip[2] * 1000:.0f}mm" + (" → 닫기" if shut else ""))
            if shut:
                self._close()
                closed = True
            still = 0 if points or shut else still + 1
            if still >= lc["stuck"]:
                raise Halt("모델이 움직이지 않으려 해요")
            if closed and tip[2] >= c["done_z"]:
                if self.arm.width() <= c["gripper"]["held_width"]:
                    raise Halt("올리다가 놓쳤어요")
                return
        raise Halt("정한 횟수 안에 끝나지 않았어요")

    def run(self) -> Result:
        self.end = time.monotonic() + self.c["loop"]["max_s"]
        try:
            self._loop()
            self.r.ok, self.r.reason = True, "티슈를 뽑았어요"
        except BaseException as e:                       # 무엇이 잘못되든 먼저 멈춘다
            try:
                self.arm.stop()
            except Exception as bad:
                self.r.reason = f"{e} / 정지를 확인하지 못했어요 ({bad}). 비상정지를 누르세요"
                return self.r
            if not isinstance(e, Exception):
                raise
            self.r.reason = str(e) or type(e).__name__
        return self.r
