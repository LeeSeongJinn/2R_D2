"""만들어 낸 손목 카메라: 테이블과 네모·둥근 물건을 광선으로 그려 사진, 깊이, 물건 윤곽을 준다. 로봇을 움직이지 않는다.

실물 사진이 아니다. 팔과 카메라와 물건 사이의 계산(재기, 다가가기, 다시 재기, 옮겨진 물건)을 처음부터 끝까지 이어 보는 시험용이고,
이것으로 배운 모델이나 여기서 잰 성공률은 실물과 관계가 없다. 길이 m.
"""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

for _p in ("bedside_core", "bedside_robot"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ros2_ws/src" / _p))
from bedside_core.safety import joint_path  # noqa: E402
from bedside_core.safety.joint_path import split  # noqa: E402
from bedside_robot.act_mock import MockJointArm  # noqa: E402

K = (603.0, 603.0, 423.0, 247.0)          # 손목 D435 컬러 848x480 (fx, fy, cx, cy)
TABLE = -0.005


@dataclass
class Body:
    """세워진 물건. parts: [(모양 "box"/"round", 가로 절반, 세로 절반, 아래 높이, 위 높이, BGR)], 높이는 테이블에서."""
    label: str
    x: float
    y: float
    yaw: float
    parts: list = field(default_factory=list)
    up: float = 0.0           # 들려 있으면 테이블에서 바닥까지의 높이

    @property
    def height(self) -> float:
        return max(p[4] for p in self.parts)


def bottle(x: float, y: float, yaw: float = 0.0) -> Body:
    return Body("bottle", x, y, yaw, [("box", 0.030, 0.030, 0.0, 0.160, (190, 170, 150)), ("round", 0.026, 0.026, 0.160, 0.195, (245, 245, 245))])


def bottle_open(x: float, y: float, yaw: float = 0.0) -> Body:
    """뚜껑 연 병. 높이 19cm, 입구 지름 5cm (bedside_bringup/urdf/bottle.urdf)."""
    return Body("bottle", x, y, yaw, [("box", 0.030, 0.030, 0.0, 0.155, (190, 170, 150)), ("round", 0.025, 0.025, 0.155, 0.190, (245, 245, 245))])


def bottle_lying(x: float, y: float, yaw: float = 0.0) -> Body:
    """눕힌 병. yaw는 긴 쪽(뚜껑 쪽이 +)의 방향."""
    return Body("bottle", x, y, yaw, [("box", 0.0975, 0.030, 0.0, 0.060, (190, 170, 150))])


def cup(x: float, y: float, yaw: float = 0.0) -> Body:
    """바닥 5.5cm, 입구 7.8cm, 높이 9.5cm. 폭은 잡는 높이(가운데)의 것."""
    return Body("cup", x, y, yaw, [("cup", 0.034, 0.034, 0.0, 0.095, (40, 40, 210))])


def cup_lying(x: float, y: float, yaw: float = 0.0) -> Body:
    """눕힌 컵 (바닥 5.5cm, 입구 7.8cm, 길이 9.5cm). yaw는 입구 쪽의 방향. 옆면이 테이블에 닿아 있다."""
    return Body("cup", x, y, yaw, [("cone", 0.0475, 0.03325, 0.0, 0.078, (40, 40, 210))])


def tissue_box(x: float, y: float, yaw: float = 0.0) -> Body:
    return Body("tissue_box", x, y, yaw, [("box", 0.060, 0.0585, 0.0, 0.118, (190, 150, 230))])


def charger(x: float, y: float, yaw: float = 0.0) -> Body:
    return Body("charger", x, y, yaw, [("box", 0.035, 0.020, 0.0, 0.028, (235, 235, 235))])


def adapter(x: float, y: float, yaw: float, bottom: float) -> Body:
    """핀을 아래로 세운 충전기 어댑터. 검출기는 이것도 charger라고 한다. bottom: 핀 끝의 높이 (로봇 기준)."""
    return Body("charger", x, y, yaw, [("box", 0.0205, 0.013, 0.019, 0.075, (240, 222, 212)), ("box", 0.012, 0.003, 0.0, 0.019, (90, 90, 90))], bottom - TABLE)


def blocks(x: float, y: float, yaw: float, height: float = 0.070) -> Body:
    """어댑터를 세워 둔 고정대(진한 색 블록). 어댑터의 목 양옆만 막는다. 이름이 없다."""
    return Body("", x, y, yaw, [("box", 0.045, 0.030, 0.0, 0.018, (40, 190, 240)), ("box", 0.020, 0.030, 0.018, height, (60, 120, 20))])


def strip(x: float, y: float, yaw: float, top: float) -> Body:
    """멀티탭. 검출기가 배우지 않은 물건이라 이름이 없다."""
    return Body("", x, y, yaw, [("box", 0.10, 0.030, 0.0, top - TABLE, (60, 60, 60))])


def table_plug(fixtures: list, plugged: bool) -> list:
    """plug.fixed()의 자리에 놓인 어댑터(먼저)와 멀티탭."""
    s, there, here = fixtures
    a = there if plugged else here
    return [adapter(a.x, a.y, a.yaw, a.top - 0.075), Body("", s.x, s.y, s.yaw, [("box", s.half, s.half2, 0.0, s.top - TABLE, (60, 60, 60))])]


def _box(o, d, part) -> np.ndarray:
    """광선이 상자에 들어가는 거리. 안 맞으면 inf. o: (3,), d: (N, 3) 물건 좌표."""
    lo, hi = np.array([-part[1], -part[2], part[3]]), np.array([part[1], part[2], part[4]])
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (lo - o) / d, (hi - o) / d
    near, far = np.nanmax(np.minimum(a, b), 1), np.nanmin(np.maximum(a, b), 1)
    return np.where((far >= near) & (near > 0), near, np.inf)


def _round(o, d, part) -> np.ndarray:
    r, z0, z1 = part[1], part[3], part[4]
    a, b, c = (d[:, :2] ** 2).sum(1), d[:, :2] @ o[:2], o[:2] @ o[:2] - r * r
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        root = np.sqrt(b * b - a * c)
        side, top = (-b - root) / a, (z1 - o[2]) / d[:, 2]
        side = np.where((side > 0) & (np.abs(o[2] + side * d[:, 2] - (z0 + z1) / 2) <= (z1 - z0) / 2), side, np.inf)
        p = o[:2] + top[:, None] * d[:, :2]
    top = np.where((top > 0) & ((p ** 2).sum(1) <= r * r), top, np.inf)
    return np.minimum(np.nan_to_num(side, nan=np.inf), np.nan_to_num(top, nan=np.inf))


def _open_cup(o, d, part, r0: float = 0.0275, r1: float = 0.039) -> np.ndarray:
    """세운 컵: 얇은 옆면과 바닥. 입구는 뚫려 있어 안쪽이 보인다. 옆면은 x² + y² = (r0 + k z)²."""
    n = part[4]
    k = (r1 - r0) / n
    a = d[:, 0] ** 2 + d[:, 1] ** 2 - k * k * d[:, 2] ** 2
    b = o[0] * d[:, 0] + o[1] * d[:, 1] - k * (r0 + k * o[2]) * d[:, 2]
    c = o[0] ** 2 + o[1] ** 2 - (r0 + k * o[2]) ** 2
    out = np.full(len(d), np.inf)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        root = np.sqrt(b * b - a * c)
        for t in ((-b - root) / a, (-b + root) / a):
            out = np.where((t > 0) & (np.abs(o[2] + t * d[:, 2] - n / 2) <= n / 2), np.minimum(out, np.nan_to_num(t, nan=np.inf)), out)
        t = -o[2] / d[:, 2]
        out = np.where((t > 0) & (((o[:2] + t[:, None] * d[:, :2]) ** 2).sum(1) <= r0 * r0), np.minimum(out, t), out)
    return out


def _cone(o, d, part, r0: float = 0.0275, r1: float = 0.039) -> np.ndarray:
    """눕힌 컵: 얇은 옆면과 바닥. 입구는 뚫려 있어 안쪽이 보인다. 옆면은 y² + z² = 2 z r(x)."""
    n, k = part[1], (r1 - r0) / (2 * part[1])
    m = r0 + k * n                                        # r(x) = m + k x
    a = d[:, 1] ** 2 + d[:, 2] ** 2 - 2 * k * d[:, 0] * d[:, 2]
    b = o[1] * d[:, 1] + o[2] * d[:, 2] - m * d[:, 2] - k * (o[0] * d[:, 2] + o[2] * d[:, 0])
    c = o[1] ** 2 + o[2] ** 2 - 2 * o[2] * (m + k * o[0])
    out = np.full(len(d), np.inf)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        root = np.sqrt(b * b - a * c)
        for t in ((-b - root) / a, (-b + root) / a):
            out = np.where((t > 0) & (np.abs(o[0] + t * d[:, 0]) <= n), np.minimum(out, np.nan_to_num(t, nan=np.inf)), out)
        t = (-n - o[0]) / d[:, 0]
        q = o[1:] + t[:, None] * d[:, 1:]
        out = np.where((t > 0) & ((q ** 2).sum(1) <= 2 * q[:, 1] * r0), np.minimum(out, t), out)
    return out


def render(t: np.ndarray, bodies: list, size=(848, 480), k=K, light: float = 1.0) -> tuple:
    """카메라 자세(4x4, 로봇 기준 m) → (BGR 사진, 깊이 m, {번호: 윤곽}). size가 848x480의 1/n이면 그만큼 줄여 그린다."""
    w, h = size
    s = w / 848
    u, v = np.meshgrid((np.arange(w) + 0.5) / s - 0.5, (np.arange(h) + 0.5) / s - 0.5)
    ray = np.stack([(u - k[0 + 2]) / k[0], (v - k[3]) / k[1], np.ones_like(u)], -1).reshape(-1, 3)      # z가 1이라 광선 길이 = 깊이
    d, o = ray @ t[:3, :3].T, t[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        far = (TABLE - o[2]) / d[:, 2]
    far = np.where((far > 0) & (far < 1e3), far, np.inf)
    p = o[:2] + np.where(np.isfinite(far), far, 0)[:, None] * d[:, :2]
    grain = 12 * np.sin(p[:, 0] * 57) + 9 * np.sin(p[:, 1] * 83 + 2 * np.sin(p[:, 0] * 31))                   # 나뭇결 같은 무늬 (자리에 붙어 있다)
    color = np.clip(np.array([120.0, 150.0, 175.0]) + grain[:, None], 0, 255)
    color[~np.isfinite(far)] = (90, 85, 80)
    who = np.full(len(d), -1)
    for i, b in enumerate(bodies):
        c, sn = np.cos(b.yaw), np.sin(b.yaw)
        r = np.array([[c, sn, 0], [-sn, c, 0], [0, 0, 1.0]])
        oo, dd = r @ (o - [b.x, b.y, TABLE + b.up]), d @ r.T
        for part in b.parts:
            hit = {"box": _box, "cone": _cone, "cup": _open_cup}.get(part[0], _round)(oo, dd, part)
            m = (hit < far) & (hit < 1e3)
            far, who = np.where(m, hit, far), np.where(m, i, who)
            q = oo + hit[m, None] * dd[m]
            top = np.abs(q[:, 2] - part[4]) < 1e-6
            face = np.where(np.abs(q[:, 0]) >= part[1] - 1e-6, 0.72, 0.88) if part[0] == "box" else 0.7 + 0.25 * q[:, 0] / part[1]
            color[m] = np.array(part[5], float) * np.where(top, 1.0, face)[:, None]
    depth = np.where(np.isfinite(far), far, 0.0).reshape(h, w)
    img = np.clip(color * light, 0, 255).astype(np.uint8).reshape(h, w, 3)
    who = who.reshape(h, w)
    return img, depth, {i: who == i for i in range(len(bodies)) if (who == i).any()}


_last = [None, None]                      # 마지막으로 그린 장면의 (열쇠, 그림). 팔과 물건이 그대로면 다시 그리지 않는다


def shot(t: np.ndarray, bodies: list) -> tuple:
    """render와 같은 값. 받은 쪽이 고쳐 써도 되게 복사해 준다."""
    key = np.asarray(t).tobytes(), repr(bodies)
    was, got = _last
    if was != key:
        got = render(t, bodies)
        _last[:] = key, got
    return got[0].copy(), got[1].copy(), {i: m.copy() for i, m in got[2].items()}


class FakeWorld(MockJointArm):
    """테이블 위 물건을 실제로 옮기는 가짜 팔. 손가락 사이에 있는 것만 잡히고, 들면 따라 오고, 놓으면 그 자리에 떨어진다."""

    def __init__(self, start, links, bodies: list, fast: float = 30.0, slip: str = ""):
        """slip: "lift"면 들어 올리다 놓치고, "empty"면 닫아도 손가락 사이로 빠진다."""
        super().__init__(start, fast=fast)
        self.links, self.bodies, self.slip, self.got = links, bodies, slip, None
        self.turn, self.seen, self.hit = threading.RLock(), 0, 0.0
        self.was, self.stuck, self.swerve = None, False, 0.0        # 앞서 본 손끝, 밀어도 안 움직이는 테이블, 1m 밀 때 상자가 돌아가는 각도

    def _part(self, b: Body, z: float):
        """높이 z(로봇 기준)에서 손가락이 닿을 부분."""
        return next((p for p in b.parts if p[3] <= z - TABLE - b.up <= p[4]), None)

    def between(self) -> tuple:
        """벌린 손가락 사이에 있는 (물건, 폭). 없으면 (None, 0)."""
        p, r = joint_path.frame(self.joints(), self.links)
        for b in self.bodies:
            part = self._part(b, p[2])
            q, turn = r.T @ (np.array([b.x, b.y, p[2]]) - p), np.arctan2(r[1, 0], r[0, 0]) - b.yaw
            half = part and (part[1] if part[0] == "round" or abs(np.cos(turn)) >= abs(np.sin(turn)) else part[2])      # 닫으면서 가까운 면에 맞춰진다
            if part and abs(q[0]) < 0.05 - half * 0.8 and abs(q[2]) < max(0.015, half * 0.6) and abs(q[1]) < 0.02:
                return b, 2 * half
        return None, 0.0

    def close_gripper(self) -> None:
        super().close_gripper()
        b, self.w = self.between() if self.slip != "empty" else (None, 0.0)
        if b is not None and not self.slip:
            p, r = joint_path.frame(self.joints(), self.links)
            self.got = b, r.T @ (np.array([b.x, b.y, b.up]) - p), b.yaw - np.arctan2(r[1, 0], r[0, 0])

    def open_gripper(self) -> None:
        self.scene()
        super().open_gripper()
        if self.got:
            self.got[0].up = 0.0
        self.got = None

    def width(self) -> float:
        return 0.0 if self.slip and self.w < 0.09 and joint_path.pose(self.joints(), self.links)[0][2] > 0.15 else self.w

    def _update(self) -> None:
        """지나온 길을 잘게 나눠 본다. 물어본 순간의 자리만 보면 빠를 때 물건을 건너뛴다."""
        with self.turn:
            path, i = self.path, self.seen
            super()._update()
            if path is None:
                return
            j = len(path) - 1 if self.path is None else int(round(min(1.0, (time.monotonic() - self.t0) * self.fast / self.seconds) * (len(path) - 1)))
            if self.path is None:                       # 다 갔거나 멈췄다
                j = int(np.abs(path - self.q).max(1).argmin())
            self.seen = j
            if self.w < 0.02 and not self.got:
                for q in path[i:j + 1:4]:
                    self._shove(joint_path.frame(q, self.links)[0])

    def start_path(self, points, seconds: float) -> None:
        super().start_path(points, seconds)
        self.seen, self.was = 0, None

    def _inside(self, b, p) -> bool:
        part = self._part(b, p[2])
        if part is None:
            return False
        c, s = np.cos(b.yaw), np.sin(b.yaw)
        return bool((np.abs(np.array([[c, s], [-s, c]]) @ (p[:2] - [b.x, b.y])) < np.array(part[1:3]) + 0.010).all())

    def _shove(self, p) -> None:
        """닫은 손가락으로 옆에서 밀면 물건이 밀려간다."""
        was, self.was = p if self.was is None else self.was, p
        if self.stuck and any(self._inside(b, p) for b in self.bodies):          # 막힌 것은 누르는 동안 힘이 계속 남는다
            self.hit = 30.0
            return
        step, self.hit = p[:2] - was[:2], 0.0
        far = float(np.linalg.norm(step))
        if far < 1e-6:
            return
        d = step / far
        for b in self.bodies:
            part = self._part(b, p[2])
            if part is None:
                continue
            c, s = np.cos(b.yaw), np.sin(b.yaw)
            to, half = np.array([[c, s], [-s, c]]), np.array(part[1:3]) + 0.010          # 손가락 두께의 절반
            q, e = to @ (p[:2] - [b.x, b.y]), to @ d
            if (np.abs(q) >= half).any():
                continue
            with np.errstate(divide="ignore"):
                deep = float(np.where(np.abs(e) > 1e-9, (half + np.sign(e) * q) / np.abs(e), np.inf).min())      # 들어온 면까지 되짚은 거리
            if deep > far + 0.005:                          # 방금 들어온 것이 아니다: 닿아 있다가 떨어지는 중
                continue
            self.hit = 1.5
            b.x, b.y, b.yaw = b.x + d[0] * deep, b.y + d[1] * deep, b.yaw + self.swerve * deep

    def force(self):
        self._update()
        return self.push + [0.0, 0.0, self.hit]

    def scene(self) -> list:
        """지금 놓여 있는(또는 들려 있는) 물건들."""
        if self.got:
            b, at, turn = self.got
            p, r = joint_path.frame(self.joints(), self.links)
            b.x, b.y, b.up = (p + r @ at).tolist()
            b.yaw = float(turn + np.arctan2(r[1, 0], r[0, 0]))
        return self.bodies


class PlugWorld(FakeWorld):
    """거치대의 어댑터(bodies[0])와 멀티탭. hole: 진짜 구멍이 잰 자리에서 벗어난 만큼 (m), rub: 핀이 들어갈 때의 힘 (N)."""

    def __init__(self, start, links, bodies: list, thing: dict, hole=(0.0, 0.0), rub: float = 4.0, **kw):
        super().__init__(start, links, bodies, **kw)
        x, y, self.full, _ = thing["plug"]["socket"]
        self.jam = 0.0                                       # 다 들어가기 이만큼 전에 막힌다 (안전 덮개)
        self.hole, self.rub, self.pin, self.inside, self.block, self.low = np.array([x + hole[0], y + hole[1]]), rub, thing["plug"]["pin"], False, False, 0.0

    def _push_back(self, p) -> float:
        """손끝이 p일 때 멀티탭이 미는 힘."""
        deep, off = self.full + self.pin - p[2], float(np.hypot(*(p[:2] - self.hole)))
        if not self.got or deep <= 0 or off > 0.04:
            self.inside = False
            return 0.0
        self.inside = self.inside or off < 0.0008
        return 30000.0 * deep if not self.inside else self.rub * float(np.clip((deep - 0.003) / 0.005, 0, 1)) + 30000.0 * max(0.0, deep - self.pin + self.jam - 0.0002)

    def _update(self) -> None:
        with self.turn:
            if self.block:
                return
            path, i = self.path, self.seen
            super()._update()
            if path is None:
                return
            for k in range(i, self.seen + 1):
                p = joint_path.frame(path[k], self.links)[0]
                self.hit, down, self.low = self._push_back(p), p[2] < self.low, p[2]
                if down and self.hit > self.rub + 10.0:                          # 더는 내려가지 못한다. 팔은 멈추라고 할 때까지 누르고 있다
                    self.q, self.path, self.seen, self.block = path[k], None, k, True
                    return

    def start_path(self, points, seconds: float) -> None:
        super().start_path(points, seconds)
        self.path = split(self.path[0], points, 0.0002)      # 1mm 안쪽을 본다

    def moving(self) -> bool:
        return super().moving() or self.block

    def wrench(self):
        """힘과 토크 6개. 토크는 흉내 내지 않는다 (0)."""
        return np.r_[self.force(), np.zeros(3)]

    def stop(self) -> None:
        super().stop()
        self.block = False

    def open_gripper(self) -> None:
        b, up, self.hit = self.got and self.got[0], self.scene()[0].up, 0.0
        super().open_gripper()
        if b is not None:
            b.up = up                                        # 구멍이나 거치대에 꽂힌 채로 남는다


class PullWorld(PlugWorld):
    """멀티탭에 끝까지 꽂힌 어댑터를 뽑는다. need: 움직이기 시작하는 힘, slide: 그 뒤 빠지는 동안의 힘, grip: 손가락이 미끄러지는 힘 (N).
    drop: 미끄러지면 손에서 아주 빠진다. 아니면 grip만큼 끌리며 손만 올라간다. 1mm에 13N 휜다. 실물의 뽑는 힘은 모른다."""
    need, slide, grip, drop = 18.0, 12.0, 60.0, False

    def close_gripper(self) -> None:
        super().close_gripper()
        self.free, self.moved, self.seat = False, False, joint_path.frame(self.joints(), self.links)[0][2]          # seat: 당기는 힘이 0인 손끝 높이

    def _push_back(self, p) -> float:
        if not self.got or self.free:
            return 0.0
        n = 13000.0 * (p[2] - self.seat)
        if n > self.grip:                                     # 손만 올라간다
            if self.drop:
                self.got, self.w = None, 0.0
                return 0.0
            self.seat = p[2] - self.grip / 13000.0
        elif n > (self.slide if self.moved else self.need):
            self.moved, self.seat = True, p[2] - self.slide / 13000.0
            self.free = self.seat > self.full + self.pin
        return 0.0 if self.free else -13000.0 * (p[2] - self.seat)


class FakeCamera:
    """가짜 팔의 지금 자세에서 본 사진. TopicCamera와 같은 모양 (cam(), read(), peek(), depth()). scene(): 지금 놓여 있는 물건들."""

    def __init__(self, arm, pose, scene, dt: float = 1 / 30):
        self.arm, self.pose, self.scene, self.dt, self.given = arm, pose, scene, dt, 0.0

    def _shot(self) -> tuple:
        t = time.monotonic()
        img, d, _ = shot(self.pose(self.arm.joints()), self.scene())
        return img, np.rint(np.where(d < 10, d, 0) * 1000).astype(np.uint16), t        # 센서도 먼 곳은 0

    def __call__(self) -> tuple:
        img, _, t = self._shot()
        return img, t

    def peek(self) -> tuple:
        return self._shot()

    def read(self, wait_s: float = 1.0) -> tuple:
        time.sleep(max(0.0, self.given + self.dt - time.monotonic()))
        got = self._shot()
        self.given = got[2]
        return got

    def depth(self) -> tuple:
        return self._shot()[1] * 0.001, K

    def close(self) -> None:
        pass


class FakeEyes:
    """그린 윤곽을 그대로 돌려주는 '물건 찾기' (eyes.open_eyes와 같은 모양)."""

    def __init__(self, arm, pose, scene):
        self.arm, self.pose, self.scene = arm, pose, scene

    def find(self, img, whole: bool = False) -> list:
        from eyes import Seen
        out = []
        bodies = self.scene()
        for i, m in shot(self.pose(self.arm.joints()), bodies)[2].items():
            if not bodies[i].label:
                continue
            v, u = np.nonzero(m)
            out.append(Seen(bodies[i].label, 0.95, [int(u.min()), int(v.min()), int(u.max()) + 1, int(v.max()) + 1], m))
        return out

    def close(self) -> None:
        pass
