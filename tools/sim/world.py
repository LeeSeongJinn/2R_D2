"""물리 시뮬 속의 M0609 + RG2 + 테이블 + 물건 (MuJoCo). 실제 로봇에 연결하지 않는다.

실제 팔에서 쓰는 집기·건네기 코드(tools/act/fetch_thing.py)를 고치지 않고 그대로 태운다. 이 파일은 팔(joints, start_path, force ...)과 시계만 흉내 낸다.
마찰, 무게, 부딪힘, 손가락이 원호로 닫히는 것까지 본다. 그래도 실물이 아니다: 여기서 되는 것이 실물에서 된다는 증거는 아니고, 여기서 안 되는 것은 고쳐야 한다.
"""
from __future__ import annotations

import math
import time

import mujoco
import numpy as np

import fake_scene as fs
from bedside_core.safety import joint_path
from bedside_core.safety.joint_path import split

ROBOT, WORLD = 'contype="1" conaffinity="2"', 'contype="2" conaffinity="3"'


class Clock:
    """프로그램의 시계를 시뮬 시계로 바꾼다. 기다리는 만큼 물리가 진행된다."""

    def __init__(self, step):
        self.step, self.t = step, 1000.0

    def __enter__(self):
        self.old = time.monotonic, time.sleep
        time.monotonic, time.sleep = lambda: self.t, self.sleep
        return self

    def __exit__(self, *_):
        time.monotonic, time.sleep = self.old

    def sleep(self, s: float) -> None:
        s = max(float(s), 1e-3)
        self.step(s)
        self.t += s


def _box(lo, hi, extra: str) -> str:
    lo, hi = np.array(lo), np.array(hi)
    return f'<geom type="box" pos="{" ".join(map(str, (lo + hi) / 2))}" size="{" ".join(map(str, (hi - lo) / 2))}" {extra}/>'


def _hull(name: str, pts) -> str:
    return f'<mesh name="{name}" vertex="{" ".join(f"{v:.5f}" for v in np.ravel(pts))}"/>'


def _rounded(a: float, b: float, h: float, r: float) -> np.ndarray:
    """모서리를 r만큼 둥글린 상자의 꼭짓점들. 바닥이 z 0."""
    t, u = np.meshgrid(np.linspace(0, 2 * np.pi, 33), np.linspace(-np.pi / 2, np.pi / 2, 13))
    n = np.stack([np.cos(u) * np.cos(t), np.cos(u) * np.sin(t), np.sin(u)], -1).reshape(-1, 3)
    return np.sign(np.where(np.abs(n) < 1e-9, 1e-9, n)) * (np.array([a, b, h / 2]) - r) + n * r + [0, 0, h / 2]


def thing_xml(body: fs.Body, rnd: float, mass: float, mu: float) -> tuple:
    """(도형들, 메시들). 컵은 층계 대신 매끈한 원뿔대로 만든다."""
    extra = f'{WORLD} friction="{mu} 0.003 0.0001" condim="4" group="1"'
    rgb = lambda p: f'rgba="{p[5][2] / 255:.2f} {p[5][1] / 255:.2f} {p[5][0] / 255:.2f} 1"'  # noqa: E731
    p = body.parts[0]
    if body.label == "cup" and body.height < 0.09:        # 누운 컵: 옆면이 테이블에 닿은 원뿔대. 바닥 쪽이 -x
        a, t = np.linspace(0, 2 * np.pi, 48, endpoint=False), np.arctan2(0.0115, 0.095)
        ring = lambda r, k: np.stack([(k - 0.5) * 0.095 * np.cos(t) - r * np.sin(a) * np.sin(t), r * np.cos(a), 0.0275 * np.cos(t) + k * 0.095 * np.sin(t) + r * np.sin(a) * np.cos(t)], -1)  # noqa: E731
        return f'<geom type="mesh" mesh="cup" mass="{mass}" {rgb(p)} {extra}/>', _hull("cup", np.r_[ring(0.0275, 0), ring(0.039, 1)])
    if body.label == "cup":
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        ring = lambda r, z: np.stack([r * np.cos(a), r * np.sin(a), np.full(48, z)], -1)  # noqa: E731
        return f'<geom type="mesh" mesh="cup" mass="{mass}" {rgb(p)} {extra}/>', _hull("cup", np.r_[ring(0.030, 0.0), ring(0.0375, body.height)])
    if body.label == "bottle" and body.height < 0.1:      # 누운 병: 네모난 몸통 16cm와 뚜껑 3.5cm. 무게는 몸통에 있어 가운데에서 1.75cm 치우친다
        return (f'<geom type="box" pos="-0.0175 0 0.030" size="0.080 0.030 0.030" mass="{mass * 0.98}" {rgb(p)} {extra}/>'
                f'<geom type="cylinder" fromto="0.0625 0 0.030 0.0975 0 0.030" size="0.026" mass="{mass * 0.02}" {rgb(p)} {extra}/>'), ""
    if rnd:
        return f'<geom type="mesh" mesh="round" mass="{mass}" {rgb(p)} {extra}/>', _hull("round", _rounded(p[1], p[2], p[4], rnd))
    out = []
    for k, q in enumerate(body.parts):
        m, z, half = mass * (0.98 if k == 0 else 0.02 / max(1, len(body.parts) - 1)), (q[3] + q[4]) / 2, (q[4] - q[3]) / 2
        size = f"{q[1]} {q[2]} {half}" if q[0] == "box" else f"{q[1]} {half}"
        out.append(f'<geom type="{"box" if q[0] == "box" else "cylinder"}" pos="0 0 {z}" size="{size}" mass="{m}" {rgb(q)} {extra}/>')
    return "".join(out), ""


def build(links, parts: dict, bodies: list, c: dict, dice: dict, walls=(), on_thing: str = "", around: str = "") -> str:
    """parts: side.yaml body (부품마다 손끝 좌표계의 상자들). bodies[0]이 집을 물건. on_thing: 그 물건에 더 붙일 도형, around: 둘레에 더 놓을 것 (MuJoCo XML)."""
    links, g, pad = np.asarray(links, float), c["gripper"], dice["pad"]
    pos = lambda v: " ".join(f"{x:.6f}" for x in v)  # noqa: E731
    hand, move, half = [], ["", ""], ["", ""]
    for name, boxes in parts.items():
        for lo, hi in boxes:
            e = f'name="{name}{len(hand)}_{lo[0]}_{lo[2]}" {ROBOT} mass="0.02" rgba=".25 .25 .28 1" friction="0.4 0.003 0.0001"'
            side = 0 if hi[0] < 0 else 1 if lo[0] > 0 else None
            if side is None:
                hand.append(_box(lo, hi, e))
            elif name == "손가락" and hi[2] > -0.02:                                                  # 손가락 판 (고무)
                move[side] += _box(lo, hi, e.replace('friction="0.4 0.003 0.0001"', f'friction="{pad} 0.01 0.0002" condim="4" priority="1" solref="0.004 1"').replace('rgba=".25 .25 .28 1"', 'rgba=".1 .5 .35 1"').replace(name, "판", 1))
            elif name == "손가락" or min(abs(lo[0]), abs(hi[0])) > 0.034:
                move[side] += _box(lo, hi, e)
            else:
                half[side] += _box(lo, hi, e)
    q = np.linspace(0, g["stroke"], 40)
    adv = dice["advance"] * (np.sqrt(g["link"] ** 2 - (g["stroke"] - q) ** 2) - math.sqrt(g["link"] ** 2 - g["stroke"] ** 2))
    fit, fit2 = np.polyfit(q, adv, 4)[::-1], np.polyfit(q, adv * 0.5, 4)[::-1]
    fingers, eq = "", ""
    for i, sign in enumerate((1, -1)):
        for kind, geoms in (("f", move[i]), ("h", half[i])):
            fingers += f'''<body name="{kind}{i}" gravcomp="1"><joint name="{kind}x{i}" type="slide" axis="{sign} 0 0" range="0 {g["stroke"]}" solreflimit="0.004 1" armature="0.3"/>
              <joint name="{kind}z{i}" type="slide" axis="0 0 1" armature="0.3" damping="5"/><inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>{geoms}</body>'''
            if (kind, i) != ("f", 0):
                eq += f'<joint joint1="{kind}x{i}" joint2="fx0" polycoef="0 {1 if kind == "f" else 0.5} 0 0 0" solref="0.004 1"/>'
            coef = fit if kind == "f" else fit2
            eq += f'<joint joint1="{kind}z{i}" joint2="fx0" polycoef="{pos(coef)}" solref="0.004 1"/>'
    end, thick = "", c["robot"]["thick"]
    chain = f'<geom name="받침" type="cylinder" fromto="0 0 -0.005 0 0 {links[0][2]}" size="0.07" contype="0" conaffinity="0" rgba=".85 .85 .88 1"/>'
    for i, axis in enumerate(joint_path.AXES):
        arm = f'<geom name="팔{i + 1}" type="capsule" fromto="0 0 0 {pos(links[i + 1])}" size="{thick[0] if i < 2 else thick[1] if i < 4 else thick[2]}" {ROBOT} mass="{3.0 if i < 4 else 1.0}" rgba=".85 .85 .88 1"/>' if 1 <= i <= 3 else ""
        chain += f'''<body name="b{i}" pos="{pos(links[i])}" gravcomp="1"><joint name="j{i}" axis="{"0 1 0" if axis == "y" else "0 0 1"}" armature="1.0"/><inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>{arm}'''
        end += "</body>"
    chain += f'<body name="hand" pos="{pos(links[6])}" gravcomp="1"><site name="tip" size="0.003" rgba="1 0 0 1"/><inertial pos="0 0 -0.2" mass="1.5" diaginertia="0.01 0.01 0.01"/>{"".join(hand)}{fingers}</body>' + end
    objs, mesh = "", ""
    for k, b in enumerate(bodies):
        mass, mu = (dice["masses"][k], dice["mu"]) if "masses" in dice else (dice["mass"], dice["mu"]) if k == 0 else (0.5, 0.5)      # masses: 여러 개를 차례로 집을 때
        geoms, m = thing_xml(b, dice["round"] if k == 0 else 0.0, mass, mu)
        mesh += m
        objs += f'<body name="o{k}" pos="{b.x} {b.y} {fs.TABLE + b.up + 0.0005}" euler="0 0 {b.yaw}"><freejoint/>{geoms}{on_thing if k == 0 else ""}</body>'
    wall = "".join(_box(x["min"], x["max"], f'name="벽{i}" {WORLD} rgba=".55 .7 .85 .45"') for i, x in enumerate(walls))
    x, y = c["table"]["x"], c["table"]["y"]
    desk = _box([x[0], y[0], fs.TABLE - c["table"]["deep"]], [x[1], y[1], fs.TABLE], f'name="테이블" {WORLD} friction="{dice["table"]} 0.003 0.0001" material="wood"')
    act = "".join(f'<position name="a{i}" joint="j{i}" kp="{c["robot"]["kp"]}" kv="{c["robot"]["kv"]}"/>' for i in range(6)) + '<motor name="grip" joint="fx0"/>'
    return f'''<mujoco><compiler angle="radian" inertiagrouprange="0 5"/><option timestep="{c["step"]}" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="3"/>
      <size memory="50M"/><visual><global offwidth="1280" offheight="720"/><headlight ambient=".45 .45 .45" diffuse=".5 .5 .5"/></visual>
      <asset><texture name="wood" type="2d" builtin="checker" rgb1=".76 .62 .46" rgb2=".72 .58 .42" width="200" height="200"/><material name="wood" texture="wood" texrepeat="12 12"/>{mesh}</asset>
      <worldbody><light pos="0.3 -0.8 2" dir="0 .4 -1" castshadow="true"/>{desk}
      {chain}{objs}{wall}{around}</worldbody><equality>{eq}</equality><actuator>{act}</actuator></mujoco>'''


class SimArm:
    """ActArm과 같은 모양의 팔. 물리는 Clock.sleep에서만 진행된다."""

    holding = False                      # 그리퍼를 닫은 뒤 아직 열지 않았다

    def __init__(self, start, links, parts: dict, bodies: list, c: dict, dice: dict, frame=None, every: float = 1 / 30, walls=(), on_thing: str = "", around: str = ""):
        self.c, self.dice, self.links, self.things = c, dice, links, bodies
        self.m = mujoco.MjModel.from_xml_string(build(links, parts, bodies, c, dice, walls, on_thing, around))
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:6] = self.d.ctrl[:6] = start
        mujoco.mj_forward(self.m, self.d)
        self.name = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, i) or f"물건{self.m.geom_bodyid[i]}" for i in range(self.m.ngeom)]
        self.robot = self.m.geom_contype == 1
        self.first = self.m.body("o0").id
        self.hand, self.fx = self.m.body("hand").id, self.m.joint("fx0").qposadr[0]
        self.goal, self.trace, self.stops, self.path, self.t0, self.t1 = [], [], 0, None, 0.0, 0.0
        self.f, self.spike = np.zeros(3), 0.0
        self.log: dict = {}                         # (부품, 닿은 것) → (가장 큰 힘, 때)
        self.near: dict = {}                        # 부품 → [테이블과 가장 가까웠던 거리, 그때 y, 때]. 손가락은 빼고 (테이블 가까이서 집는 것이 일이다)
        self.wide = [0.0, 0.0, 9.9]                 # 로봇이 오른쪽(-y), 왼쪽(+y)으로 가장 멀리 나간 곳, 탁자 옆 밖에서 가장 낮았던 높이
        self.arms = [i for i in np.flatnonzero(self.robot) if not self.name[i].startswith(("판", "손가락", "받침", "팔2"))]      # 팔2의 뿌리(어깨)는 늘 테이블 8cm 위에 있다
        self.desk = self.name.index("테이블")
        self.pull = self.held_at = None             # 사람이 당기기 시작한 때, 받은 뒤 들고 있는 자리
        self.events: list = []                      # [(시각, 할 일)]
        self.frame, self.every, self.shot, self.marks = frame, every, 0.0, {}
        self.grip(-5.0)

    # ── 물리 ──
    def advance(self, s: float) -> None:
        n = max(1, round(s / self.c["step"]))
        for k in range(n):
            t = self.d.time
            if self.path is not None:
                r = float(np.clip((t - self.t0) / (self.t1 - self.t0), 0, 1))
                a = self.c["robot"]["ramp"]
                v = 1 / (1 - a)
                r = v * r * r / (2 * a) if r < a else 1 - v * (1 - r) ** 2 / (2 * a) if r > 1 - a else v * (r - a / 2)
                x = r * (len(self.path) - 1)
                i = min(int(x), len(self.path) - 2)
                self.d.ctrl[:6] = self.path[i] + (self.path[i + 1] - self.path[i]) * (x - i)
                if t > self.t1 + 0.05:
                    self.path = None
            while self.events and t >= self.events[0][0]:
                self.events.pop(0)[1]()
            self._person(t)
            mujoco.mj_step(self.m, self.d)
            if k % 5 == 0:
                self._feel()
            if k % 40 == 0:
                self._room(t)
            if self.frame and self.d.time >= self.shot:
                self.shot = self.d.time + self.every
                self.frame(self)

    def _feel(self) -> None:
        """로봇에 닿은 힘 (로봇 기준). 물건을 들면 무게도 들어간다."""
        total, w = np.zeros(3), np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            a, b = self.robot[c.geom1], self.robot[c.geom2]
            if a == b:
                continue
            mujoco.mj_contactForce(self.m, self.d, i, w)
            f = c.frame.reshape(3, 3).T @ w[:3]
            f = f if b else -f                      # geom1이 geom2를 미는 힘
            total += f
            mine, other = (c.geom1, c.geom2) if a else (c.geom2, c.geom1)
            key, n = (self.name[mine].rstrip("0123456789.-_"), self.name[other]), float(np.linalg.norm(w[:3]))
            if n > self.log.get(key, (0,))[0]:
                self.log[key] = (round(n, 1), round(self.d.time, 1), "" if self.path is None else "이동")
        self.f += (total - self.f) * 0.2
        self.spike *= math.exp(-0.005 / self.c["robot"]["spike_s"])

    def _room(self, t: float) -> None:
        """팔·손목·카메라·그리퍼가 테이블에서 얼마나 떨어져 있고 옆으로 얼마나 나가 있는지."""
        edge = self.c["table"]["y"]
        for i in self.arms:
            at, size, rot = self.d.geom_xpos[i], self.m.geom_size[i], np.abs(self.d.geom_xmat[i].reshape(3, 3))
            half = rot @ size if self.m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX else rot[:, 2] * size[1] + size[0]
            lo, hi = at - half, at + half
            self.wide[0], self.wide[1] = min(self.wide[0], lo[1]), max(self.wide[1], hi[1])
            if lo[1] < edge[0] or hi[1] > edge[1]:
                self.wide[2] = min(self.wide[2], lo[2])
            if lo[2] > 0.25:
                continue
            gap, part = mujoco.mj_geomDistance(self.m, self.d, int(i), self.desk, 0.3, None), self.name[i] if self.name[i].startswith("팔") else self.name[i].rstrip("0123456789.-_")
            if gap < self.near.get(part, (9.9,))[0]:
                self.near[part] = [round(float(gap), 4), round(float(at[1]), 3), round(t, 1)]

    def _person(self, t: float) -> None:
        """받는 사람: 위로 당기고, 놓으면 그 자리에서 들고 있는다."""
        if self.pull is None or t < self.pull:
            return
        x, v = self.d.body("o0").xpos, self.d.body("o0").cvel
        weight = self.m.body_mass[self.first] * 9.81
        if self.held_at is None:
            self.d.xfrc_applied[self.first, :3] = [0, 0, min(1.0, (t - self.pull) / 0.5) * (weight + self.c["person"]["pull_n"])]
            return
        k = self.m.body_mass[self.first] * 900
        self.d.xfrc_applied[self.first, :3] = k * (self.held_at - x) - k / 15 * v[3:] + [0, 0, weight]
        self.d.xfrc_applied[self.first, 3:] = -float(self.m.body_inertia[self.first].min()) * 20 * v[:3]

    def grip(self, force: float) -> None:
        self.d.ctrl[6] = force
        self.m.dof_damping[self.m.joint("fx0").dofadr[0]] = abs(force) / self.c["gripper"]["speed"]

    def at(self) -> tuple:
        """집을 물건의 (자리, 방향 3x3), 손끝의 (자리, 방향)."""
        o, s = self.d.body("o0"), self.d.site("tip")
        return o.xpos.copy(), o.xmat.reshape(3, 3).copy(), s.xpos.copy(), s.xmat.reshape(3, 3).copy()

    def place(self, dx: float, dy: float, turn: float) -> None:
        """사람이 물건을 옮긴다 (2026-12-24 19:34에 실제로 4.6cm 옮겨졌다)."""
        a = self.m.jnt_qposadr[self.m.body("o0").jntadr[0]]
        self.d.qpos[a:a + 2] += [dx, dy]
        w = np.zeros(4)
        mujoco.mju_mulQuat(w, np.array([math.cos(turn / 2), 0, 0, math.sin(turn / 2)]), self.d.qpos[a + 3:a + 7])
        self.d.qpos[a + 3:a + 7] = w

    # ── 팔 (act_arm.ActArm과 같은 이름) ──
    def joints(self):
        return self.d.qpos[:6].copy()

    def width(self) -> float:
        return float(max(0.0, 0.0996 - 2 * self.d.qpos[self.fx]))

    def force(self):
        return self.f + [0.0, 0.0, self.spike]

    def start_path(self, points, seconds: float) -> None:
        """길에 시간을 나누는 법은 실물에서 확인하지 못했다. dice["by_point"]면 점마다 같은 시간, 아니면 관절이 도는 만큼."""
        now = [self.joints(), *(np.asarray(p, float) for p in points)]
        self.path = split(now[0], points, 0.002)
        if self.dice.get("by_point"):
            n = max(2, math.ceil(max(float(np.abs(b - a).max()) for a, b in zip(now, now[1:])) / 0.002))
            self.path = np.array([now[0], *(a + (b - a) * k / n for a, b in zip(now, now[1:]) for k in range(1, n + 1))])
        if len(self.path) < 2:
            self.path = np.array([self.path[0], self.path[0]])
        self.path[0] = self.d.ctrl[:6] if np.abs(self.d.ctrl[:6] - self.path[0]).max() < 0.01 else self.path[0]
        self.t0, self.t1, self.spike = self.d.time, self.d.time + seconds, self.dice["spike"]
        self.goal = [np.array(p, float) for p in points]

    def moving(self) -> bool:
        return self.path is not None

    def stop(self) -> None:
        self.path, self.stops = None, self.stops + 1
        self.d.ctrl[:6] = self.joints()
        time.sleep(0.05)

    def _until_still(self) -> None:
        end = self.d.time + 3.0
        time.sleep(0.1)
        while self.d.time < end:
            a = self.d.qpos[self.fx]
            time.sleep(0.05)
            if abs(self.d.qpos[self.fx] - a) < 5e-5:
                break
        time.sleep(0.15)

    def close_gripper(self) -> None:
        self.marks["before"], self.marks["early"] = self.at(), {k: v for k, v in self.log.items() if k[0] == "판"}      # 닫기 전에 손가락이 닿은 것
        self.holding = True
        self.grip(2 * self.dice["force"])
        self._until_still()
        self.marks["closed"] = self.at()

    def open_gripper(self) -> None:
        self.marks["open"] = self.at()
        if self.pull is not None:
            self.held_at = self.at()[0]
        self.grip(-2 * 40.0)
        self._until_still()
        self.holding = False
        self.grip(-5.0)                            # 끝까지 벌린 뒤에는 세게 밀지 않는다. 밀면 끝을 넘어 실물(10cm)보다 더 벌어진다

    # ── 카메라가 보는 테이블 ──
    def scene(self) -> list:
        out = []
        for k, b in enumerate(self.things):
            o = self.d.body(f"o{k}")
            r = o.xmat.reshape(3, 3)
            up = r[2, 2] > 0.94
            out.append(fs.Body(b.label if up else "", o.xpos[0], o.xpos[1], math.atan2(r[1, 0], r[0, 0]) + (self.dice["yaw_error"] if k == 0 else 0), b.parts, o.xpos[2] - fs.TABLE))
        return out


class SimCamera(fs.FakeCamera):
    """잰 자리가 조금 어긋나고 깊이가 흔들리는 카메라."""

    def __init__(self, arm, pose, noise: float, rng):
        super().__init__(arm, pose, arm.scene)
        self.noise, self.rng = noise, rng

    def _shot(self) -> tuple:
        img, mm, t = super()._shot()
        d = mm + self.rng.normal(0, self.noise * 1000, mm.shape) * (mm > 0)
        return img, np.clip(d, 0, 65535).astype(np.uint16), t
