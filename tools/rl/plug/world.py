"""콘센트 구멍 두 개와, 손에 쥔 어댑터의 물리 시뮬 (MuJoCo). 이 프로그램은 로봇을 움직이지 않는다.

로봇팔 전체는 없다. 손끝이 움직인 자리를 주면, 손에 스프링으로 물린 어댑터가 구멍에 부딪히고 들어가는 것과 그 힘만 계산한다.
좌표: 원점은 사람이 재어 둔 구멍 자리(두 구멍의 가운데), 구멍 면이 z 0. 핀 두 개는 x축으로 나란하다. 진짜 구멍은 away, yaw만큼 벗어나 있다.
손끝 높이 z는 plug.py와 같이 '끝까지 꽂혔을 때'가 0이다 (구멍 면에 핀 끝이 닿으면 z = 핀 길이).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

SIDES = 16                       # 구멍을 이만큼의 상자로 두른다
DEEP, WIDE = 0.025, 0.007        # 구멍 깊이, 구멍을 두른 면의 너비
BITE = 40000.0                   # 단자가 미끄러지기 전까지 버티는 정도 (N/m)


@dataclass
class Dice:
    """한 번의 시도에서 정해지는 것들."""
    away: tuple = (0.0, 0.0)
    yaw: float = 0.0
    tilt: tuple = (0.0, 0.0)
    hole: float = 0.0028
    tip: float = 0.0017
    mu: float = 0.25
    rub: float = 3.0
    push_k: float = 10000.0
    turn_k: float = 15.0
    noise: float = 0.1


def draw(c: dict, rng) -> Dice:
    d = c["draw"]
    u = lambda k: float(rng.uniform(*d[k]))  # noqa: E731
    lo, hi = d["away"]
    r, a = math.sqrt(rng.uniform(lo * lo, hi * hi)), rng.uniform(-math.pi, math.pi)
    return Dice((r * math.cos(a), r * math.sin(a)), u("yaw"), (u("tilt"), u("tilt")), *(u(k) for k in ("hole", "tip", "mu", "rub", "push_k", "turn_k", "noise")))


def xml(c: dict, pin: float) -> str:
    p, ring, pins = c["pins"], "", ""
    for h in range(2):
        ring += "".join(f'<geom name="h{h}_{k}" type="box" size="{WIDE / 2} 0.0022 {DEEP / 2}" pos="0 0 {-DEEP / 2}"/>' for k in range(SIDES))
        x = (h - 0.5) * p["gap"]
        pins += (f'<geom name="pin{h}" type="cylinder" size="{p["radius"]} 0.005" pos="{x} 0 0" mass="0.004"/>'
                 f'<geom name="tip{h}" type="ellipsoid" size="{p["radius"]} {p["radius"]} 0.002" pos="{x} 0 0" mass="0.001"/>'
                 f'<geom name="sleeve{h}" type="cylinder" size="{p["sleeve"]} {(pin - p["metal"]) / 2}" pos="{x} 0 {-p["grip"] - (pin - p["metal"]) / 2}" mass="0.001"/>'
                 f'<site name="end{h}" size="0.0002" pos="{x} 0 {-p["grip"] - pin}"/>')
    slides = "".join(f'<joint name="s{a}" type="slide" axis="{v}" armature="0.02"/>' for a, v in zip("xyz", ("1 0 0", "0 1 0", "0 0 1")))
    turns = "".join(f'<joint name="r{a}" type="hinge" axis="{v}" armature="0.0001"/>' for a, v in zip("xyz", ("1 0 0", "0 1 0", "0 0 1")))
    return f'''<mujoco><compiler angle="radian"/><option timestep="{c["step"]}" integrator="implicitfast" cone="elliptic" gravity="0 0 0"/>
<default><geom solref="0.003 1" condim="3"/></default>
<visual><headlight ambient=".5 .5 .5"/></visual>
<worldbody><light pos="0 -.2 .4" dir="0 .4 -1"/>
<body name="strip">{ring}</body>
<body name="hand" mocap="true" pos="0 0 0.1"><body name="adapter">{slides}{turns}
<geom name="case" type="box" size="0.0275 0.0200 {p["grip"] / 2 + 0.009}" pos="0 0 {-p["grip"] / 2 + 0.009}" mass="{p["mass"]}" rgba=".95 .95 .95 .5"/>{pins}</body></body>
</worldbody></mujoco>'''


class World:
    """hand(x, y, z, yaw)로 손끝을 옮기고 step(초)으로 물리를 진행한다."""

    def __init__(self, c: dict, pin: float):
        self.c, self.pin, self.m = c, pin, mujoco.MjModel.from_xml_string(xml(c, pin))
        self.d = mujoco.MjData(self.m)
        gid = lambda n: self.m.geom(n).id  # noqa: E731
        self.ring = [[gid(f"h{h}_{k}") for k in range(SIDES)] for h in range(2)]
        self.pins, self.tips, self.case = [gid("pin0"), gid("pin1")], [gid("tip0"), gid("tip1")], gid("case")
        self.ends, self.adapter, self.strip = [self.m.site(f"end{h}").id for h in range(2)], self.m.body("adapter").id, self.m.body("strip").id
        self.reset(Dice())

    def reset(self, dice: Dice) -> None:
        m, p, self.dice = self.m, self.c["pins"], dice
        for h, ids in enumerate(self.ring):
            for k, g in enumerate(ids):
                a, r = 2 * math.pi * k / SIDES, dice.hole + WIDE / 2
                m.geom_pos[g] = [(h - 0.5) * p["gap"] + r * math.cos(a), r * math.sin(a), -DEEP / 2]
                m.geom_quat[g] = [math.cos(a / 2), 0, 0, math.sin(a / 2)]
        m.body_pos[self.strip] = [*dice.away, 0.0]
        m.body_quat[self.strip] = [math.cos(dice.yaw / 2), 0, 0, math.sin(dice.yaw / 2)]
        for h in range(2):                                     # 핀 = 가는 플라스틱(xml에서 정함) + 금속 원기둥 + 둥근 끝
            x, long, root = (h - 0.5) * p["gap"], p["metal"] - dice.tip, p["grip"] + self.pin - p["metal"]
            m.geom_size[self.pins[h]] = [p["radius"], long / 2, 0]
            m.geom_pos[self.pins[h]] = [x, 0, -root - long / 2]
            m.geom_size[self.tips[h]] = [p["radius"], p["radius"], dice.tip]
            m.geom_pos[self.tips[h]] = [x, 0, -root - long]
            m.geom_rbound[self.pins[h]], m.geom_rbound[self.tips[h]] = math.hypot(p["radius"], long / 2), max(p["radius"], dice.tip)
        m.geom_aabb[self.pins + self.tips, 3:] = 0.012       # 크기를 바꿨으니 넉넉하게
        m.geom_friction[:, 0] = dice.mu
        k = np.r_[[dice.push_k] * 3, [dice.turn_k] * 3]
        m.jnt_stiffness[:] = k
        m.qpos_spring[:] = [0, 0, 0, *dice.tilt, 0]            # 쥔 채로 기울어 있다
        mujoco.mj_resetData(m, self.d)
        mujoco.mj_setConst(m, self.d)
        m.qpos_spring[:] = [0, 0, 0, *dice.tilt, 0]
        m.dof_damping[:] = 1.4 * np.sqrt(k * np.maximum(m.dof_M0, 1e-6))       # 흔들림이 바로 가라앉는 만큼
        self.k, self.damp, self.t, self.peak = k, m.dof_damping[:3].copy(), 0.0, 0.0
        self.hand(0.0, 0.0, self.pin + 0.003)
        self.free()
        self.stuck = float(self.d.xpos[self.adapter][2])

    def hand(self, x: float, y: float, z: float, yaw: float = 0.0) -> None:
        self.at = (x, y, z, yaw)
        self.d.mocap_pos[0] = [x, y, z + self.c["pins"]["grip"]]
        self.d.mocap_quat[0] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]

    def free(self) -> None:
        """허공: 어댑터가 쥔 자세 그대로 있다."""
        self.d.qpos[:], self.d.qvel[:] = self.m.qpos_spring, 0
        mujoco.mj_forward(self.m, self.d)

    def clear(self) -> bool:
        """핀 끝이 모두 구멍 면보다 확실히 위에 있다."""
        return min(self.d.site_xpos[e][2] for e in self.ends) > 0.0004

    def deep(self) -> float:
        """덜 들어간 핀이 구멍 면 아래로 들어간 깊이."""
        z = self.d.site_xpos
        return -max(float(z[self.ends[0], 2]), float(z[self.ends[1], 2]))

    def step(self, many: int = 1) -> None:
        """many번 이어서 푼다. 핀이 단자에 물린 동안에는 한 번씩만 부른다 (무는 힘을 매번 새로 준다)."""
        d, k = self.d, self.adapter
        most = self.dice.rub * min(1.0, max(0.0, self.deep() - 0.003) / 0.005)       # 단자가 핀을 무는 힘. 이만큼까지는 버티고, 넘으면 미끄러진다
        z = float(d.xpos[k, 2])
        self.stuck = min(max(self.stuck, z - most / BITE), z + most / BITE)
        d.xfrc_applied[k, 2] = BITE * (self.stuck - z)
        mujoco.mj_step(self.m, d, many)
        self.t += self.c["step"] * many
        x, y, z = (self.k[:3] * d.qpos[:3] + self.damp * d.qvel[:3]).tolist()        # 옮기는 쪽 스프링은 0에서 쉰다
        self.peak = max(self.peak, math.sqrt(x * x + y * y + z * z))

    def true_force(self) -> np.ndarray:
        """손이 받는 힘 3개와 토크 3개 (손끝 기준). 구멍 면을 누르면 z가 +."""
        return self.k * (self.d.qpos - self.m.qpos_spring) + self.m.dof_damping * self.d.qvel

    def force(self, rng) -> np.ndarray:
        n = self.dice.noise
        return self.true_force() + rng.normal(0, 1, 6) * [n, n, n, n * 0.03, n * 0.03, n * 0.03]     # 토크 잡음은 팔 길이 3cm로 어림
