"""하드웨어 없이 전체 흐름을 돌리기 위한 모의 세계.

- MockPerception은 여기서 장면을 읽고, MockRobot은 여기의 물체를 옮긴다.
- MockRobot이 1틱(step_mm) 움직일 때마다 on_tick()이 불리고, 주입한 사건(events)이 검사된다.
  예: "로봇이 이 지점 근처에 오면 손을 넣는다", "20틱 뒤 손을 뺀다".
- 건네주기: 물체를 든 채 handover_point 근처에 오면 사람이 당긴다(pull) → 그리퍼를 열면 사람에게 넘어간다.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .geom import grasp_depth, rot2d, wrap180
from .types import Scene, SceneObject

Cond = Callable[["MockWorld"], bool]
Action = Callable[["MockWorld"], None]


@dataclass
class _Event:
    cond: Cond
    action: Action
    name: str


class MockWorld:
    def __init__(self, cfg: dict, layout: Optional[list] = None):
        self.cfg = cfg
        self.m = cfg["mock"]
        self.objects: list[SceneObject] = []
        counts: dict = {}
        for it in (layout if layout is not None else self.m["layout"]):
            if isinstance(it, dict):
                label, pos = it["label"], it["pos"]
                yaw, tip = it.get("yaw", 0.0), it.get("tip_dir")
            else:                                   # (label, pos, yaw, tip) 형식도 허용
                label, pos, yaw, tip = it
            oc = cfg["objects"][label]
            i = counts.get(label, 0)
            counts[label] = i + 1
            self.objects.append(SceneObject(
                id=f"{label}_{i}", label=label, pos=[float(v) for v in pos],
                attrs=list(oc["attrs"]), height=float(oc["height"]),
                footprint_r=float(oc["footprint_r"]), yaw=float(yaw or 0.0),
                tip_dir=list(tip) if tip is not None else None))
        self.hands: list[list[float]] = []
        self.held: Optional[SceneObject] = None
        self.held_yaw0: float = 0.0          # 잡을 때 손목 yaw (회전 추적용)
        self.handed_over: list[SceneObject] = []
        self.tick_count = 0
        self.tcp = np.asarray(self.m["start_xyz"], dtype=float)
        self.tcp_yaw = 0.0
        self.pull_active = False
        self.events: list[_Event] = []
        self.log: list[str] = []
        self.sense_fail = False              # True면 인식 실패를 흉내 낸다
        self.time = 0.0                      # 모의 시간 (초). MockRobot.spin_once(dt)가 앞으로 돌린다
        self.history: list[tuple] = []       # (시간, TCP, 손 목록, 들고 있는 물체 id) — 검증용 기록

    # ───────── 장면 ─────────
    def snapshot(self) -> Scene:
        return Scene(objects=copy.deepcopy(self.objects), hands=copy.deepcopy(self.hands),
                     near_mm=float(self.cfg["scene"]["relation_near_mm"]), ok=not self.sense_fail)

    def get(self, obj_id: str) -> Optional[SceneObject]:
        return next((o for o in self.objects if o.id == obj_id), None)

    def depth(self, o: SceneObject) -> float:
        r = self.cfg["robot"]
        return grasp_depth(o.height, r["grasp_dz"], r["grasp_max_depth_ratio"])

    # ───────── 사람 손 ─────────
    def put_hand(self, xyz) -> None:
        self.hands.append([float(v) for v in xyz])
        self.log.append(f"tick {self.tick_count}: 손 넣음 {list(xyz)}")

    def remove_hands(self) -> None:
        self.hands.clear()
        self.log.append(f"tick {self.tick_count}: 손 뺌")

    # ───────── 사건 주입 ─────────
    def add_event(self, cond: Cond, action: Action, name: str = "") -> None:
        self.events.append(_Event(cond, action, name))

    def near(self, xyz, r: float) -> Cond:
        target = np.asarray(xyz, dtype=float)
        return lambda w: float(np.linalg.norm(w.tcp - target)) <= r

    def after_ticks(self, n: int) -> Cond:
        due = self.tick_count + n
        return lambda w: w.tick_count >= due

    def after_time(self, seconds: float) -> Cond:
        due = self.time + seconds
        return lambda w: w.time >= due - 1e-9

    def _fire_events(self) -> None:
        fired = [ev for ev in self.events if ev.cond(self)]
        self.events = [ev for ev in self.events if ev not in fired]
        for ev in fired:
            self.log.append(f"t={self.time:.1f}s: 사건 '{ev.name}'")
            ev.action(self)

    def advance(self, dt: float) -> None:
        """시간이 dt만큼 흐름 (로봇이 멈춰 있어도). 시간 조건 사건을 실행하고 기록을 남긴다."""
        self.time += dt
        self._fire_events()
        self.history.append((self.time, self.tcp.copy(), copy.deepcopy(self.hands),
                             self.held.id if self.held else None))

    # ───────── 로봇 연동 (MockRobot이 호출) ─────────
    def on_tick(self, tcp: np.ndarray, yaw: float) -> None:
        self.tick_count += 1
        self.tcp = np.asarray(tcp, dtype=float)
        self.tcp_yaw = float(yaw)
        if self.held is not None:
            o = self.held
            o.pos = [float(tcp[0]), float(tcp[1]),
                     max(0.0, float(tcp[2]) - o.height + self.depth(o))]
            if o.tip_dir is not None:      # 손목이 돈 만큼 날 방향도 돈다
                d = wrap180(yaw - self.held_yaw0)
                if abs(d) > 1e-9:
                    o.tip_dir = rot2d(o.tip_dir, d).tolist()
                    self.held_yaw0 = float(yaw)
            hp = np.asarray(self.cfg["handover_point"], dtype=float)
            near = np.linalg.norm(self.tcp - hp) <= self.m["pull_radius_mm"]
            if self.m["pull_on_handover"] and near:
                if not self.pull_active:
                    self.log.append(f"tick {self.tick_count}: 사람이 당김")
                self.pull_active = True
            elif self.pull_active and not near:
                self.pull_active = False                 # 받기 전에 로봇이 떠남 → 당김 끝
                self.log.append(f"tick {self.tick_count}: 당김 끝 (로봇이 떠남)")
        self._fire_events()

    def try_grasp(self, tcp, yaw: float) -> Optional[SceneObject]:
        tcp = np.asarray(tcp, dtype=float)
        best, bd = None, float("inf")
        for o in self.objects:
            grasp_z = o.pos[2] + o.height - self.depth(o)
            d = float(np.linalg.norm(o.p[:2] - tcp[:2]))
            if d <= self.m["grasp_xy_tol_mm"] and abs(tcp[2] - grasp_z) <= self.m["grasp_z_tol_mm"] and d < bd:
                best, bd = o, d
        self.held = best
        self.held_yaw0 = float(yaw)
        if best:
            self.log.append(f"tick {self.tick_count}: {best.id} 잡음")
        return best

    def release(self) -> Optional[str]:
        """그리퍼를 열었을 때. 사람이 당기고 있으면 사람에게 넘어간다. 반환: 'handed' | 'dropped' | None"""
        if self.held is None:
            return None
        o, self.held = self.held, None
        if self.pull_active:
            self.objects.remove(o)
            self.handed_over.append(o)
            self.pull_active = False
            self.log.append(f"tick {self.tick_count}: {o.id} 사람에게 전달")
            return "handed"
        o.pos[2] = 0.0
        self.log.append(f"tick {self.tick_count}: {o.id} 내려놓음 {[round(v) for v in o.pos[:2]]}")
        return "dropped"

    def tool_force_z(self) -> float:
        """툴 z축 힘 크기: 들고 있는 물체 바닥(또는 그리퍼 끝)이 테이블에 닿으면 접촉 힘 + 사람이 당기는 힘."""
        f = 0.0
        bottom = self.tcp[2] - (self.held.height - self.depth(self.held) if self.held else 0.0)
        if bottom <= 0.0:
            f += self.m["contact_force_n"]
        if self.pull_active:
            f += self.m["pull_force_n"]
        return f
