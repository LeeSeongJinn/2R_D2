"""직접교시로 물체 위치 찍기 → 고정 배치(static_layout.yaml). 로봇에 이동 명령을 보내지 않는 순수 계산.

사람이 핸드 가이딩으로 TCP(손끝)를 대면 그때의 TCP 좌표만 읽는다.
  1) 테이블 높이: 손끝을 테이블 면에 대고 한 번
  2) 물체마다: 윗면 중심 → (긴 물체) 한쪽 끝 → (날카로운 물체) 날 끝
     - 윗면 높이 − 테이블 높이 = 실제 높이 → config 높이와 다르면 경고 (잡는 높이가 틀어짐)
     - 중심→끝 방향 = yaw (긴 축), 중심→날 끝 = tip_dir
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..config import workspace_box
from ..geom import in_box, wrap180
from ..types import Scene, SceneObject


class TeachSession:
    def __init__(self, cfg: dict, height_tol_mm: float = 15.0):
        self.cfg = cfg
        self.table_z: Optional[float] = None
        self.objects: list[SceneObject] = []
        self.height_tol = height_tol_mm
        self.notes: list[str] = []

    def set_table(self, tcp_xyz) -> float:
        self.table_z = float(tcp_xyz[2])
        return self.table_z

    def add(self, label: str, top_center, end=None, tip=None) -> SceneObject:
        if self.table_z is None:
            raise ValueError("먼저 테이블 높이를 찍으세요 (set_table)")
        if label not in self.cfg["objects"]:
            raise ValueError(f"모르는 물체 '{label}' (가능: {', '.join(self.cfg['objects'])})")
        oc = self.cfg["objects"][label]
        c = np.asarray(top_center, float)
        measured_h = float(c[2] - self.table_z)
        if abs(measured_h - oc["height"]) > self.height_tol:
            self.notes.append(f"{label}: 찍은 높이 {measured_h:.0f}mm vs 설정 {oc['height']}mm "
                              f"(차이 {measured_h - oc['height']:+.0f}) → objects.{label}.height 확인")
        yaw = 0.0
        if end is not None:
            d = np.asarray(end, float)[:2] - c[:2]
            if np.linalg.norm(d) < 10:
                raise ValueError("끝점이 중심에서 너무 가까워요 (10mm 이상 떨어진 곳을 찍으세요)")
            yaw = wrap180(math.degrees(math.atan2(d[1], d[0])))
        tip_dir = None
        if tip is not None:
            d = np.asarray(tip, float)[:2] - c[:2]
            if np.linalg.norm(d) < 10:
                raise ValueError("날 끝이 중심에서 너무 가까워요")
            tip_dir = (d / np.linalg.norm(d)).tolist()
            if end is None:
                yaw = wrap180(math.degrees(math.atan2(d[1], d[0])))
        if "sharp" in oc["attrs"] and tip_dir is None:
            self.notes.append(f"{label}: 날 끝을 안 찍어서 건네주기가 거부됩니다")
        n = sum(1 for o in self.objects if o.label == label)
        o = SceneObject(id=f"{label}_{n}", label=label, pos=[float(c[0]), float(c[1]), 0.0],
                        attrs=list(oc["attrs"]), height=float(oc["height"]), footprint_r=float(oc["footprint_r"]),
                        yaw=yaw, tip_dir=tip_dir)
        self.objects.append(o)
        return o

    def check(self) -> list:
        """겹침·구역 침범·작업 공간 밖 경고 (저장 전에 본다)."""
        out = list(self.notes)
        ws = workspace_box(self.cfg)
        for i, a in enumerate(self.objects):
            if not in_box([a.pos[0], a.pos[1], self.cfg["robot"]["travel_z"]], ws):
                out.append(f"{a.id}: 작업 공간 밖 {[round(v) for v in a.pos[:2]]}")
            for b in self.objects[i + 1:]:
                d = float(np.linalg.norm(a.p[:2] - b.p[:2]))
                if d < a.footprint_r + b.footprint_r:
                    out.append(f"{a.id}·{b.id} 겹침 ({d:.0f}mm < {a.footprint_r + b.footprint_r:.0f})")
        cup_r = self.cfg["objects"]["red_cup"]["footprint_r"]
        for z, p in self.cfg["zones"].items():
            for o in self.objects:
                d = float(np.linalg.norm(np.asarray(p[:2], float) - o.p[:2]))
                if d < cup_r + o.footprint_r:
                    out.append(f"구역 {z} 자리에 {o.id}가 있음 ({d:.0f}mm) — 놓을 곳이 막힘")
        return out

    def scene(self) -> Scene:
        return Scene(objects=list(self.objects), near_mm=float(self.cfg["scene"]["relation_near_mm"]))
