"""공통 데이터 구조 — 모든 모듈이 이 형식으로 주고받는다."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class Decision(str, Enum):
    EXECUTE = "실행"
    MODIFY = "바꿔 실행"
    CLARIFY = "되묻기"
    REFUSE = "거부"
    HALT = "정지"
    CANCEL = "취소"                  # 되묻기 중 사용자가 취소


@dataclass
class SceneObject:
    id: str                          # 예: scissors_0
    label: str                       # config.objects 키
    pos: list                        # [x, y, z] mm, 로봇 좌표계. 물체 '바닥' 중심
    attrs: list = field(default_factory=list)
    height: float = 0.0              # 0이면 미지정 (인식기가 config에서 채움)
    footprint_r: float = 0.0         # 위에서 본 반경 (mm)
    yaw: float = 0.0                 # 물체 긴 축 방향 (deg, 로봇 좌표계)
    tip_dir: Optional[list] = None   # 날카로운 끝 방향 XY 단위벡터. 모르면 None
    conf: float = 1.0                # 인식 신뢰도

    @property
    def p(self) -> np.ndarray:
        return np.asarray(self.pos, dtype=float)


@dataclass
class Scene:
    objects: list = field(default_factory=list)   # [SceneObject]
    hands: list = field(default_factory=list)     # [[x, y, z], ...] 사람 손 위치
    stamp: float = 0.0
    near_mm: float = 0.0                          # 'near' 관계 거리 (0이면 관계 생략)
    ok: bool = True                               # 인식 성공 여부 (False면 게이트 3이 정지)

    def get(self, obj_id: str) -> Optional[SceneObject]:
        return next((o for o in self.objects if o.id == obj_id), None)

    def by_label(self, label: str) -> list:
        return [o for o in self.objects if o.label == label]

    def to_graph(self) -> dict:
        """AMP1식 장면 그래프 — LLM에 그대로 넘긴다 (좌표는 참고용, LLM이 계산하지 않음)."""
        objs = [{"id": o.id, "type": o.label, "attrs": list(o.attrs),
                 "pos_mm": [round(v) for v in o.pos]} for o in self.objects]
        rel = []
        if self.near_mm > 0:
            for i, a in enumerate(self.objects):
                for b in self.objects[i + 1:]:
                    d = float(np.linalg.norm(a.p[:2] - b.p[:2]))
                    if d < self.near_mm:
                        rel.append(f"{a.id} near {b.id} ({d:.0f}mm)")
        return {"objects": objs, "hands_mm": [[round(v) for v in h] for h in self.hands],
                "relations": rel}


@dataclass
class Keypose:
    """SOLVE식 핵심 자세 하나 + 도착 후 할 일.

    abc: 두산 posx의 (A, B, C) ZYZ 오일러각. 그리퍼가 아래를 볼 때 손목 yaw = A − C.
    """
    xyz: list
    abc: list
    grip: Optional[str] = None       # None | "open" | "close" | "release_on_pull"
    vel: Optional[float] = None      # 이 구간 속도 상한 (None이면 기본값)
    tag: str = ""                    # 예: pick:grasp
    force_down: bool = False         # 힘 센서로 바닥 닿을 때까지 하강
    holding: Optional[str] = None    # 이 자세로 가는 동안 들고 있는 물체 id
    meta: dict = field(default_factory=dict)

    @property
    def p(self) -> np.ndarray:
        return np.asarray(self.xyz, dtype=float)


@dataclass
class Step:
    skill: str                       # pick | place | handover
    args: dict = field(default_factory=dict)


@dataclass
class Plan:
    steps: list = field(default_factory=list)          # [Step]
    keyposes: list = field(default_factory=list)       # [Keypose]
    clarify_question: Optional[str] = None
    candidates: list = field(default_factory=list)
    rationale: str = ""
    error: Optional[str] = None      # 검증 실패 이유 (재계획 후에도 실패하면 남음)


@dataclass
class GateResult:
    gate: str                        # task | action | commit
    decision: Decision
    risk: float
    reasons: list = field(default_factory=list)
    plan: Optional[Plan] = None      # 바꿔 실행일 때 수정된 계획
    flags: list = field(default_factory=list)   # 기계용 표시 (예: "replan")

    def to_dict(self) -> dict:
        return {"gate": self.gate, "decision": self.decision.value,
                "risk": round(float(self.risk), 3), "reasons": list(self.reasons),
                "flags": list(self.flags)}


def plan_to_dict(plan: Optional[Plan]) -> Optional[dict]:
    if plan is None:
        return None
    return {
        "steps": [asdict(s) for s in plan.steps],
        "keyposes": [asdict(k) for k in plan.keyposes],
        "clarify_question": plan.clarify_question,
        "candidates": list(plan.candidates),
        "rationale": plan.rationale,
        "error": plan.error,
    }


@dataclass
class ExecEvent:
    t: float                         # 시각 (초)
    kind: str                        # move | halt | resume | grip | grasp_fail | replan | handover | place | abort | info
    msg: str                         # 사람이 읽는 한국어
    xyz: Optional[list] = None
    data: dict = field(default_factory=dict)


@dataclass
class ExecResult:
    success: bool
    final: Decision                  # 성공이면 EXECUTE, 중단이면 HALT
    reason: str = ""
    events: list = field(default_factory=list)   # [ExecEvent]
    halts: int = 0
    replans: int = 0


@dataclass
class Episode:
    id: str
    command: str
    started: float
    decision: Decision
    message: str
    success: Optional[bool] = None   # 실행했을 때만 True/False
    answer_to: Optional[str] = None  # 되묻기에 대한 대답이면 원래 명령
    target_hint: Optional[str] = None
    scene: dict = field(default_factory=dict)
    gates: list = field(default_factory=list)      # [GateResult.to_dict()]
    plan: Optional[dict] = None                    # 플래너 원본
    plan_final: Optional[dict] = None              # 게이트 2가 고친 계획
    events: list = field(default_factory=list)     # [asdict(ExecEvent)]
    latency: dict = field(default_factory=dict)    # 단계별 초
    dry_run: bool = False
