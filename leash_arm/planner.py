"""SOLVE — 계획: 명령 → (LLM) 동작 3종 선택 → (코드) 핵심 자세(keypose)로 펼치기.

설계 원칙
- LLM은 좌표·속도를 만들지 않는다. pick/place/handover와 대상 id만 고른다.
- 좌표는 장면 + config로 코드가 계산한다 → 게이트 2가 숫자로 검사할 수 있다.
- 계획이 규칙을 어기면 실패 이유를 LLM에 돌려주고 재계획한다 (SOLVE식 반성, llm.max_replans회).
- 플래너는 안전을 판단하지 않는다. 안전은 게이트의 일이다.
  예: 건네줄 때 날 방향은 잡을 때 그대로 둔다 → 게이트 2가 위험을 보고 손목을 돌린다.
- LLMError는 그대로 올린다 → 상위에서 fail-closed.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .geom import grasp_depth, unit, wrap180, yaw_to_abc
from .llm import BaseLLM
from .types import Keypose, Plan, Scene, SceneObject, Step

SKILLS = ("pick", "place", "handover")


class PlanError(ValueError):
    pass


def grasp_yaw(obj_yaw: float, offset: float) -> float:
    """물체 긴 축에 직각으로 잡는 손목 yaw. 평행 그리퍼는 180° 대칭이라 [-90, 90]으로 줄여 손목 회전을 최소화."""
    g = wrap180(obj_yaw + offset)
    if g > 90.0:
        g -= 180.0
    elif g < -90.0:
        g += 180.0
    return g


class Planner:
    def __init__(self, cfg: dict, llm: BaseLLM):
        self.cfg = cfg
        self.llm = llm
        self.r = cfg["robot"]
        self.pl = cfg["plan"]
        self.down = list(map(float, self.r["tool_down_abc"]))

    # ───────── 1) LLM 호출 + 검증 + 반성 재계획 ─────────
    def make_plan(self, command: str, scene: Scene, target_hint: Optional[str] = None) -> Plan:
        graph = scene.to_graph()
        feedback: Optional[str] = None
        last_err: Optional[str] = None
        for _ in range(1 + int(self.cfg["llm"]["max_replans"])):
            raw = self.llm.plan(command, graph, feedback, target_hint)
            if raw.get("ambiguous"):
                cands = [c for c in (raw.get("candidates") or []) if isinstance(c, str) and scene.get(c)]
                return Plan(clarify_question=str(raw.get("question") or "어떤 걸 말씀하시는 건가요?"),
                            candidates=cands, rationale=str(raw.get("rationale", "")))
            try:
                steps = self.validate(raw.get("steps"), scene)
            except PlanError as e:
                last_err = str(e)
                feedback = f"이전 계획이 거부됨: {last_err}. 규칙을 지켜 다시 계획하라."
                continue
            return Plan(steps=steps, keyposes=self.expand(steps, scene),
                        rationale=str(raw.get("rationale", "")))
        return Plan(error=last_err, rationale="재계획 후에도 검증 실패")

    def validate(self, raw_steps, scene: Scene) -> list:
        if not isinstance(raw_steps, list) or not raw_steps:
            raise PlanError("동작 목록이 비어 있거나 형식이 틀림")
        if len(raw_steps) > self.pl["max_steps"]:
            raise PlanError(f"동작이 너무 많음 (최대 {self.pl['max_steps']})")
        steps: list[Step] = []
        holding: Optional[str] = None
        for i, s in enumerate(raw_steps):
            if not isinstance(s, dict):
                raise PlanError(f"{i}번: 동작 형식이 틀림")
            sk = s.get("skill")
            if sk not in SKILLS:
                raise PlanError(f"{i}번: 모르는 동작 '{sk}' (가능: {', '.join(SKILLS)})")
            if sk == "pick":
                if holding:
                    raise PlanError(f"{i}번: 이미 {holding}을(를) 들고 있음")
                oid = s.get("object")
                o = scene.get(oid) if isinstance(oid, str) else None
                if o is None:
                    raise PlanError(f"{i}번: 장면에 없는 물체 '{oid}'")
                if "fixed" in o.attrs:
                    raise PlanError(f"{i}번: {oid}는 고정된 물체라 집을 수 없음")
                holding = oid
                steps.append(Step("pick", {"object": oid}))
            elif sk == "place":
                z = s.get("zone")
                if z not in self.cfg["zones"]:
                    raise PlanError(f"{i}번: 없는 구역 '{z}' (가능: {', '.join(self.cfg['zones'])})")
                if not holding:
                    raise PlanError(f"{i}번: 들고 있는 물체 없이 place")
                steps.append(Step("place", {"zone": z, "object": holding}))
                holding = None
            else:
                if not holding:
                    raise PlanError(f"{i}번: 들고 있는 물체 없이 handover")
                steps.append(Step("handover", {"object": holding}))
                holding = None
        if holding:
            raise PlanError(f"{holding}을(를) 집기만 하고 내려놓지 않음")
        return steps

    # ───────── 2) 핵심 자세로 펼치기 ─────────
    def expand(self, steps: list, scene: Scene) -> list:
        kps: list[Keypose] = []
        yaw_of: dict = {}
        for j, st in enumerate(steps):
            o = scene.get(st.args["object"])
            if st.skill == "pick":
                yaw_of[o.id] = grasp_yaw(o.yaw, self.pl["grasp_yaw_offset"])
                new = self._pick(o, yaw_of[o.id])
            elif st.skill == "place":
                new = self._place(o, st.args["zone"], yaw_of.get(o.id, st.args.get("yaw", 0.0)))
            else:
                new = self._handover(o, yaw_of.get(o.id, st.args.get("yaw", 0.0)))
            for k in new:
                k.meta = {**k.meta, "step": j}
            kps += new
        return kps

    def expand_place(self, o: SceneObject, zone: str, yaw: float) -> list:
        """들고 있는 물체를 구역에 내려놓기만 (건네주기 시간 초과 때 실행기가 쓴다)."""
        kps = self._place(o, zone, yaw)
        for k in kps:
            k.meta = {**k.meta, "step": 0}
        return kps

    def _depth(self, o: SceneObject) -> float:
        return grasp_depth(o.height, self.r["grasp_dz"], self.r["grasp_max_depth_ratio"])

    def _abc(self, yaw: float) -> list:
        return yaw_to_abc(yaw, self.down)

    def _pick(self, o: SceneObject, yaw: float) -> list:
        x, y = o.pos[0], o.pos[1]
        top = o.pos[2] + o.height
        r, pl, abc = self.r, self.pl, self._abc(yaw)
        m = {"skill": "pick", "object": o.id, "pick_yaw": yaw}
        return [
            Keypose([x, y, r["travel_z"]], abc, grip="open", vel=r["vel_default"], tag="pick:above", meta=m),
            Keypose([x, y, top + r["approach_dz"]], abc, vel=r["vel_default"], tag="pick:approach", meta=m),
            Keypose([x, y, top - self._depth(o)], abc, grip="close", vel=pl["vel_grasp"], tag="pick:grasp", meta=m),
            Keypose([x, y, r["travel_z"]], abc, vel=pl["vel_lift"], tag="pick:lift", holding=o.id, meta=m),
        ]

    def _place(self, o: SceneObject, zone: str, yaw: float) -> list:
        zx, zy, zz = map(float, self.cfg["zones"][zone])
        r, pl, abc = self.r, self.pl, self._abc(yaw)
        contact = zz + o.height - self._depth(o)          # 물체 바닥이 테이블에 닿는 TCP 높이
        m = {"skill": "place", "object": o.id, "zone": zone, "pick_yaw": yaw}
        return [
            Keypose([zx, zy, r["travel_z"]], abc, vel=r["vel_default"], tag="place:above", holding=o.id, meta=m),
            Keypose([zx, zy, contact + pl["place_precontact_mm"]], abc, vel=pl["vel_place_approach"],
                    tag="place:approach", holding=o.id, meta=m),
            Keypose([zx, zy, max(contact - pl["place_overshoot_mm"], self.cfg["safety"]["min_z"])], abc,
                    grip="open", vel=pl["vel_force_down"],
                    force_down=True, tag="place:touch", holding=o.id, meta=m),
            Keypose([zx, zy, r["travel_z"]], abc, vel=pl["vel_lift"], tag="place:retreat", meta=m),
        ]

    def _handover(self, o: SceneObject, yaw: float) -> list:
        hp = np.asarray(self.cfg["handover_point"], dtype=float)
        stage_xy = hp[:2] - unit(self.cfg["human_side_dir"]) * self.pl["handover_stage_back_mm"]
        stage = [float(stage_xy[0]), float(stage_xy[1]), float(self.r["travel_z"])]
        r, abc = self.r, self._abc(yaw)        # 손목을 돌리지 않는다 — 날 방향 보정은 게이트 2의 몫
        m = {"skill": "handover", "object": o.id, "pick_yaw": yaw}
        return [
            Keypose(stage, abc, vel=r["vel_default"], tag="handover:stage", holding=o.id, meta=m),
            Keypose(hp.tolist(), abc, grip="release_on_pull", vel=r["vel_handover"],
                    tag="handover:offer", holding=o.id, meta=m),
            Keypose(stage, abc, vel=r["vel_default"], tag="handover:retreat", meta=m),
        ]
