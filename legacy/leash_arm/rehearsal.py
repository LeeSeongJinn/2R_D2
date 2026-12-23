"""공중 리허설 — 실제 경로를 그대로 따라가되 모든 높이를 dz만큼 올리고, 그리퍼·힘 감지는 하지 않는다.

좌표가 틀렸거나 손목 방향이 이상해도 아무것도 부딪히지 않은 채 눈으로 확인할 수 있다.
기존 파일을 고치지 않고 파이프라인에 '덧씌우는' 방식으로 동작한다:
  - 실행기 run()을 감싸서, 게이트 2를 통과한 계획을 위로 올리고 다시 게이트 2로 검사한 뒤 실행
  - 고정 배치 인식이 '옮긴 결과'를 기억하지 않게 on_executed를 막는다 (리허설은 아무것도 옮기지 않음)
  - 말하는 문장 앞에 [공중 리허설]을 붙인다
"""
from __future__ import annotations

import copy

from .types import Decision, ExecResult, Plan

TAG = "[공중 리허설]"


def air_shift_plan(plan: Plan, dz: float) -> Plan:
    if dz <= 0:
        raise ValueError("공중 리허설 높이(dz)는 0보다 커야 합니다")
    p = copy.deepcopy(plan)
    for k in p.keyposes:
        k.xyz = [float(k.xyz[0]), float(k.xyz[1]), float(k.xyz[2]) + float(dz)]
        k.grip = None                      # 그리퍼는 절대 움직이지 않는다
        k.force_down = False               # 바닥까지 내려가지 않는다
        k.meta = {**k.meta, "rehearsal": True, "air_dz": float(dz)}
    return p


def install_air_rehearsal(pipeline, dz: float) -> None:
    """이미 만든 Pipeline에 공중 리허설을 덧씌운다 (되돌릴 수 없음 — 리허설용 파이프라인을 따로 만들어 쓸 것)."""
    if dz <= 0:
        raise ValueError("공중 리허설 높이(dz)는 0보다 커야 합니다")
    min_dz = 2.0 * pipeline.cfg["robot"]["grasp_dz"] + pipeline.cfg["plan"]["place_overshoot_mm"]
    if dz < min_dz:                            # 잡는 높이는 물체 윗면보다 grasp_dz 아래 → 그만큼은 넘게 올려야 안 닿음
        raise ValueError(f"공중 리허설 높이는 {min_dz:.0f}mm 이상이어야 손가락이 물체에 닿지 않습니다")
    ex = pipeline.executor
    orig_run = ex.run

    def run(plan, plan_scene, **kw):
        shifted = air_shift_plan(plan, dz)
        g = pipeline.ag.check(shifted, plan_scene, start_xyz=pipeline.robot.current_xyz())
        if g.decision == Decision.REFUSE:
            return ExecResult(False, Decision.HALT, f"공중 리허설 경로가 안전하지 않아요: {'; '.join(g.reasons)}")
        return orig_run(g.plan, plan_scene, **kw)

    ex.run = run
    if hasattr(pipeline.per, "on_executed"):
        pipeline.per.on_executed = lambda steps: None          # 아무것도 옮기지 않았으니 배치를 바꾸지 않는다
    orig_say = pipeline.say_fn

    def say(text):
        if orig_say:
            orig_say(f"{TAG} {text}")
    pipeline.say_fn = say
    ex.say_fn = say
    orig_handle = pipeline.handle

    def handle(text):                          # 로그에서 진짜 실행과 헷갈리지 않게 표시
        ep = orig_handle(text)
        ep.message = f"{TAG} {ep.message}"
        ep.latency["air_rehearsal_dz"] = float(dz)
        return ep
    pipeline.handle = handle
    pipeline.air_rehearsal_dz = float(dz)
