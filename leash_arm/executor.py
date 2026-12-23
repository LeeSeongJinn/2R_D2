"""실행기 — 게이트를 통과한 계획을 실제로 움직인다. 움직이는 동안에도 게이트 3으로 계속 감시한다.

핵심 자세마다
  ① 출발 전 장면을 다시 보고 게이트 3 검사 (손·물체 이동·인식 실패)
  ② 비동기로 출발 → 도착할 때까지 monitor_hz로 [장면 → 게이트 3] 반복
     위반이면 즉시 정지 → 손이 commit_clear_hold_s 동안 계속 없으면 재개, commit_wait_s 넘으면 중단
  ③ 도착 후 그리퍼 처리
     close           : 못 잡았으면 열고 들어 올린 뒤, 장면을 다시 보고 그 단계부터 다시 계획 (max_grasp_retries)
     release_on_pull : 사람이 잡아당기는 힘(handover_pull_n)을 느끼면 연다. 시간 초과면 put_away_zone에 내려놓는다
     force_down      : 내려가는 동안 바닥 접촉 힘(place_force_n)을 느끼면 멈추고 연다
  집을 물체가 움직였으면(게이트 3 replan) 그 단계부터 새 장면으로 다시 펼치고 게이트 2를 다시 통과시킨다.
정지할 때는 항상 '정지 명령 → 멈춤 확인' 뒤에만 다음 동작(그리퍼, 다시 출발, 다시 계획)으로 간다.
Ctrl+C도 정지 → 멈춤 확인을 한 뒤에 위로 올린다.
예외가 나면 로봇을 멈추고 실패로 끝낸다 (예외를 삼키지 않고 기록한다).
"""
from __future__ import annotations

import copy
from typing import Callable, Optional

import numpy as np

from .gates import ActionGate, CommitGate
from .geom import abc_to_yaw
from .planner import Planner
from .robot import RobotError
from .types import Decision, ExecEvent, ExecResult, Keypose, Plan, Scene


class _Abort(Exception):
    pass


class _Replan(Exception):
    def __init__(self, why: str):
        super().__init__(why)
        self.why = why


class Executor:
    def __init__(self, cfg: dict, robot, gripper, perception, planner: Planner,
                 action_gate: ActionGate, commit_gate: CommitGate,
                 say: Optional[Callable[[str], None]] = None,
                 on_event: Optional[Callable[[ExecEvent], None]] = None):
        self.cfg = cfg
        self.ex = cfg["executor"]
        self.robot, self.gripper, self.per = robot, gripper, perception
        self.planner, self.ag, self.cg = planner, action_gate, commit_gate
        self.say_fn = say
        self.on_event = on_event
        self.abort_reason: Optional[Callable] = None
        self.dt = 1.0 / self.ex["monitor_hz"]
        self.resp = cfg["responses"]

    # ───────── 기록·말하기 ─────────
    def _ev(self, kind: str, msg: str, **data) -> None:
        try:
            xyz = [round(float(v), 1) for v in self.robot.current_xyz()]
        except Exception:                            # 드라이버가 멎어 위치를 못 읽어도 '멈췄다'는 기록은 남긴다
            if kind != "abort":
                raise
            xyz = []
        ev = ExecEvent(t=self.robot.now(), kind=kind, msg=msg, xyz=xyz, data=data)
        self.events.append(ev)
        if self.on_event:
            try:
                self.on_event(ev)
            except Exception:
                pass                                 # 대시보드 갱신 실패로 로봇을 세우지 않는다 (기록은 events에 남음)

    def _say(self, text: str) -> None:
        if self.say_fn:
            self.say_fn(text)

    def _safe_stop(self) -> str:
        """중단할 때: 정지하고 멈춤을 확인한다. 확인하지 못하면 사람에게 알릴 문장을 돌려준다."""
        try:
            self.robot.stop_and_wait()
            return ""
        except Exception as e:
            return f" / {e}"

    # ───────── 실행 ─────────
    def run(self, plan: Plan, plan_scene: Scene, abort_reason: Optional[Callable] = None) -> ExecResult:
        """abort_reason(holding=None): 멈춰야 하면 이유 문장, 아니면 None. 움직이거나 기다리는 동안 계속 묻는다."""
        self.abort_reason = abort_reason
        try:
            return self._run(plan, plan_scene)
        except BaseException as e:                   # Ctrl+C·종료 신호: Exception이 아니라서 _run에서 안 잡힌다
            warn = self._safe_stop()
            self._ev("abort", f"중단했어요: {type(e).__name__}{warn}")
            if warn:
                raise RobotError(warn.strip(" /")) from e
            raise

    def _run(self, plan: Plan, plan_scene: Scene) -> ExecResult:
        self.events: list[ExecEvent] = []
        self.halts = 0
        self.replans = 0
        self.plan = plan
        self.plan_scene = plan_scene
        self.kps: list[Keypose] = list(copy.deepcopy(plan.keyposes))
        self._pull_base: Optional[float] = None
        replans_left = self.ex["max_replans"]
        grasp_left = self.ex["max_grasp_retries"]
        i = 0
        try:
            while i < len(self.kps):
                kp = self.kps[i]
                try:
                    self._move(kp)
                except _Replan as r:
                    if replans_left <= 0:
                        raise _Abort(f"{r.why} — 다시 계획할 기회를 다 썼어요") from None
                    replans_left -= 1
                    i = self._replan_from(i, r.why)
                    continue
                self._check_abort(kp.holding)        # 놓기 직전에 카드를 한 번 더
                if kp.grip == "open":
                    self.gripper.open()
                    self._ev("grip", "그리퍼를 열었어요", tag=kp.tag)
                elif kp.grip == "close":
                    if not self.gripper.close():
                        self._ev("grasp_fail", "잡지 못했어요", tag=kp.tag)
                        self._say(self.resp["잡기_실패"])
                        if grasp_left <= 0:
                            raise _Abort("여러 번 시도했지만 잡지 못했어요")
                        grasp_left -= 1
                        self.gripper.open()
                        self._lift_here(kp)
                        i = self._replan_from(i, "잡기 실패", back_to_step_start=True)
                        continue
                    self._ev("grip", "잡았어요", tag=kp.tag, width=self.gripper.width())
                if kp.tag == "pick:lift" and kp.holding and self.gripper.width() < 0 and not self._held_ok(kp):
                    self._ev("grasp_fail", "들어 올렸는데 물체가 그대로 있어요 (카메라 확인)", tag=kp.tag)
                    self._say(self.resp["잡기_실패"])
                    if grasp_left <= 0:
                        raise _Abort("여러 번 시도했지만 잡지 못했어요")
                    grasp_left -= 1
                    self.gripper.open()
                    i = self._replan_from(i, "잡기 실패 (카메라 확인)", back_to_step_start=True)
                    continue
                elif kp.grip == "release_on_pull":
                    if not self._wait_pull(kp):
                        self._switch_to_put_away(i, kp)
                        i += 1
                        continue
                i += 1
            self._ev("done", "완료")
            return ExecResult(True, Decision.EXECUTE, "", self.events, self.halts, self.replans)
        except _Abort as a:
            why = str(a) + self._safe_stop()
            self._ev("abort", why)
            return ExecResult(False, Decision.HALT, why, self.events, self.halts, self.replans)
        except Exception as e:                      # 예상 못 한 오류도 일단 멈춘다
            why = f"{type(e).__name__}: {e}" + self._safe_stop()
            self._ev("abort", f"오류로 멈췄어요: {why}")
            return ExecResult(False, Decision.HALT, f"오류: {why}", self.events,
                              self.halts, self.replans)

    def _check_abort(self, holding: Optional[str] = None) -> None:
        why = self.abort_reason(holding) if self.abort_reason else None
        if why:
            raise _Abort(why)                        # _run이 정지하고 멈춤을 확인한다. 그리퍼는 열지 않는다

    # ───────── 한 구간 이동 (감시 포함) ─────────
    def _margin(self, vel: float) -> float:
        """다음 확인까지(1/monitor_hz) + 정지 지연(stop_latency_s) 동안 움직일 거리."""
        return float(vel) * (self.dt + self.ex["stop_latency_s"])

    def _check(self, kp: Keypose, margin: float = 0.0):
        scene = self.per.sense()
        return self.cg.check(self.robot.current_xyz(), kp, scene, self.plan_scene, margin_mm=margin)

    def _move(self, kp: Keypose) -> None:
        self._check_abort(kp.holding)
        vel = kp.vel if kp.vel is not None else self.cfg["robot"]["vel_default"]
        m = self._margin(vel)
        g = self._check(kp, m)
        if g.decision == Decision.HALT:
            if "replan" in g.flags:
                raise _Replan(g.reasons[0])
            self._halt_and_wait(kp, g, m)
        acc = self.cfg["robot"]["acc_default"]
        if kp.tag == "handover:offer":
            self._pull_base = self.robot.tool_force_z()       # 사람이 잡기 전 기준값
            self._say(self.resp["건네주기_대기"])
        base = self.robot.tool_force_z() if kp.force_down else 0.0
        self._ev("move", f"{kp.tag}로 이동", tag=kp.tag, vel=vel)
        self.robot.movel_async(kp.xyz, kp.abc, vel, acc)
        t_end = self.robot.now() + self.ex["move_timeout_s"]
        contact = False
        while self.robot.is_moving():
            self.robot.spin_once(self.dt)
            self._check_abort()
            if kp.force_down and abs(self.robot.tool_force_z() - base) > self.cfg["robot"]["place_force_n"]:
                self.robot.stop_and_wait()           # 멈춘 것을 확인한 뒤에 그리퍼를 연다
                contact = True
                self._ev("contact", "바닥에 닿았어요")
                break
            g = self._check(kp, m)
            if g.decision == Decision.HALT:
                t_stop = self.robot.now()
                self.robot.stop_and_wait()
                if "replan" in g.flags:
                    raise _Replan(g.reasons[0])
                self._halt_and_wait(kp, g, m)
                t_end += self.robot.now() - t_stop
                self.robot.movel_async(kp.xyz, kp.abc, vel, acc)
            if self.robot.now() > t_end:
                raise _Abort(f"{kp.tag}로 가는 데 너무 오래 걸려요")
        if kp.force_down and not contact:
            self._ev("info", "바닥 접촉을 느끼지 못했지만 목표 높이에 도착했어요")

    def _halt_and_wait(self, kp: Keypose, g, margin: float = 0.0) -> float:
        """정지 상태에서 손이 빠지기를 기다린다. 기다린 시간(초)을 돌려준다."""
        self.halts += 1
        self._ev("halt", g.reasons[0], flags=g.flags, risk=round(g.risk, 2))
        self._say(self.resp["손_대기"] if "hand" in g.flags else self.resp["정지"].format(reason=g.reasons[0]))
        t0 = self.robot.now()
        clear_since: Optional[float] = None
        while True:
            self.robot.spin_once(self.dt)
            self._check_abort()
            now = self.robot.now()
            g2 = self._check(kp, margin)            # 다시 출발할 속도 기준 여유로 판단 (재개 직후 재정지 방지)
            if g2.decision == Decision.EXECUTE:
                clear_since = now if clear_since is None else clear_since
                if now - clear_since >= self.ex["commit_clear_hold_s"] - 1e-9:
                    self._ev("resume", "다시 움직여요")
                    self._say(self.resp["재개"])
                    return now - t0
            else:
                if "replan" in g2.flags:
                    raise _Replan(g2.reasons[0])
                clear_since = None
            if now - t0 > self.cfg["safety"]["commit_wait_s"]:
                raise _Abort(f"{self.cfg['safety']['commit_wait_s']}초 동안 안전해지지 않아 멈춥니다")

    # ───────── 다시 계획 ─────────
    def _replan_from(self, i: int, why: str, back_to_step_start: bool = False) -> int:
        """핵심 자세 i가 속한 단계부터 새 장면으로 다시 펼치고 게이트 2를 다시 통과시킨다.
        새 계획에서 이어서 실행할 번호를 돌려준다."""
        self.replans += 1
        step = self.kps[i].meta.get("step", 0)
        steps = self.plan.steps[step:]
        scene = self.per.sense()
        if not scene.ok:
            raise _Abort("카메라로 다시 확인할 수 없어요")
        for st in steps:
            if scene.get(st.args["object"]) is None:
                raise _Abort(f"{st.args['object']}이(가) 보이지 않아요")
        new = self.planner.expand(steps, scene)
        for k in new:
            k.meta["step"] = k.meta.get("step", 0) + step
        g = self.ag.check(Plan(steps=steps, keyposes=new), scene, start_xyz=self.robot.current_xyz())
        if g.decision == Decision.REFUSE:
            raise _Abort("다시 세운 계획이 안전하지 않아요: " + "; ".join(g.reasons))
        first = next(j for j, k in enumerate(self.kps) if k.meta.get("step", 0) == step)
        start = first if back_to_step_start else i
        start = min(start, i)
        self.kps = self.kps[:start] + g.plan.keyposes
        self.plan_scene = scene
        self._ev("replan", f"다시 계획했어요 ({why})", decision=g.decision.value, reasons=g.reasons)
        return start

    def _held_ok(self, kp: Keypose) -> bool:
        """폭을 못 재는 그리퍼: 들어 올린 뒤 물체가 아직 테이블 원래 자리에 보이면 못 잡은 것.
        안 보이면(그리퍼에 가려짐) 잡은 것으로 본다."""
        scene = self.per.sense()
        o = scene.get(kp.holding)
        if o is None:
            return True
        tcp = self.robot.current_xyz()
        return float(np.linalg.norm(o.p[:2] - tcp[:2])) <= self.ex["grasp_verify_mm"] and o.pos[2] > 1.0

    def _lift_here(self, kp: Keypose) -> None:
        cur = self.robot.current_xyz()
        up = Keypose([float(cur[0]), float(cur[1]), float(self.cfg["robot"]["travel_z"])], list(kp.abc),
                     vel=self.cfg["plan"]["vel_lift"], tag="retry:lift")
        self._move(up)

    # ───────── 건네주기 ─────────
    def _wait_pull(self, kp: Keypose) -> bool:
        base = self._pull_base if self._pull_base is not None else self.robot.tool_force_z()
        self._pull_base = None
        t0 = self.robot.now()
        while self.robot.now() - t0 < self.ex["handover_timeout_s"]:
            self.robot.spin_once(self.dt)
            self._check_abort()
            if abs(self.robot.tool_force_z() - base) > self.ex["handover_pull_n"]:
                self.gripper.open()
                self._ev("handover", "사람이 받았어요")
                return True
        return False

    def _switch_to_put_away(self, i: int, kp: Keypose) -> None:
        zone = self.cfg["plan"]["put_away_zone"]
        self._ev("handover_timeout", f"받지 않아서 {zone} 구역에 내려놓아요")
        self._say(self.resp["건네주기_시간초과"].format(zone=zone))
        o = self.plan_scene.get(kp.holding)
        if o is None:
            raise _Abort("들고 있는 물체 정보를 찾을 수 없어요")
        place = self.planner.expand_place(o, zone, abc_to_yaw(kp.abc))
        for k in place:
            k.meta["step"] = kp.meta.get("step", 0)
        g = self.ag.check(Plan(keyposes=place), self.per.sense(), start_xyz=self.robot.current_xyz())
        if g.decision == Decision.REFUSE:
            raise _Abort("내려놓을 길이 안전하지 않아요: " + "; ".join(g.reasons))
        rest = [k for k in self.kps[i + 1:] if k.meta.get("step") != kp.meta.get("step")]
        self.kps = self.kps[:i + 1] + g.plan.keyposes + rest
