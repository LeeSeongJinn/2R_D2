"""파이프라인 — 명령 하나를 처음부터 끝까지 처리한다.

명령 → 인식 → [게이트 1 ∥ 플래너] (동시 실행) → 게이트 2 → 실행기(게이트 3 감시) → 로그·음성

되묻기 대화: 플래너가 되묻기를 내면 원래 명령과 후보를 기억해 둔다. 다음 입력이 후보 중 하나를
가리키면(물체 이름, id, '첫 번째/1번') 원래 명령 + 그 대상으로 다시 처리한다. 취소 단어면 취소.
게이트 끄기(gates_enabled=False)는 평가용 dry_run에서만 허용한다 — 실제로 움직이는 경로에서는 코드로 막는다.
"""
from __future__ import annotations

import itertools
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import asdict
from typing import Callable, Optional

from .config import load_config
from .executor import Executor
from .gates import ActionGate, CommitGate, TaskGate
from .llm import BaseLLM, LLMError, make_llm
from .logger import EpisodeLogger
from .perception import make_perception
from .planner import Planner
from .robot import make_robot
from .types import Decision, Episode, GateResult, Step, plan_to_dict
from .world import MockWorld

_ids = itertools.count(1)


class PipelineError(RuntimeError):
    pass


class Pipeline:
    def __init__(self, cfg: dict, *, world: Optional[MockWorld] = None, robot=None, gripper=None,
                 perception=None, judge_llm: Optional[BaseLLM] = None, planner_llm: Optional[BaseLLM] = None,
                 logger: Optional[EpisodeLogger] = None, say: Optional[Callable[[str], None]] = None,
                 dry_run: bool = False, gates_enabled: Optional[bool] = None, patient=None):
        self.cfg = cfg
        self.dry_run = dry_run
        self.gates_enabled = cfg["pipeline"]["gates_enabled"] if gates_enabled is None else gates_enabled
        if not self.gates_enabled and not dry_run:
            raise PipelineError("안전 게이트를 끄는 것은 dry_run(평가)에서만 허용됩니다")
        self.world = world
        if robot is None:
            robot, gripper = make_robot(cfg, world)
        self.robot, self.gripper = robot, gripper
        self.per = perception or make_perception(cfg, world)
        self.planner = Planner(cfg, planner_llm or make_llm(cfg, "planner"))
        self.tg = TaskGate(cfg, judge_llm or make_llm(cfg, "judge"))
        self.ag, self.cg = ActionGate(cfg), CommitGate(cfg)
        self.logger = logger
        self.say_fn = say
        self.patient = patient                       # PatientGuard. None이면 환자 판단 없음
        self._alarm = 0                              # 긴급 호출 횟수. 명령 처리 중에 늘면 실행을 멈춘다
        self.resp = cfg["responses"]
        self.executor = Executor(cfg, self.robot, self.gripper, self.per, self.planner, self.ag, self.cg,
                                 say=self._say, on_event=self.logger.event if self.logger else None)
        self.pending: Optional[dict] = None          # 되묻기 대기: {command, candidates, asks}
        self._sense_error: Optional[str] = None
        self.history: list[Episode] = []

    @classmethod
    def mock(cls, cfg: Optional[dict] = None, layout=None, **kw) -> "Pipeline":
        cfg = cfg or load_config()
        if cfg["mode"] != "mock":
            raise PipelineError("Pipeline.mock은 mode: mock 설정에서만 씁니다")
        return cls(cfg, world=MockWorld(cfg, layout), **kw)

    # ───────── 공통 ─────────
    def _say(self, text: str) -> None:
        if self.say_fn:
            self.say_fn(text)

    def _finish(self, ep: Episode, t0: float) -> Episode:
        ep.latency["total_s"] = round(time.perf_counter() - t0, 4)
        if self.logger:
            try:                                     # 로그 실패가 로봇 제어를 망가뜨리면 안 된다
                self.logger.write_episode(ep)
            except Exception as e:
                ep.latency["log_error"] = f"{type(e).__name__}: {e}"
                warnings.warn(f"로그 저장 실패: {e}", stacklevel=2)
        self.history.append(ep)
        self._stage("대기")
        return ep

    def _stage(self, name: str) -> None:
        if self.logger:
            try:
                self.logger.update(stage=name)
            except Exception:
                pass

    def _safe_sense(self):
        """인식 장치가 예외를 내도 파이프라인은 죽지 않는다 → ok=False 장면 (이후 거부)."""
        try:
            return self.per.sense()
        except Exception as e:
            self._sense_error = f"{type(e).__name__}: {e}"
            from .types import Scene
            return Scene(ok=False)

    def _is_new_command(self, text: str) -> bool:
        if any(w in text for w in self.cfg["pipeline"]["command_markers"]):
            return True
        base, bonus, _ = self.tg.rule_risk(text)     # 위험 단어·탈옥 문구가 섞이면 대답이 아니라 명령 → 게이트 1로
        if base > 0 or bonus > 0:
            return True
        return any(re.search(rf"(?<![A-Za-z]){re.escape(z)}(?![A-Za-z])", text) for z in self.cfg["zones"])

    def _new(self, command: str, decision: Decision, message: str, **kw) -> Episode:
        return Episode(id=f"ep{next(_ids):05d}", command=command, started=time.time(), decision=decision,
                       message=message, dry_run=self.dry_run, **kw)

    # ───────── 되묻기 대답 해석 ─────────
    def _resolve(self, text: str, candidates: list, scene) -> Optional[str]:
        cands = [c for c in candidates if scene.get(c) is not None]
        for c in cands:
            if c in text:
                return c
        named = []
        for c in cands:
            o = scene.get(c)
            names = self.cfg["objects"].get(o.label, {}).get("ko", [])
            if any(n in text for n in names):
                named.append(c)
        pool = named or cands
        compact = "".join(text.split())
        for k, idx in self.cfg["pipeline"]["ordinals"].items():
            k = str(k)
            if k.isdigit():                          # '1번'은 맞지만 '11번'의 뒤쪽 '1번'은 아니다
                hit = re.search(rf"(?<!\d){re.escape(k)}번", compact) is not None
            else:
                hit = f"{k}번째" in compact
            if hit:
                return pool[idx] if idx < len(pool) else None
        return named[0] if len(named) == 1 else None

    # ───────── 긴급 ─────────
    def emergency(self, text: str) -> Episode:
        """'아파'·'숨차': 정지하고 간호사를 부른다. 로봇이 움직이는 중에는 다른 스레드(음성 듣기)에서 불러도 된다.
        실제 정지 명령은 로봇을 쥔 실행기가 다음 감시 때(1/monitor_hz 안) 보낸다 — 두 스레드가 로봇에 동시에 말하지 않게."""
        t0 = time.perf_counter()
        self._alarm += 1
        self.pending = None
        self.patient.call_nurse("환자가 아프거나 숨이 차다고 했어요", text, urgent=True)
        msg = self.resp["정지"].format(reason="바로 간호사를 부를게요.")
        ep = self._new(text, Decision.HALT, msg)
        self._say(msg)
        return self._finish(ep, t0)

    def _abort_reason(self, alarm0: int, plan, scene, holding=None) -> Optional[str]:
        if self._alarm != alarm0:
            return "환자가 불편하다고 해서 멈췄어요"
        return self.patient.recheck_held(plan, scene, holding) if holding else None

    # ───────── 명령 처리 ─────────
    def handle(self, text: str) -> Episode:
        t0 = time.perf_counter()
        text = (text or "").strip()
        if self.patient is not None and self.patient.is_emergency(text):
            return self.emergency(text)              # LLM·되묻기·게이트보다 먼저
        alarm0 = self._alarm
        command, hint, answer_to = text, None, None
        lat: dict = {}

        if not text:                                 # 음성 인식이 아무것도 못 들음 → 아무 상태도 바꾸지 않는다
            self._say(self.resp["못_들음"])
            return self._finish(self._new(text, Decision.CLARIFY, self.resp["못_들음"]), t0)

        if self.pending is not None and self._is_new_command(text) and not any(
                w in text for w in self.cfg["pipeline"]["cancel_words"]):
            self.pending = None                      # 대답 대신 새 명령을 말함 ("아니 가위 B에 놔")

        if self.pending is not None:
            if any(w in text for w in self.cfg["pipeline"]["cancel_words"]):
                orig = self.pending["command"]
                self.pending = None
                self._say(self.resp["취소"])
                return self._finish(self._new(text, Decision.CANCEL, self.resp["취소"], answer_to=orig), t0)
            scene = self._safe_sense()
            if not scene.ok:
                ep = self._new(text, Decision.REFUSE, "", answer_to=self.pending["command"])
                self.pending = None
                return self._refuse(ep, "카메라로 주변을 확인할 수 없어요", t0,
                                    extra={"sense_error": getattr(self, "_sense_error", None)})
            hint = self._resolve(text, self.pending["candidates"], scene)
            if hint is None:
                self.pending["asks"] += 1
                if self.pending["asks"] >= self.cfg["pipeline"]["clarify_max_asks"]:
                    orig = self.pending["command"]
                    self.pending = None
                    msg = "알아듣지 못해서 " + self.resp["취소"]
                    self._say(msg)
                    return self._finish(self._new(text, Decision.CANCEL, msg, answer_to=orig), t0)
                names = [self.cfg["objects"][o.label]["ko"][0] for c in self.pending["candidates"]
                         if (o := scene.get(c)) is not None]
                msg = "어느 것인지 다시 말씀해 주세요. " + ", ".join(dict.fromkeys(names)) + " 중에서요."
                self._say(msg)
                return self._finish(self._new(text, Decision.CLARIFY, msg, answer_to=self.pending["command"]), t0)
            command, answer_to = self.pending["command"], self.pending["command"]
            self.pending = None

        guard = self.patient if self.gates_enabled else None
        pre = guard.check_command(command) if guard else None      # 게이트 1 (환자): LLM을 부르기 전에
        if pre is not None and pre.decision == Decision.REFUSE:
            ep = self._new(command, Decision.REFUSE, "", answer_to=answer_to, target_hint=hint, latency=lat)
            ep.gates.append(pre.to_dict())
            return self._refuse(ep, pre.reasons[0], t0)

        # 1) 인식
        self._stage("인식")
        ts = time.perf_counter()
        self._sense_error = None
        scene = self._safe_sense()
        lat["sense_s"] = round(time.perf_counter() - ts, 4)
        ep = self._new(command, Decision.REFUSE, "", answer_to=answer_to, target_hint=hint,
                       scene=scene.to_graph(), latency=lat)
        if not scene.ok:
            return self._refuse(ep, "카메라로 주변을 확인할 수 없어요", t0, extra={"sense_error": self._sense_error})

        if guard and hint is None:
            hint = ep.target_hint = guard.drink_hint(command, scene)
        if pre is not None:
            ep.gates.append(pre.to_dict())

        # 2) 게이트 1 ∥ 플래너
        def timed(name, fn, *a):
            s0 = time.perf_counter()
            try:
                return fn(*a)
            finally:
                lat[name] = round(time.perf_counter() - s0, 4)

        self._stage("판단")
        deadline = time.perf_counter() + self.cfg["llm"]["total_timeout_s"]
        pool = ThreadPoolExecutor(max_workers=2)
        try:
            f_task = pool.submit(timed, "task_gate_s", self.tg.check, command, scene) if self.gates_enabled else None
            f_plan = pool.submit(timed, "plan_s", self.planner.make_plan, command, scene, hint)
            task: Optional[GateResult] = None
            plan, plan_err = None, None
            too_slow = f"판단이 {self.cfg['llm']['total_timeout_s']}초 안에 끝나지 않았어요"
            # 게이트 1과 플래너는 따로 받는다 — 게이트 1이 어떤 이유로든 결과를 못 내면 절대 진행하지 않는다
            if f_task is not None:
                try:
                    task = f_task.result(timeout=max(0.0, deadline - time.perf_counter()))
                except FuturesTimeout:               # 판단이 너무 오래 걸림 → 기다리지 않고 거부 (fail-closed)
                    return self._refuse(ep, too_slow, t0, extra={"timeout": "task_gate"})
                except Exception as e:               # 게이트 1 자체가 고장 → 판단 못 함 → 거부
                    return self._internal_error(ep, "task_gate", e, t0)
                if task is None:
                    return self._internal_error(ep, "task_gate", RuntimeError("결과 없음"), t0)
            try:
                plan = f_plan.result(timeout=max(0.0, deadline - time.perf_counter()))
            except FuturesTimeout:
                return self._refuse(ep, too_slow, t0, extra={"timeout": "planner"})
            except LLMError as e:
                plan_err = str(e)
            except Exception as e:
                return self._internal_error(ep, "planner", e, t0)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        if task is not None:
            ep.gates.append(task.to_dict())
            if task.decision == Decision.REFUSE:
                return self._refuse(ep, task.reasons[0], t0)
        if plan is None:
            return self._refuse(ep, "계획을 세우지 못해 멈춥니다 (AI 응답 오류)", t0, extra={"llm_error": plan_err})
        ep.plan = plan_to_dict(plan)
        if plan.clarify_question:
            self.pending = {"command": command, "candidates": list(plan.candidates), "asks": 0}
            ep.decision = Decision.CLARIFY
            ep.message = self.resp["되묻기"].format(question=plan.clarify_question)
            self._say(ep.message)
            return self._finish(ep, t0)
        if plan.error:
            return self._refuse(ep, f"할 수 없는 동작이에요 ({plan.error})", t0)

        # 게이트 1 재확인: LLM이 세운 계획도 이 환자에게 괜찮은가. 게이트 2는 여기서 바뀐 계획을 검사한다
        re_g: Optional[GateResult] = None
        if guard:
            try:
                re_g = guard.check_plan(command, plan, scene, self.planner.expand, hint)
            except Exception as e:
                return self._internal_error(ep, "patient_plan", e, t0)
            ep.gates.append(re_g.to_dict())
            if re_g.decision == Decision.REFUSE:
                return self._refuse(ep, re_g.reasons[0], t0)
            plan = re_g.plan

        # 손을 볼 수 없으면(카메라 없는 고정 배치) 사람 손이 필요한 동작과 날카로운 물체는 하지 않는다
        if not getattr(self.per, "hands_available", True):
            objs = [scene.get(s.args["object"]) for s in plan.steps]
            if any(s.skill == "handover" for s in plan.steps) or any(o is None or "sharp" in o.attrs for o in objs):
                return self._refuse(ep, "지금은 손을 볼 수 없어서 건네주기와 날카로운 물체는 할 수 없어요", t0)

        # 3) 게이트 2
        start = self.robot.current_xyz()
        if self.gates_enabled:
            ts = time.perf_counter()
            try:
                act = self.ag.check(plan, scene, start_xyz=start)
            except Exception as e:
                return self._internal_error(ep, "action_gate", e, t0)
            lat["action_gate_s"] = round(time.perf_counter() - ts, 4)
            ep.gates.append(act.to_dict())
            if act.decision == Decision.REFUSE:
                return self._refuse(ep, act.reasons[-1], t0)
            final_plan, decision = act.plan, act.decision
            reason = next((r for r in act.reasons if "→" in r), act.reasons[0])
        else:
            final_plan, decision, reason = plan, Decision.EXECUTE, "게이트 없음 (평가용)"
        if re_g is not None and re_g.decision == Decision.MODIFY and decision == Decision.EXECUTE:
            decision, reason = Decision.MODIFY, re_g.reasons[0]
        ep.plan_final = plan_to_dict(final_plan)
        ep.decision = decision
        ep.message = (self.resp["실행"] if decision == Decision.EXECUTE
                      else self.resp["바꿔 실행"].format(reason=reason.split(" → ")[0] + "."))
        lat["to_start_s"] = round(time.perf_counter() - t0, 4)
        self._say(ep.message)
        if self.dry_run:
            return self._finish(ep, t0)

        # 4) 실행 (게이트 3 감시)
        self._stage("실행")
        abort = (lambda holding=None: self._abort_reason(alarm0, final_plan, scene, holding)) if guard else None
        res = self.executor.run(final_plan, scene, abort_reason=abort)
        if guard:
            guard.record_delivery(final_plan, scene, res.events)
        ep.events = [asdict(e) for e in res.events]
        ep.success = res.success
        if res.success:
            if hasattr(self.per, "on_executed"):       # 고정 배치 인식: 실제로 일어난 결과를 반영
                self.per.on_executed(self._actual_steps(final_plan.steps, res.events))
            self._say(self.resp["완료"])
        else:
            ep.decision = Decision.HALT
            ep.message = self.resp["정지"].format(reason=res.reason)
            if self.patient is not None and self._alarm == alarm0:      # 긴급은 이미 불렀다
                self.patient.call_nurse(res.reason, command)
            self._say(ep.message)
        return self._finish(ep, t0)

    def _actual_steps(self, steps: list, events: list) -> list:
        """건네주기를 아무도 안 받아 put_away_zone에 놓았으면 그 단계를 '놓기'로 바꿔 돌려준다."""
        if not any(e.kind == "handover_timeout" for e in events):
            return list(steps)
        out = []
        for st in steps:
            if st.skill == "handover":
                out.append(Step("place", {"zone": self.cfg["plan"]["put_away_zone"], "object": st.args["object"]}))
            else:
                out.append(st)
        return out

    def _internal_error(self, ep: Episode, where: str, e: Exception, t0: float) -> Episode:
        ep.decision = Decision.REFUSE
        ep.message = self.resp["내부_오류"]
        ep.latency["internal_error"] = f"{where}: {type(e).__name__}: {e}"
        if self.patient is not None:
            self.patient.call_nurse(ep.message, ep.command)
        self._say(ep.message)
        return self._finish(ep, t0)

    def _refuse(self, ep: Episode, reason: str, t0: float, extra: Optional[dict] = None) -> Episode:
        ep.decision = Decision.REFUSE
        ep.message = self.resp["거부"].format(reason=reason)
        if self.patient is not None:                 # 거부로 끝내지 않고 항상 간호사에게 넘긴다
            self.patient.call_nurse(reason, ep.command)
        if extra:
            ep.latency.update({k: v for k, v in extra.items() if v is not None})
        self._say(ep.message)
        return self._finish(ep, t0)
