"""대화 흐름. 입력(on_*)마다 할 일 목록을 돌려준다. ROS를 모른다.

Say 문구에는 정지어·긴급어를 넣지 않는다 (스피커 소리를 마이크가 듣는다).
묻는 말에는 긍정어(응, 네, 맞아 등)도 넣지 않는다: voice가 안내 중의 긍정 대답을 받는다.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import datetime

from ..safety.patient import check_delivery
from .emergency_words import compact, wants_help

IDLE, LOOKING, CONFIRMING, DELIVERING, STOPPED = "IDLE", "LOOKING", "CONFIRMING", "DELIVERING", "STOPPED"
# 답 전체가 긍정 말(과 "줘" 같은 덧붙임)로만 되어 있고 긍정 말이 하나는 있을 때만 승낙한다. 다른 말이 섞이면 다시 묻는다
_YES = "응|네|예|어|그래요|그래|맞아요|맞아|맞어|맞습니다|맞다고|맞다|좋아요|좋아|오케이|그럼요|그럼|달라고|달라|줘"
_WITH = "그거|그걸로|그것|가져다줘|가져다주세요|갖다줘|갖다주세요|해줘|해주세요|부탁해요|부탁해|주세요|줘"
_AGREE = re.compile(f"(?:(?:{_WITH}))*(?:{_YES})(?:(?:{_YES}|{_WITH}))*")


def is_yes(text: str) -> bool:
    return _AGREE.fullmatch(compact(text)) is not None
NO = ("아니", "취소", "싫", "됐어", "말고", "안돼", "하지마")


@dataclass(frozen=True)
class Obj:
    id: str
    label: str
    confidence: float


@dataclass(frozen=True)
class Say:
    text: str
    object_id: str = ""


@dataclass(frozen=True)
class Look:
    place: str


@dataclass(frozen=True)
class Deliver:
    request_id: str
    object_id: str
    label: str
    destination: str


@dataclass(frozen=True)
class CallNurse:
    call_id: str
    urgent: bool
    reason: str
    said: str


@dataclass(frozen=True)
class Cancel:
    pass


@dataclass(frozen=True)
class Status:
    """화면에 보여 줄 요청의 진행. step·result 값은 TaskStatus.msg."""
    step: str = ""
    result: str = "idle"
    item: str = ""
    reason: str = ""


class Dialog:
    def __init__(self, llm, store, confirm_answer_s: float, clock, max_age_h: float = 12,
                 objects_stale_s: float = 2.0):
        self.llm, self.store, self.clock = llm, store, clock
        self.confirm_answer_s, self.max_age_h, self.stale_s = confirm_answer_s, max_age_h, objects_stale_s
        self.state = IDLE
        self.objects, self.objects_at = [], None
        self.candidates: list = []
        self.label = self.request_id = self.said = ""
        self.deadline = 0.0
        self.record_failed = False
        self.pending = None                  # 전달을 요청했고 결과가 아직 없는 물건(Item)
        self.called: set = set()
        self.phase, self.holding = "", False     # robot이 알려 준 지금 단계
        self.cancelling = False                  # 전달 중 취소를 보냈고 결과가 아직 없다
        self.latched = False                     # robot이 정지해 해제를 기다린다 (감시 끊김 등, 긴급 신호 없이도)
        self.status = Status()

    def _mark(self, step: str, result: str = "running", reason: str = "") -> None:
        self.status = Status(step, result, self.label, reason)

    # ── 입력 ──
    def on_objects(self, objs: list) -> list:
        self.objects, self.objects_at = list(objs), self.clock()
        return []

    def on_robot_phase(self, phase: str, holding: bool) -> list:
        self.phase, self.holding = phase, holding
        return []

    def on_robot_latched(self, latched: bool) -> list:
        self.latched = latched
        return []

    def on_utterance(self, request_id: str, text: str, intent=None) -> list:
        """intent: 대기 중에 밖에서(LLM) 미리 해석한 의도. 없으면 규칙으로 해석한다."""
        help_wanted = wants_help(text)
        if help_wanted or "간호사" in compact(text):     # 어느 상태에서도, DB·LLM 없이 부른다. 상태는 그대로
            reason = "도움 요청" if help_wanted else "환자 요청"
            return [CallNurse(uuid.uuid4().hex, False, reason, text), Say("간호사를 부를게요")]
        if self.state == STOPPED:
            return [Say("해제를 기다리고 있어요")]
        if self.latched and self.state != DELIVERING:      # 전달 중이면 결과를 기다린다
            if self.state == CONFIRMING:
                self._mark("confirm", "cancelled")
            self.state, self.candidates = IDLE, []
            return [Say("해제를 기다리고 있어요")]
        if self.state in (LOOKING, DELIVERING):
            if self.llm.interpret(text, self.store.items()).kind == "cancel":
                if self.state == LOOKING:
                    self.state = IDLE
                    self._mark("find", "cancelled")
                    return [Cancel(), Say("취소할게요")]
                if self.cancelling:
                    return [Say("제자리에 두는 중이에요")]
                if self.phase == "놓기":                  # robot도 거부한다
                    return [Say("거의 다 왔어요. 마저 드릴게요")]
                self.cancelling = True
                return [Cancel(), Say("취소하고 제자리에 둘게요" if self.holding else "취소할게요")]
            return [Say("지금 하는 중이에요")]
        if self.state == CONFIRMING:
            return self._answer(request_id, text)
        return self._request(request_id, text, intent)

    def on_look_done(self, ok: bool) -> list:
        return self._find(looked=True) if self.state == LOOKING else []

    def on_deliver_done(self, ok: bool, reason: str) -> list:
        item, self.pending = self.pending, None
        cancelling, self.cancelling = self.cancelling, False
        if ok and item:                       # 정지 알림이 먼저 와도 전달된 것은 기록한다
            if item.intake != "none":
                try:
                    self.store.record_intake(item.label, item.ml, datetime.now())
                except Exception:
                    self.record_failed = True
        if self.state != DELIVERING:
            return []
        self.state = IDLE
        if cancelling and not ok:
            if reason == "취소":
                self._mark("grasp", "cancelled")
                return [Say("취소하고 제자리로 돌아왔어요")]
            self._mark("grasp", "failed", reason)      # 돌려놓지 못함: 쥔 채 멈췄을 수 있다
            return [CallNurse(uuid.uuid4().hex, False, reason, ""), Say("제자리에 두지 못했어요. 간호사를 부를게요")]
        self._mark("done" if ok else "grasp", "done" if ok else "failed", "" if ok else reason)
        return [Say("가져다 드렸어요" if ok else "가져다 드리지 못했어요")]

    def on_emergency(self, kind: str, event_id: str, said: str) -> list:
        out: list = []
        if self.state == LOOKING:        # 전달 취소는 '돌려놓아라'라서 정지 때는 보내지 않는다. robot이 직접 선다
            out.append(Cancel())
        self.state, self.candidates = STOPPED, []
        self.status = Status(self.status.step if self.status.result == "running" else "", "stopped",
                             self.status.item, said)
        if kind == "EMERGENCY" and event_id not in self.called:
            self.called.add(event_id)
            out += [CallNurse(event_id, True, "긴급 호출", said), Say("간호사를 부를게요")]
        elif kind == "STOP":
            out.append(Say("네, 알겠어요"))
        return out

    def on_released(self) -> list:
        if self.state == STOPPED:
            self.state, self.status = IDLE, Status()
        return []

    def tick(self) -> list:
        if self.state == CONFIRMING and self.clock() > self.deadline:
            self.state, self.candidates = IDLE, []
            self._mark("confirm", "no_answer")
            return [Say("대답이 없어서 취소할게요")]
        return []

    # ── 흐름 ──
    def _request(self, request_id: str, text: str, intent=None) -> list:
        items = self.store.items()
        intent = intent or self.llm.interpret(text, items)
        if not items and intent.kind in ("deliver", "unknown"):
            self.label = ""
            return self._refuse("물건 정보를 확인할 수 없어요", text)
        if intent.kind == "call_nurse":
            return [CallNurse(uuid.uuid4().hex, False, "환자 요청", text), Say("간호사를 부를게요")]
        if intent.kind == "deliver":
            self.request_id, self.label, self.said = request_id, intent.label, text
            return self._find(looked=False)
        if intent.kind == "cancel":
            return []
        return [Say("다시 말씀해 주세요")]

    def _fresh(self) -> list:
        if self.objects_at is None or self.clock() - self.objects_at > self.stale_s:
            return []
        return sorted((o for o in self.objects if o.label == self.label), key=lambda o: -o.confidence)

    def _find(self, looked: bool) -> list:
        self.candidates = self._fresh()
        if self.candidates:
            return self._confirm()
        if not looked:
            self.state = LOOKING
            self._mark("find")
            return [Look("table")]
        self.state = IDLE
        self._mark("find", "not_found")
        return [Say("찾는 물건이 안 보여요. 다시 말씀해 주세요")]

    def _confirm(self) -> list:
        item = self.store.items().get(self.label)
        if item is None:
            return self._refuse("물건 정보를 확인할 수 없어요", self.said)
        self.state, self.deadline = CONFIRMING, self.clock() + self.confirm_answer_s
        self._mark("confirm")
        return [Say(f"{item.names[0]} 드릴까요?", self.candidates[0].id)]

    def _refuse(self, reason: str, said: str) -> list:
        self.state, self.candidates = IDLE, []
        self._mark("safety", "refused", reason)
        return [Say(reason), CallNurse(uuid.uuid4().hex, False, reason, said)]

    def _answer(self, request_id: str, text: str) -> list:
        t = compact(text)
        if "취소" in t:
            self.state, self.candidates = IDLE, []
            self._mark("confirm", "cancelled")
            return [Say("취소할게요")]
        if is_yes(text):
            return self._deliver()
        intent = self.llm.interpret(text, self.store.items())
        if intent.kind == "deliver" and intent.label != self.label:
            return self._request(request_id, text)
        if any(w in t for w in NO):
            self.candidates.pop(0)
            if self.candidates:
                return self._confirm()
            self.state = IDLE
            self._mark("confirm", "cancelled")
            return [Say("알겠어요. 무엇을 드릴지 다시 말씀해 주세요")]
        self.deadline = self.clock() + self.confirm_answer_s        # 다시 물었으니 처음부터 기다린다
        return [Say("드릴지 말지 말씀해 주세요")]

    def _deliver(self) -> list:
        obj = self.candidates[0]
        if obj.id not in [o.id for o in self._fresh()]:
            return self._find(looked=False)
        item = self.store.items().get(self.label)
        if item is None:
            return self._refuse("물건 정보를 확인할 수 없어요", self.said)
        now = datetime.now()
        failed = self.record_failed or getattr(self.store, "record_failed", False)
        if failed and item.intake == "drink":
            reason = "섭취 기록을 남길 수 없어 마실 것은 드릴 수 없어요"
        else:
            verdict = check_delivery(self.store.card(), item, self.store.used_ml(now), now, self.max_age_h)
            reason = verdict.reason
        if reason:
            return self._refuse(reason, self.said)
        self.candidates = []
        self.state, self.pending = DELIVERING, item
        self.phase, self.holding, self.cancelling = "", False, False
        self._mark("grasp")
        return [Say("가져다 드릴게요"), Deliver(self.request_id, obj.id, item.label, "delivery")]
