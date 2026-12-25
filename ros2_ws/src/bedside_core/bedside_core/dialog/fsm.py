"""대화 흐름. 입력(on_*)마다 할 일 목록을 돌려준다. ROS를 모른다.

Say 문구에는 정지어·긴급어를 넣지 않는다 (스피커 소리를 마이크가 듣는다).
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime

from ..korean import josa
from ..llm.fake import Intent
from ..safety.patient import check_delivery
from .commands import NO, asked_item, wants_undo
from .emergency_words import classify, compact, wants_help
from .gaze_pick import GazeHistory
from .gaze_ray import RayHistory, rank

IDLE, LOOKING, CONFIRMING, DELIVERING, STOPPED = "IDLE", "LOOKING", "CONFIRMING", "DELIVERING", "STOPPED"
CHOOSING = "CHOOSING"            # "물통, 주스 중에 어느 것을 드릴까요?"의 답을 기다림
ORIGIN = "origin"                # Deliver.destination: 되돌리기 (common.yaml fetch_link.origin)
CLOSER = "closer"                # Deliver.destination: 건네지 않고 환자 쪽으로 옮기기 (common.yaml fetch_link.closer)
ASK_NAME = "어느 것인지 이름을 말씀해 주세요"
MAX_NO = 2                       # "아니"를 이만큼 들으면 다음 후보를 대지 않고 이름을 묻는다
# 답 전체가 이 가운데 하나일 때만 승낙한다
YES = {"응", "네", "예", "어", "그래", "맞아", "맞아요", "응맞아", "네맞아요", "맞습니다", "좋아", "응줘", "네주세요"}


@dataclass(frozen=True)
class Obj:
    id: str
    label: str
    confidence: float
    at: tuple = ()              # 로봇 좌표의 자리. 시선 직선과 견줄 때만 쓴다


@dataclass(frozen=True)
class Say:
    text: str
    object_id: str = ""


@dataclass(frozen=True)
class Look:
    place: str
    ray: tuple = ()             # 있으면 자리 대신 (눈 자리, 방향)이 닿는 곳을 본다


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


class Dialog:
    def __init__(self, llm, store, confirm_answer_s: float, clock, max_age_h: float = 12,
                 objects_stale_s: float = 2.0, gaze: dict | None = None,
                 ray: dict | None = None, look_wait_s: float = 3.0, movable=(), search=()):
        self.llm, self.store, self.clock = llm, store, clock
        self.confirm_answer_s, self.max_age_h, self.stale_s = confirm_answer_s, max_age_h, objects_stale_s
        self.state = IDLE
        self.objects, self.objects_at = [], None
        self.candidates: list = []
        self.label = self.request_id = self.said = ""
        self.wanted: list = []               # 찾는 물건의 label (물어볼 순서대로). "저거"면 여럿일 수 있다
        self.options: tuple = ()
        self.said_no = 0
        self.gaze = GazeHistory(**gaze) if gaze else None
        self.rays = RayHistory(**gaze, same=ray["same"]) if gaze and ray else None
        self.ray_cfg, self.ray = ray, None   # ray: "저거"라고 할 때 보던 곳. 이름으로 찾는 중이면 None
        self.look_wait_s, self.look_until = look_wait_s, None    # 카메라를 돌린 뒤 새로 본 것이 올 때까지 기다린다
        self.movable, self.where = tuple(movable), "delivery"      # movable: 가까이 옮길 수 있는 물건
        self.search = tuple(search)          # 홈의 화면에 없어도 로봇이 좌우를 돌아보고 찾을 수 있는 물건
        self.deadline = 0.0
        self.record_failed = self.cancelled = False
        self.pending = None                  # 전달을 요청했고 결과가 아직 없는 물건(Item)
        self.undoable = ("", "")             # 로봇이 되돌릴 수 있는 마지막 일의 (id, 물건 이름)
        self.undoing = None                  # 되돌릴지 물어보는 중이거나 되돌리는 중인 일
        self.called: set = set()

    # ── 입력 ──
    def on_objects(self, objs: list) -> list:
        self.objects, self.objects_at = list(objs), self.clock()
        return self._find(looked=False) if self.state == LOOKING and self.look_until is not None and self._fresh() else []

    def on_gaze(self, label: str) -> list:
        """지금 보고 있는 물건 (없으면 빈 값)."""
        if self.gaze:
            self.gaze.add(label, self.clock())
        return []

    def on_ray(self, origin, direction) -> list:
        """지금 시선의 (눈 자리, 방향), 로봇 좌표."""
        if self.rays:
            self.rays.add(origin, direction, self.clock())
        return []

    def on_undoable(self, i: str, name: str) -> list:
        self.undoable = (i, name)
        return []

    def on_utterance(self, request_id: str, text: str, intent=None) -> list:
        """intent: 대기 중에 밖에서(LLM) 미리 해석한 의도. 없으면 규칙으로 해석한다."""
        help_wanted = wants_help(text)
        if help_wanted or "간호사" in compact(text):     # 어느 상태에서도, DB·LLM 없이 부른다. 상태는 그대로
            reason = "도움 요청" if help_wanted else "환자 요청"
            return [CallNurse(uuid.uuid4().hex, False, reason, text), Say("간호사를 부를게요")]
        if self.state == STOPPED:
            return [Say("해제를 기다리고 있어요")]
        if self.state in (LOOKING, DELIVERING):
            if self.llm.interpret(text, self.store.items()).kind == "cancel":
                if self.state == LOOKING:
                    self.state = IDLE
                self.cancelled = True
                return [Cancel(), Say("취소할게요")]
            return [Say("지금 하는 중이에요")]
        if self.state == CONFIRMING:
            return (self._answer_undo if self.undoing else self._answer)(request_id, text)
        if self.state == CHOOSING:
            return self._chosen(request_id, text)
        return self._request(request_id, text, intent)

    def on_look_done(self, ok: bool) -> list:
        """팔이 멈춘 뒤에야 카메라가 물건을 다시 찾으므로 look_wait_s까지 기다린다."""
        if self.state != LOOKING:
            return []
        if self._fresh() or not ok:
            return self._find(looked=True)
        self.look_until = self.clock() + self.look_wait_s
        return []

    def on_deliver_done(self, ok: bool, reason: str, handed: bool = False) -> list:
        """handed: 끝까지 되지는 않았지만 물건은 환자에게 갔다."""
        item, self.pending = self.pending, None
        if (ok or handed) and item:           # 정지 알림이 먼저 와도 전달된 것은 기록한다
            if item.intake != "none":
                try:
                    self.store.record_intake(item.label, item.ml, datetime.now())
                except Exception:
                    self.record_failed = True
        if self.state != DELIVERING:
            return []
        if self.undoing:
            return self._undone(ok, reason)
        self.state = IDLE
        if ok:
            return [Say("가까이 옮겨 두었어요" if self.where == CLOSER else "가져다 드렸어요")]
        if self.cancelled:
            return [Say("네, 취소했어요")]
        if handed:
            return [Say("가져다 드렸어요. 로봇을 봐 달라고 간호사를 부를게요"), CallNurse(uuid.uuid4().hex, False, f"건넨 뒤 로봇 문제: {reason}", self.said)]
        return [Say(("가까이 옮기지" if self.where == CLOSER else "가져다 드리지") + " 못했어요. 간호사를 부를게요"), CallNurse(uuid.uuid4().hex, False, f"전달 실패: {reason}", self.said)]

    def on_emergency(self, kind: str, event_id: str, said: str) -> list:
        out: list = []
        if self.state in (LOOKING, DELIVERING):
            out.append(Cancel())
        self.state, self.candidates, self.undoing = STOPPED, [], None
        if kind == "EMERGENCY" and event_id not in self.called:
            self.called.add(event_id)
            out += [CallNurse(event_id, True, "긴급 호출", said), Say("간호사를 부를게요")]
        elif kind == "STOP":
            out.append(Say("네, 알겠어요"))
        return out

    def on_released(self) -> list:
        if self.state == STOPPED:
            self.state = IDLE
        return []

    def tick(self) -> list:
        if self.state in (CONFIRMING, CHOOSING) and self.clock() > self.deadline:
            self.state, self.candidates, self.undoing = IDLE, [], None
            return [Say("대답이 없어서 취소할게요")]
        if self.state == LOOKING and self.look_until is not None and self.clock() > self.look_until:
            return self._find(looked=True)
        return []

    # ── 흐름 ──
    def _request(self, request_id: str, text: str, intent=None) -> list:
        items = self.store.items()
        intent = intent or self.llm.interpret(text, items)
        if intent.kind == "unknown" and asked_item(text, items):         # LLM이 끊겨도 "물통 줘"는 알아듣는다
            intent = Intent("deliver", asked_item(text, items))
        if not items and intent.kind in ("deliver", "closer", "choose", "that", "unknown"):
            return self._refuse("물건 정보를 확인할 수 없어요", text)
        if intent.kind == "call_nurse":
            return [CallNurse(uuid.uuid4().hex, False, "환자 요청", text), Say("간호사를 부를게요")]
        if intent.kind == "deliver":
            return self._seek(request_id, text, [intent.label])
        if intent.kind == "closer":
            if intent.label not in self.movable:
                return [Say(f"{josa(items[intent.label].names[0], '은는')} 옮겨 드릴 수 없어요")]
            return self._seek(request_id, text, [intent.label], where=CLOSER)
        if intent.kind == "that":
            seen = [n for n in (self.gaze.rank(self.clock()) if self.gaze else []) if n in items]
            ray = self.rays.pick(self.clock()) if self.rays and not seen else None
            return self._seek(request_id, text, seen, ray) if seen or ray else [Say(ASK_NAME)]
        if intent.kind == "choose":
            self.state, self.options, self.deadline = CHOOSING, intent.options, self.clock() + self.confirm_answer_s
            return [Say(self._which(items))]
        if intent.kind == "undo":
            return self._ask_undo(request_id, text)
        if intent.kind == "cancel":
            return []
        return [Say("다시 말씀해 주세요")]

    def _ask_undo(self, request_id: str, text: str) -> list:
        if not self.undoable[0]:
            return [Say("되돌릴 것이 없어요")]
        self.request_id, self.said, self.undoing = request_id, text, self.undoable
        self.state, self.deadline = CONFIRMING, self.clock() + self.confirm_answer_s
        return [Say(f"{josa(self.undoing[1], '을를')} 원래 자리에 돌려놓을까요?")]

    def _answer_undo(self, request_id: str, text: str) -> list:
        t, (i, name) = compact(text), self.undoing
        if t in YES or wants_undo(text):
            self.state, self.pending, self.cancelled = DELIVERING, None, False
            return [Say("돌려놓을게요"), Deliver(self.request_id, i, name, ORIGIN)]
        self.undoing = None
        if "취소" in t or any(w in t for w in NO):
            self.state = IDLE
            return [Say("알겠어요. 그대로 둘게요")]
        self.state = IDLE                                       # 다른 말이면 새 요청으로 본다
        return self._request(request_id, text)

    def _undone(self, ok: bool, reason: str) -> list:
        self.undoing, self.state = None, IDLE
        if ok:
            return [Say("제자리에 돌려놓았어요")]
        if self.cancelled:
            return [Say("네, 취소했어요")]
        why = reason if reason and reason != "거부됨" and not classify(reason) else "지금은 돌려놓을 수 없어요"      # 스피커로 나갈 말이라 정지어가 든 이유는 말하지 않는다
        if "직원" in reason:                                       # 로봇이 사람을 불러 달라고 한 것만. 출발하지 않은 것은 이유만 말한다
            return [Say("돌려놓지 못했어요. 간호사를 부를게요"), CallNurse(uuid.uuid4().hex, False, f"되돌리기 실패: {reason}", self.said)]
        return [Say(why)]

    def _seek(self, request_id: str, text: str, labels: list, ray=None, where: str = "delivery") -> list:
        self.request_id, self.said, self.wanted, self.said_no, self.ray, self.where = request_id, text, labels, 0, ray, where
        return self._find(looked=False)

    def _which(self, items: dict) -> str:
        return ", ".join(items[o].names[0] for o in self.options if o in items) + " 중에 어느 것을 드릴까요?"

    def _chosen(self, request_id: str, text: str) -> list:
        items, t = self.store.items(), compact(text)
        named = [o for o in self.options if o in items and any(compact(n) in t for n in items[o].names)]
        if len(named) == 1 and not any(w in t for w in NO):
            return self._seek(request_id, text, named)
        if any(w in t for w in NO):
            self.state = IDLE
            return [Say("취소할게요")]
        if t in YES or len(named) > 1 or not self.options:
            return [Say(self._which(items))]
        self.state = IDLE                                       # 다른 말이면 새 요청으로 본다
        return self._request(request_id, text)

    def _fresh(self) -> list:
        if self.objects_at is None or self.clock() - self.objects_at > self.stale_s:
            return []
        if self.ray:
            near, items = {o.id: o for o in self.objects if o.at}, self.store.items()
            ids = rank(self.ray, [(o.id, o.at) for o in near.values() if o.label in items], self.ray_cfg["limit"], self.ray_cfg["next"])
            return [near[i] for i in ids]
        return sorted((o for o in self.objects if o.label in self.wanted), key=lambda o: (self.wanted.index(o.label), -o.confidence))

    def _find(self, looked: bool) -> list:
        self.candidates, self.look_until = self._fresh(), None
        if self.candidates:
            return self._confirm()
        if not looked:
            self.state = LOOKING
            return [Look("table", self.ray or ())]
        self.state = IDLE
        if self.ray:
            return [Say(ASK_NAME)]
        return self._offer_search() or [Say("찾는 물건이 안 보여요. 다시 말씀해 주세요")]

    def _offer_search(self) -> list:
        """이름을 말한 물건이 화면에 없거나 끝에 걸려 있다. 로봇이 돌아볼 수 있는 것이면 묻고, 승낙하면 object_id를 비워 맡긴다. 카메라가 끊겼으면 묻지 않는다."""
        item = self.store.items().get(self.wanted[0]) if len(self.wanted) == 1 and self.wanted[0] in self.search else None
        if item is None or self.where != "delivery" or self.objects_at is None or self.clock() - self.objects_at > self.stale_s:
            return []
        self.candidates, self.label = [Obj("", item.label, 0.0)], item.label
        self.state, self.deadline = CONFIRMING, self.clock() + self.confirm_answer_s
        return [Say(f"{josa(item.names[0], '이가')} 여기서는 안 보여요. 옆을 둘러보고 가져다 드릴까요?")]

    def _confirm(self) -> list:
        self.label = self.candidates[0].label
        item = self.store.items().get(self.label)
        if item is None:
            return self._refuse("물건 정보를 확인할 수 없어요", self.said)
        self.state, self.deadline = CONFIRMING, self.clock() + self.confirm_answer_s
        name = item.names[0]
        return [Say(f"{josa(name, '을를')} 가까이 옮겨 드릴까요?" if self.where == CLOSER else f"{name} 맞나요?", self.candidates[0].id)]

    def _refuse(self, reason: str, said: str) -> list:
        self.state, self.candidates = IDLE, []
        return [Say(reason), CallNurse(uuid.uuid4().hex, False, reason, said)]

    def _answer(self, request_id: str, text: str) -> list:
        t = compact(text)
        if "취소" in t:
            self.state, self.candidates = IDLE, []
            return [Say("취소할게요")]
        if t in YES:
            return self._deliver()
        intent = self.llm.interpret(text, self.store.items())
        if intent.kind in ("deliver", "closer") and (intent.label, intent.kind == "closer") != (self.label, self.where == CLOSER):
            return self._request(request_id, text)
        if any(w in t for w in NO):
            if not self.candidates.pop(0).id:                    # 둘러볼지 물은 것
                self.state = IDLE
                return [Say("취소할게요")]
            self.said_no += 1
            if self.candidates and self.said_no < MAX_NO:
                return self._confirm()
            self.state, self.candidates = IDLE, []
            return [Say(f"알겠어요. {ASK_NAME}")]
        return [Say("응, 아니로 대답해 주세요")]

    def _deliver(self) -> list:
        obj, seen = self.candidates[0], self._fresh()
        if not obj.id and seen:                                  # 묻는 사이에 보였다
            obj = seen[0]
        if obj.id not in [o.id for o in seen] and obj.id:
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
        self.state, self.pending, self.cancelled = DELIVERING, item, False
        return [Say("가까이 옮길게요" if self.where == CLOSER else "가져다 드릴게요"), Deliver(self.request_id, obj.id, item.label, self.where)]
