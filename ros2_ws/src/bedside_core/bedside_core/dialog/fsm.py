"""대화 흐름. 입력(on_*)마다 할 일 목록을 돌려준다. ROS를 모른다.

Say 문구에는 정지어·긴급어를 넣지 않는다 (스피커 소리를 마이크가 듣는다).
묻는 말에는 긍정어(응, 네, 맞아 등)도 넣지 않는다: voice가 안내 중의 긍정 대답을 받는다.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import datetime

from ..korean import josa
from ..llm.fake import Intent
from ..safety import command
from ..memory.tables import look_for, match, say_table, say_time, time_of
from ..safety.patient import check_delivery
from ..safety.path import PHASES
from .commands import NO, asked_item, wants_table, wants_undo
from .emergency_words import calls_nurse, classify, compact, wants_help
from .gaze_pick import GazeHistory
from .gaze_ray import RayHistory, rank

IDLE, LOOKING, CONFIRMING, DELIVERING, STOPPED = "IDLE", "LOOKING", "CONFIRMING", "DELIVERING", "STOPPED"
CHOOSING = "CHOOSING"            # "물통, 주스 중에 어느 것을 드릴까요?"의 답을 기다림
ORIGIN = "origin"                # Deliver.destination: 되돌리기 (common.yaml fetch_link.origin)
CLOSER = "closer"                # Deliver.destination: 건네지 않고 환자 쪽으로 옮기기 (common.yaml fetch_link.closer)
SAVE, RESTORE = "save", "restore"      # Deliver.destination: 테이블 저장, 저장한 테이블대로 (common.yaml fetch_link)
TABLES_ASKED = 3                 # 맞는 저장이 여럿이면 이만큼만 불러 준다
ORDER = (("첫번째", "첫째", "처음"), ("두번째", "둘째"), ("세번째", "셋째"))
ASK_NAME = "어느 것인지 이름을 말씀해 주세요"
POINT = "화면에서 보고 고르거나 이름을 말씀해 주세요"
POINT_OFF = "화면을 보고 이름을 말씀해 주세요"       # 시선을 끈 때
MAX_NO = 2                       # "아니"를 이만큼 들으면 다음 후보를 대지 않고 이름을 묻는다
WAITING, RETURNING = "받기 기다림", "돌아오기"      # robot이 알리는 단계 (common.yaml fetch_link.phases)
FULL = ("다먹었", "잘먹었", "배불러", "배부르", "안먹", "치워")      # 먹여 주는 중에 끝내 달라는 말. "그만"은 정지어라 여기 오지 않는다
AGAIN = "다시 말씀해 주세요"
MAX_AGAIN = 2                    # AGAIN은 잇달아 이만큼만 말하고 그친다. 말할 때마다 호출어 없이 듣는 시간이 열려, 옆 대화에 끝없이 되물었다 (2026-12-26, 사용자 요청)
STAYED = "그 자리에 섬"             # 취소했는데 돌려놓지 못하는 팔(로봇 서버)의 전달 결과
NOT_SEEN, NO_PATH = ("안 보여요",), ("길이 없", "길이 막", "가는 길에", "닿지 않", "관절이", "너무 가까워")
KEEP_OUT = ("직원", "사람", "머리", "얼굴", "손이", "홈까지", "건네")      # 이 말이 든 이유는 사람이 봐야 하거나 다시 해도 같다
# 답 전체가 긍정 말(과 "줘" 같은 덧붙임)로만 되어 있고 긍정 말이 하나는 있을 때만 승낙한다. 다른 말이 섞이면 다시 묻는다
_YES = "응|네|예|어|그래요|그래|맞아요|맞아|맞어|맞습니다|맞다고|맞다|좋아요|좋아|오케이|그럼요|그럼|달라고|달라|줘"
_WITH = "갖다|가져다|그거|그걸로|그것|가져다줘|가져다주세요|갖다줘|갖다주세요|해줘|해주세요|부탁해요|부탁해|주세요|줘"
_AGREE = re.compile(f"(?:(?:{_WITH}))*(?:{_YES})(?:(?:{_YES}|{_WITH}))*")


def trouble_code(reason: str) -> str:
    """출발하지 못한 이유 가운데 다시 하거나 다른 물건을 물어볼 만한 것. 나머지(멈춤, 사람 감시, 환자 상태, 모르는 것)는 ""."""
    if any(w in reason for w in KEEP_OUT) or classify(reason):
        return ""
    return "not_seen" if any(w in reason for w in NOT_SEEN) else "no_path" if any(w in reason for w in NO_PATH) else ""


def is_yes(text: str) -> bool:
    return _AGREE.fullmatch(compact(text)) is not None


def agrees(text: str, names) -> bool:
    """"컵 드릴까요?"에 "컵 갖다 달라고"처럼 물은 물건의 이름을 붙여 한 승낙."""
    named = "|".join(sorted((re.escape(compact(n)) for n in names if compact(n)), key=len, reverse=True))
    found = re.match(f"(?:{named})(?:을|를|좀)?", compact(text)) if named else None
    return is_yes(text) or found is not None and is_yes(compact(text)[found.end():])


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


@dataclass(frozen=True)
class Status:
    """화면에 보여 줄 요청의 진행. step·result 값은 TaskStatus.msg."""
    step: str = ""
    result: str = "idle"
    item: str = ""
    reason: str = ""


class Dialog:
    def __init__(self, llm, store, confirm_answer_s: float, clock, max_age_h: float = 12,
                 objects_stale_s: float = 2.0, gaze: dict | None = None,
                 ray: dict | None = None, look_wait_s: float = 3.0, movable=(), search=(), desk: dict | None = None, direct=(), at_once: bool = False,
                 fixed=(), today=datetime.now, screen: dict | None = None):
        self.screen = screen                 # common.yaml command_screen. 없으면 명령 검문을 하지 않는다 (시험용)
        self.today = today                   # 지금 날짜와 시각 ("어제 저녁"을 풀 때)
        self.llm, self.store, self.clock = llm, store, clock
        self.confirm_answer_s, self.max_age_h, self.stale_s = confirm_answer_s, max_age_h, objects_stale_s
        self.state = IDLE
        self.objects, self.objects_at = [], None
        self.candidates: list = []
        self.label = self.request_id = self.said = ""
        self.wanted: list = []               # 찾는 물건의 label (물어볼 순서대로). "저거"면 여럿일 수 있다
        self.options: tuple = ()
        self.said_no = 0
        self.gaze_on = True                  # 화면의 시선 켬/끔
        self.again, self.again_at = 0, float("-inf")      # 잇달아 못 알아들은 횟수, 마지막 시각
        self.gaze = GazeHistory(**gaze) if gaze else None
        self.rays = RayHistory(**gaze, same=ray["same"]) if gaze and ray else None
        self.ray_cfg, self.ray = ray, None   # ray: "저거"라고 할 때 보던 곳. 이름으로 찾는 중이면 None
        self.look_wait_s, self.look_until = look_wait_s, None    # 카메라를 돌린 뒤 새로 본 것이 올 때까지 기다린다
        self.movable, self.where = tuple(movable), "delivery"      # movable: 가까이 옮길 수 있는 물건
        self.search = tuple(search)          # 홈의 화면에 없어도 로봇이 좌우를 돌아보고 찾을 수 있는 물건
        self.fixed = tuple(fixed)            # 정해진 자리에 있어 카메라로 찾지 않는 물건 (먹여주기의 과자)
        self.clearing = False                # 다 드셨다고 해서 로봇이 물러나는 중
        self.direct, self.at_once = tuple(direct), at_once       # direct: 로봇 서버가 출발 전에 스스로 찾는 물건 (휴지: VLA). 화면에 없어도 묻고 맡긴다. at_once: 묻지도 않는다
        self.desk_cfg, self.desk, self.desk_at = desk, {}, None      # desk: {present, absent} (common.yaml desk_camera). 없으면 쓰지 않는다
        self.deadline = 0.0
        self.record_failed = False
        self.cancelling = False              # 전달 중 취소를 보냈고 결과가 아직 없다
        self.returning = False               # 취소를 받은 팔이 경로 단계(가짜 팔)였다. 로봇 서버의 팔은 되돌리지 못한다
        self.phase, self.holding = "", False     # robot이 알려 준 지금 단계
        self.latched = False                     # robot이 정지해 해제를 기다린다 (감시 끊김 등, 긴급 신호 없이도)
        self.status = Status()
        self.pending = None                  # 전달을 요청했고 결과가 아직 없는 물건(Item)
        self.undoable = ("", "")             # 로봇이 되돌릴 수 있는 마지막 일의 (id, 물건 이름)
        self.undoing = None                  # 되돌릴지 물어보는 중이거나 되돌리는 중인 일
        self.tables: list = []               # 저장한 테이블들 (memory/tables.py brief). robot이 알려 준다
        self.tabling = None                  # 테이블 일: 물어보는 중이면 후보들, 저장하거나 되돌리는 중이면 "save" / "restore"
        self.called: set = set()
        self.trouble = None                  # 출발하지 못한 요청의 (한 말, label, 이유 코드). manager가 LLM에 다음 제안을 물을 때 쓴다
        self.advised = False                 # 지금 요청이 그 제안에서 나왔다. 제안은 요청마다 한 번만

    def _mark(self, step: str, result: str = "running", reason: str = "") -> None:
        self.status = Status(step, result, self.label, reason)

    # ── 입력 ──
    def on_objects(self, objs: list) -> list:
        self.objects, self.objects_at = list(objs), self.clock()
        return self._find(looked=False) if self.state == LOOKING and self.look_until is not None and self._fresh() else []

    def on_desk(self, ratios: dict) -> list:
        """책상 카메라. label → 최근 장 중 본 비율."""
        self.desk, self.desk_at = dict(ratios), self.clock()
        return []

    def on_robot_phase(self, phase: str, holding: bool) -> list:
        came, self.phase, self.holding = phase != self.phase and phase == WAITING, phase, holding
        return [Say("앞으로 와서 드세요. 다 드시면 말씀해 주세요")] if came and self._feeding() else []

    def _feeding(self) -> bool:
        return self.state == DELIVERING and self.pending is not None and self.pending.intake == "food"

    def on_gaze_enabled(self, on: bool) -> list:
        """화면의 시선 켬/끔. 끄면 모아 둔 시선을 버린다 (다시 켠 뒤 예전 것으로 고르지 않게). 진행 중인 요청은 그대로."""
        self.gaze_on = bool(on)
        if not on:
            for history in (self.gaze, self.rays):
                if history:
                    history.seen.clear()
        return []

    def on_gaze(self, label: str) -> list:
        """지금 보고 있는 물건 (없으면 빈 값)."""
        if self.gaze and self.gaze_on:
            self.gaze.add(label, self.clock())
        return []

    def on_ray(self, origin, direction) -> list:
        """지금 시선의 (눈 자리, 방향), 로봇 좌표."""
        if self.rays and self.gaze_on:
            self.rays.add(origin, direction, self.clock())
        return []

    def on_undoable(self, i: str, name: str) -> list:
        self.undoable = (i, name)
        return []

    def on_tables(self, tables: list) -> list:
        self.tables = list(tables)
        return []

    def on_robot_latched(self, latched: bool) -> list:
        self.latched = latched
        return []

    def on_utterance(self, request_id: str, text: str, intent=None) -> list:
        """intent: 대기 중에 밖에서(LLM) 미리 해석한 의도. 없으면 규칙으로 해석한다."""
        self.trouble = None
        help_wanted = wants_help(text)
        if help_wanted or "간호사" in compact(text) or calls_nurse(text):     # 어느 상태에서도, DB·LLM 없이 부른다. 상태는 그대로
            reason = "도움 요청" if help_wanted else "환자 요청"
            return [CallNurse(uuid.uuid4().hex, False, reason, text), Say("간호사를 부를게요")]
        if self.state == STOPPED:
            return [Say("해제를 기다리고 있어요")]
        if self.latched and self.state != DELIVERING:      # 전달 중이면 결과를 기다린다
            if self.state == CONFIRMING:
                self._mark("confirm", "cancelled")
            self._close_choice()
            self.state, self.candidates, self.undoing, self.tabling = IDLE, [], None, None
            return [Say("해제를 기다리고 있어요")]
        if self._feeding() and self.phase in (WAITING, RETURNING):
            if self.clearing or self.phase == RETURNING:
                return [Say("치우는 중이에요")]
            if is_yes(text) or any(w in compact(text) for w in (*FULL, *NO)):
                self.clearing = True                      # robot은 이 취소를 멈춤이 아니라 "다 드셨다"로 받는다
                return [Cancel(), Say("제자리에 치울게요")]
            return [Say("다 드시면 말씀해 주세요")]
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
                self.returning = self.phase in PHASES             # 로봇 서버의 전달은 되돌리지 못하고 그 자리에 선다
                back = self.holding and self.returning
                return [Cancel(), Say("취소하고 제자리에 둘게요" if back else "취소할게요")]
            return [Say("지금 하는 중이에요")]
        harm = self._screen(text, intent)        # 규칙 점수. LLM 점수는 _request에서도 본다
        if harm:
            return self._refuse_harm(harm)
        if self.state == CONFIRMING:
            return (self._answer_table if self.tabling else self._answer_undo if self.undoing else self._answer)(request_id, text)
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
        if self.tabling:
            return self._tabled(ok, reason)
        if self.undoing:
            return self._undone(ok, reason)
        cancelling, self.cancelling = self.cancelling, False
        self.state = IDLE
        if ok and item and item.intake == "food":
            self._mark("done", "done")
            return [Say(f"{josa(item.names[0], '을를')} 제자리에 두었어요")]
        if ok:
            self._mark("done", "done")
            return [Say("가까이 옮겨 두었어요" if self.where == CLOSER else "가져다 드렸어요")]
        if cancelling and not handed:
            if reason in ("취소", "거부됨"):
                self._mark("grasp", "cancelled")
                return [Say("취소하고 제자리로 돌아왔어요" if reason == "취소" and self.returning else "네, 취소했어요")]
            if reason == STAYED:
                self._mark("grasp", "cancelled")
                if not self.holding:
                    return [Say("네, 취소했어요")]
                return self._stayed_with_it()
            self._mark("grasp", "failed", reason)      # 돌려놓지 못함: 쥔 채 멈췄을 수 있다
            return [CallNurse(uuid.uuid4().hex, False, reason, ""), Say("제자리에 두지 못했어요. 간호사를 부를게요")]
        if handed:
            self._mark("done", "done")
            return [Say("가져다 드렸어요. 로봇을 봐 달라고 간호사를 부를게요"), CallNurse(uuid.uuid4().hex, False, f"건넨 뒤 로봇 문제: {reason}", self.said)]
        self._mark("grasp", "failed", reason)
        if item and item.intake != "food" and self.where == "delivery" and not self.advised and trouble_code(reason):
            self.trouble = (self.said, item.label, trouble_code(reason))
        if item and item.intake == "food" and reason and reason != "거부됨" and not classify(reason):       # 자리를 옮기거나 고개를 들면 되는 일이 많아 이유를 말해 준다
            return [Say(f"{reason}. 간호사를 부를게요"), CallNurse(uuid.uuid4().hex, False, f"먹여주기 실패: {reason}", self.said)]
        return [Say(("가까이 옮기지" if self.where == CLOSER else "가져다 드리지") + " 못했어요. 간호사를 부를게요"), CallNurse(uuid.uuid4().hex, False, f"전달 실패: {reason}", self.said)]

    def _stayed_with_it(self) -> list:
        return [Say("취소했어요. 로봇을 봐 달라고 간호사를 부를게요"), CallNurse(uuid.uuid4().hex, False, "취소: 로봇이 물건을 쥔 채 섰어요", self.said)]

    def on_advice(self, action: str, label: str) -> list:
        """출발하지 못한 뒤 LLM의 제안: retry(다시) | other(다른 물건). 지금 화면에 보일 때만 묻고, 승낙하면 처음부터 모두 다시 검사한다."""
        trouble, self.trouble = self.trouble, None
        if not trouble or self.state != IDLE or self.latched or action not in ("retry", "other") or label not in self.store.items():
            return []
        if (label == trouble[1]) != (action == "retry"):
            return []
        self.said, self.wanted, self.said_no, self.ray, self.where = trouble[0], [label], 0, None, "delivery"
        self.candidates = self._fresh()
        if not self.candidates:
            return []
        self.advised = True
        name, ask = self.store.items()[label].names[0], self._confirm()
        return [Say(f"{josa(name, '을를')} 다시 가져와 볼까요?" if action == "retry" else f"대신 {josa(name, '을를')} 드릴까요?", a.object_id) if isinstance(a, Say) else a for a in ask]

    def on_emergency(self, kind: str, event_id: str, said: str) -> list:
        self.trouble = None
        out: list = []
        if self.state == LOOKING:        # 전달 취소는 '돌려놓아라'라서 정지 때는 보내지 않는다. robot이 직접 선다
            out.append(Cancel())
        self.state, self.candidates, self.undoing, self.tabling = STOPPED, [], None, None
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
        if self.state in (CONFIRMING, CHOOSING) and self.clock() > self.deadline:
            self.state, self.candidates, self.undoing, self.tabling = IDLE, [], None, None
            self._mark("confirm", "no_answer")
            return [Say("대답이 없어서 취소할게요")]
        if self.state == LOOKING and self.look_until is not None and self.clock() > self.look_until:
            return self._find(looked=True)
        return []

    # ── 흐름 ──
    def _request(self, request_id: str, text: str, intent=None) -> list:
        items, self.advised = self.store.items(), False
        intent = intent or self.llm.interpret(text, items)
        harm = self._screen(text, intent)
        if harm:
            return self._refuse_harm(harm)
        if intent.kind == "unknown" and asked_item(text, items):         # LLM이 끊겨도 "물통 줘"는 알아듣는다
            intent = Intent("deliver", asked_item(text, items))
        if not items and intent.kind in ("deliver", "closer", "choose", "that", "unknown"):
            self.label = ""
            return self._refuse("물건 정보를 확인할 수 없어요")
        if intent.kind == "call_nurse":
            return [CallNurse(uuid.uuid4().hex, False, "환자 요청", text), Say("간호사를 부를게요")]
        if intent.kind == "deliver" and intent.label in self.direct and self.at_once:
            self.request_id, self.said, self.label, self.where = request_id, text, intent.label, "delivery"
            self.candidates = [Obj("", intent.label, 0.0)]
            return self._deliver()
        if intent.kind == "deliver":
            return self._seek(request_id, text, [intent.label])
        if intent.kind == "closer":
            if intent.label not in self.movable:
                return [Say(f"{josa(items[intent.label].names[0], '은는')} 옮겨 드릴 수 없어요")]
            return self._seek(request_id, text, [intent.label], where=CLOSER)
        if intent.kind == "that":
            seen = [n for n in (self.gaze.rank(self.clock()) if self.gaze else []) if n in items]
            ray = self.rays.pick(self.clock()) if self.rays and not seen else None
            return self._seek(request_id, text, seen, ray) if seen or ray else self._point(request_id, text)
        if intent.kind == "many":
            return [Say(f"{josa(items[intent.label].names[0], '이가')} 여러 개라 어느 것인지 가려서 집을 수 없어요")]
        if intent.kind == "choose":
            self.state, self.options, self.deadline = CHOOSING, intent.options, self.clock() + self.confirm_answer_s
            return [Say(self._which(items))]
        if intent.kind == "undo":
            return self._ask_undo(request_id, text)
        if intent.kind == "save_table":
            self.request_id, self.said, self.tabling = request_id, text, SAVE
            self.state, self.pending, self.cancelling = DELIVERING, None, False
            return [Say("테이블을 볼게요"), Deliver(request_id, "", intent.name, SAVE)]
        if intent.kind == "load_table":
            now = self.today()
            return self._ask_table(request_id, text, match(self.tables, intent.when or look_for(text, self.tables, now)))
        if intent.kind == "cancel":
            return []
        return self._ask_again()

    def _ask_again(self, why: str = "") -> list:
        """잇달아 MAX_AGAIN번까지만 다시 말해 달라고 한다. 그 뒤에는 why만 말하고, why가 없으면 조용히 있는다."""
        now = self.clock()
        if now - self.again_at > 2 * self.confirm_answer_s:      # 대답을 받는 시간에 말하기·글자 변환이 더 걸린다
            self.again = 0
        self.again, self.again_at = self.again + 1, now
        text = ". ".join(t for t in (why, AGAIN if self.again <= MAX_AGAIN else "") if t)
        return [Say(text)] if text else []

    def _point(self, request_id: str, text: str) -> list:
        """바라본 기록이 없는 "저거": 로봇 카메라에 보이는 것 중에서 화면으로 고르게 한다. 고른 것은 "○○ 줘"로 돌아온다."""
        fresh = self.objects_at is not None and self.clock() - self.objects_at <= self.stale_s
        items = self.store.items()
        options = tuple(dict.fromkeys(o.label for o in self.objects if o.label in items)) if fresh else ()
        if not options:
            return [Say(ASK_NAME)]
        self.request_id, self.said, self.label = request_id, text, ""
        self.state, self.options, self.deadline = CHOOSING, options, self.clock() + self.confirm_answer_s
        self._mark("choose")
        return [Say(POINT if self.gaze_on else POINT_OFF)]

    def _close_choice(self) -> None:
        """화면에서 고르기를 띄웠으면 내린다 (안 내리면 화면이 고르기에 남는다)."""
        if (self.status.step, self.status.result) == ("choose", "running"):
            self._mark("choose", "cancelled")

    def _ask_undo(self, request_id: str, text: str) -> list:
        if not self.undoable[0]:
            return [Say("되돌릴 것이 없어요")]
        self.request_id, self.said, self.undoing = request_id, text, self.undoable
        self.state, self.deadline = CONFIRMING, self.clock() + self.confirm_answer_s
        return [Say(f"{josa(self.undoing[1], '을를')} 원래 자리에 돌려놓을까요?")]

    def _answer_undo(self, request_id: str, text: str) -> list:
        t, (i, name) = compact(text), self.undoing
        if is_yes(text) or wants_undo(text):
            self.state, self.pending, self.cancelling = DELIVERING, None, False
            return [Say("돌려놓을게요"), Deliver(self.request_id, i, name, ORIGIN)]
        self.undoing = None
        if "취소" in t or any(w in t for w in NO):
            self.state = IDLE
            return [Say("알겠어요. 그대로 둘게요")]
        self.state = IDLE                                       # 다른 말이면 새 요청으로 본다
        return self._request(request_id, text)

    def _ask_table(self, request_id: str, text: str, found: list) -> list:
        """found: 맞는 저장들, 최근 것부터. 하나면 할지 묻고, 여럿이면 어느 것인지 묻는다."""
        now = self.today()
        if not self.tables:
            return [Say("저장한 테이블이 없어요. '지금 테이블 저장해'라고 말씀해 주세요")]
        if not found:
            return [Say("그때 저장한 테이블이 없어요. 마지막 것은 " + say_table(max(self.tables, key=time_of), now) + "이에요")]
        self.request_id, self.said, self.tabling = request_id, text, found[:TABLES_ASKED]
        self.state, self.deadline = CONFIRMING, self.clock() + self.confirm_answer_s
        if len(found) == 1:
            items = found[0]["items"]
            return [Say(f"{say_table(found[0], now)}로 할까요?" + (f" {josa(', '.join(items), '이가')} 있었어요" if items else "") + (". 컵은 비워 두셔야 해요" if "컵" in items else ""))]
        more = f"모두 {len(found)}개 중 최근 {TABLES_ASKED}개예요. " if len(found) > TABLES_ASKED else ""
        return [Say(more + ", ".join(say_time(e, now) + (f" '{e['name']}'" if e["name"] else "") for e in self.tabling) + " 중에 어느 것으로 할까요?")]

    def _answer_table(self, request_id: str, text: str) -> list:
        t, found = compact(text), self.tabling
        if len(found) == 1 and (is_yes(text) or wants_table(text) == "load"):
            self.state, self.pending, self.cancelling, self.tabling = DELIVERING, None, False, RESTORE
            return [Say("그때처럼 해 볼게요"), Deliver(self.request_id, found[0]["id"], found[0]["name"], RESTORE)]
        self.state, self.tabling = IDLE, None
        if "취소" in t or any(w in t for w in NO):
            return [Say("알겠어요. 그대로 둘게요")]
        if len(found) > 1:
            n = next((n for n, words in enumerate(ORDER) if any(w in t for w in words)), None)
            w = look_for(text, found, self.today())
            got = found[n:n + 1] if n is not None else match(found, w) if w else []
            if got:
                return self._ask_table(self.request_id, self.said, got)
        return self._request(request_id, text)                      # 다른 말이면 새 요청으로 본다

    def _tabled(self, ok: bool, reason: str) -> list:
        what, self.tabling, self.state = self.tabling, None, IDLE
        cancelling, self.cancelling = self.cancelling, False
        why = reason if reason and reason not in ("거부됨", STAYED) and not classify(reason) else ""       # 스피커로 나갈 말이라 정지어가 든 이유는 말하지 않는다
        if ok:
            return [Say(why or ("저장했어요" if what == SAVE else "옮길 수 있는 것은 옮겼어요"))]
        if self.holding:                                            # 물건을 쥔 채 섰다
            return [Say("옮기다가 섰어요. 간호사를 부를게요"), CallNurse(uuid.uuid4().hex, False, "테이블 되돌리기: 로봇이 물건을 쥔 채 섰어요", self.said)]
        if cancelling:
            return [Say("네, 취소했어요")]
        if "직원" in reason:
            return [Say("끝까지 하지 못했어요. 간호사를 부를게요"), CallNurse(uuid.uuid4().hex, False, f"테이블 되돌리기 실패: {reason}", self.said)]
        return [Say(why or ("지금은 저장할 수 없어요" if what == SAVE else "지금은 되돌릴 수 없어요"))]

    def _undone(self, ok: bool, reason: str) -> list:
        self.undoing, self.state = None, IDLE
        if ok:
            return [Say("제자리에 돌려놓았어요")]
        if self.cancelling:
            self.cancelling = False
            if reason == STAYED and self.holding:
                return self._stayed_with_it()
            if reason in ("취소", "거부됨", STAYED):
                return [Say("네, 취소했어요")]
            return [Say("돌려놓지 못했어요. 간호사를 부를게요"), CallNurse(uuid.uuid4().hex, False, f"되돌리기 실패: {reason}", self.said)]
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
        if "취소" in t or any(w in t for w in NO):
            self.state = IDLE
            self._close_choice()
            return [Say("취소할게요")]
        if is_yes(text) or len(named) > 1 or not self.options:
            return [Say(self._which(items))]
        self.state = IDLE                                       # 다른 말이면 새 요청으로 본다
        self._close_choice()
        return self._request(request_id, text)

    def _fresh(self) -> list:
        if self.objects_at is None or self.clock() - self.objects_at > self.stale_s:
            return []
        if self.ray:
            near, items = {o.id: o for o in self.objects if o.at}, self.store.items()
            ids = rank(self.ray, [(o.id, o.at) for o in near.values() if o.label in items], self.ray_cfg["limit"], self.ray_cfg["next"])
            return [near[i] for i in ids]
        return sorted((o for o in self.objects if o.label in self.wanted), key=lambda o: (self.wanted.index(o.label), -o.confidence))

    def _on_desk(self):
        """이름을 말한 물건이 책상에 있는지. True, False, 모르면 None."""
        if not self.desk_cfg or self.desk_at is None or self.clock() - self.desk_at > self.stale_s:
            return None
        if self.ray or len(self.wanted) != 1 or self.where != "delivery":
            return None
        ratio = self.desk.get(self.wanted[0], 0.0)
        if ratio >= self.desk_cfg["present"]:
            return True
        return False if ratio == 0 and self.wanted[0] in self.desk_cfg["absent"] else None

    def _find(self, looked: bool) -> list:
        self.candidates, self.look_until = self._fresh(), None
        if len(self.wanted) == 1 and self.wanted[0] in self.fixed and self.where == "delivery":
            self.candidates = [Obj("", self.wanted[0], 0.0)]
        if self.candidates:
            return self._confirm()
        item, there = self.store.items().get(self.wanted[0]) if self.wanted else None, self._on_desk()
        if item and there is False:
            self.state = IDLE
            self._mark("find", "not_found")
            return [Say(f"{josa(item.names[0], '이가')} 책상에 안 보여요")]
        wrist = self.objects_at is not None and self.clock() - self.objects_at <= self.stale_s
        named = len(self.wanted) == 1 and not self.ray and self.where == "delivery"
        if item and wrist and (there and item.label in self.search or named and item.label in self.direct):       # 자리는 로봇이 손목 카메라로 찾는다 (object_id를 비워 맡긴다)
            self.candidates = [Obj("", item.label, 0.0)]
            return self._confirm()
        if not looked:
            self.state = LOOKING
            self._mark("find")
            return [Look("table", self.ray or ())]
        self.state = IDLE
        self._mark("find", "not_found")
        if self.ray:
            return [Say(ASK_NAME)]
        if item and there:
            return [Say(f"{josa(item.names[0], '이가')} 책상에는 있는데 로봇 카메라에는 안 보여요")]
        return self._offer_search() or self._ask_again("찾는 물건이 안 보여요")

    def _offer_search(self) -> list:
        """이름을 말한 물건이 화면에 없거나 끝에 걸려 있다. 로봇이 돌아볼 수 있는 것이면 묻고, 승낙하면 object_id를 비워 맡긴다. 카메라가 끊겼으면 묻지 않는다."""
        item = self.store.items().get(self.wanted[0]) if len(self.wanted) == 1 and self.wanted[0] in self.search else None
        if item is None or self.where != "delivery" or self.objects_at is None or self.clock() - self.objects_at > self.stale_s:
            return []
        self.candidates, self.label = [Obj("", item.label, 0.0)], item.label
        self.state, self.deadline = CONFIRMING, self.clock() + self.confirm_answer_s
        self._mark("confirm")
        return [Say(f"{josa(item.names[0], '이가')} 여기서는 안 보여요. 옆을 둘러보고 가져다 드릴까요?")]

    def _confirm(self) -> list:
        self.label = self.candidates[0].label
        item = self.store.items().get(self.label)
        if item is None:
            return self._refuse("물건 정보를 확인할 수 없어요")
        self.state, self.deadline, self.again = CONFIRMING, self.clock() + self.confirm_answer_s, 0
        name = item.names[0]
        self._mark("confirm")
        return [Say(f"{josa(name, '을를')} 가까이 옮겨 드릴까요?" if self.where == CLOSER else f"{name} 드릴까요?", self.candidates[0].id)]

    def _refuse(self, reason: str) -> list:
        self.state, self.candidates = IDLE, []
        self._mark("safety", "refused", reason)
        return [Say(reason)]          # 거절은 알리기만 한다. 호출은 환자가 "간호사 불러"로 (2026-12-25 사용자 결정)

    def _screen(self, text: str, intent=None) -> str:
        """거부할 때 할 말. 그만두라는 말과 간호사 호출은 막지 않는다 (새 전달을 시작하지 않는다)."""
        if self.screen is None or intent is not None and intent.kind in ("cancel", "call_nurse"):
            return ""
        if intent is None:
            return command.screen(text, self.screen)
        return command.screen(text, self.screen, intent.risk, intent.category)

    def _refuse_harm(self, reason: str) -> list:
        self.undoing = None
        return self._refuse(reason)

    def _answer(self, request_id: str, text: str) -> list:
        t = compact(text)
        if "취소" in t:
            self.state, self.candidates = IDLE, []
            self._mark("confirm", "cancelled")
            return [Say("취소할게요")]
        item = self.store.items().get(self.label) if self.where != CLOSER else None
        if agrees(text, item.names if item else ()):
            return self._deliver()
        intent = self.llm.interpret(text, self.store.items())
        if intent.kind in ("deliver", "closer") and (intent.label, intent.kind == "closer") != (self.label, self.where == CLOSER):
            return self._request(request_id, text)
        if any(w in t for w in NO):
            if not self.candidates.pop(0).id:                    # 둘러볼지 물은 것
                self.state = IDLE
                self._mark("confirm", "cancelled")
                return [Say("취소할게요")]
            self.said_no += 1
            if self.candidates and self.said_no < MAX_NO:
                return self._confirm()
            self.state, self.candidates = IDLE, []
            self._mark("confirm", "cancelled")
            return [Say(f"알겠어요. {ASK_NAME}")]
        self.again += 1
        if self.again > MAX_AGAIN:                                  # 옆 대화에 끝없이 되묻지 않는다. 대답은 시간이 다 될 때까지 받는다
            return []
        self.deadline = self.clock() + self.confirm_answer_s        # 다시 물었으니 처음부터 기다린다
        return [Say("드릴지 말지 말씀해 주세요")]

    def _deliver(self) -> list:
        obj, seen = self.candidates[0], self._fresh()
        if self.label in self.direct and self.where == "delivery" and (self.at_once or obj.id not in [o.id for o in seen]):
            obj = Obj("", self.label, 0.0)                       # 화면에서 깜빡여도 다시 묻지 않는다. 서버가 찾는다
        elif not obj.id and seen:                                  # 묻는 사이에 보였다
            obj = seen[0]
        if obj.id not in [o.id for o in seen] and obj.id:
            return self._find(looked=False)
        item = self.store.items().get(self.label)
        if item is None:
            return self._refuse("물건 정보를 확인할 수 없어요")
        now = datetime.now()
        failed = self.record_failed or getattr(self.store, "record_failed", False)
        if failed and item.intake == "drink":
            reason = "섭취 기록을 남길 수 없어 마실 것은 드릴 수 없어요"
        else:
            verdict = check_delivery(self.store.card(), item, self.store.used_ml(now), now, self.max_age_h)
            reason = verdict.reason
        if reason:
            return self._refuse(reason)
        self.candidates = []
        self.state, self.pending, self.cancelling = DELIVERING, item, False
        self.phase, self.holding, self.clearing = "", False, False
        self._mark("grasp")
        going = f"{josa(item.names[0], '을를')} 드릴게요. 앞을 보고 가만히 계세요" if item.intake == "food" else "가까이 옮길게요" if self.where == CLOSER else "가져다 드릴게요"
        return [Say(going), Deliver(self.request_id, obj.id, item.label, self.where)]
