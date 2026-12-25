import re
from datetime import datetime

import pytest

from bedside_core.dialog.emergency_words import classify
from bedside_core.dialog.fsm import (CallNurse, Cancel, Deliver, Dialog, Look, Obj, Say)
from bedside_core.llm.fake import FakeLLM
from bedside_core.safety.patient import Card, Item

WATER1, WATER2 = Obj("1", "water", 0.9), Obj("2", "water", 0.6)
ITEMS = {"water": Item("water", ("물", "물통"), "drink", 200, ()),
         "tissue": Item("tissue", ("휴지",), "none", 0, ())}
SPOKEN = []


class Store:
    def __init__(self, **card):
        base = dict(patient="P1", npo=False, swallow="normal", head_up=True, fluid_limit_ml=1500,
                    allergies=(), updated_at=datetime.now())
        self._card = Card(**{**base, **card})
        self.intakes, self.fail = [], False

    def card(self):
        return self._card

    def items(self):
        return ITEMS

    def used_ml(self, now):
        return sum(m for _, m in self.intakes)

    def record_intake(self, label, ml, now):
        if self.fail:
            raise OSError("disk")
        self.intakes.append((label, ml))


class Dlg(Dialog):
    """말한 문구를 모은다."""

    def __getattribute__(self, name):
        attr = super().__getattribute__(name)
        if name.startswith("on_") or name == "tick":
            def wrapped(*a):
                out = attr(*a)
                SPOKEN.extend(x.text for x in out if isinstance(x, Say))
                return out
            return wrapped
        return attr


def dialog(objs=(WATER1,), card=None, clock=None):
    now = {"t": 0.0}
    d = Dlg(FakeLLM(), Store(**(card or {})), 10, clock or (lambda: now["t"]))
    d.on_objects(list(objs))
    d.now = now
    return d


def of(actions, typ):
    return [a for a in actions if isinstance(a, typ)]


def ask(d, text="물 줘"):
    return d.on_utterance("r1", text)


def test_water_flow():
    d = dialog()
    assert of(ask(d), Say)[0].object_id == "1" and d.state == "CONFIRMING"
    out = d.on_utterance("r2", "응")
    assert of(out, Deliver)[0] == Deliver("r1", "1", "water", "delivery") and d.state == "DELIVERING"
    assert not of(d.on_deliver_done(True, ""), CallNurse) and d.state == "IDLE"
    assert d.store.intakes == [("water", 200)]


@pytest.mark.parametrize("answer", ["싫어", "됐어", "아니", "아니 됐어", "어제 말한 거", "응 말고", "글쎄",
                                    "응 아니", "좋아 보이네", "그래서 말인데", "주세요", "어제", "네가 해"])
def test_only_exact_yes_delivers(answer):
    d = dialog()
    ask(d)
    assert not of(d.on_utterance("r2", answer), Deliver)


@pytest.mark.parametrize("answer", ["응", "네", "예", "어", "맞아", "네 맞아요", "그래",
                                    "맞아요 맞아", "네 좋아요", "어 그래", "예, 맞습니다.", "좋아 그거 줘", "맞아 가져다줘", "응응"])
def test_yes(answer):
    d = dialog()
    ask(d)
    assert of(d.on_utterance("r2", answer), Deliver)


def test_npo_calls_nurse():
    d = dialog(card=dict(npo=True))
    ask(d)
    out = d.on_utterance("r2", "응")
    assert not of(out, Deliver) and of(out, CallNurse)[0].urgent is False and d.state == "IDLE"


def test_not_found_looks_then_asks():
    d = dialog(objs=[])
    assert of(ask(d), Look)[0].place == "table"
    assert of(d.on_look_done(True), Say) and d.state == "IDLE"


def test_found_after_look():
    d = dialog(objs=[])
    ask(d)
    d.on_objects([WATER1])
    assert of(d.on_look_done(True), Say)[0].object_id == "1"


def test_stale_objects_are_not_used():
    d = dialog()
    d.now["t"] = 3.0
    assert of(ask(d), Look)


def test_yes_without_question():
    d = dialog()
    assert not of(d.on_utterance("r1", "응"), Deliver) and d.state == "IDLE"


def test_yes_after_timeout():
    d = dialog()
    ask(d)
    d.now["t"] = 11.0
    assert of(d.tick(), Say) and d.state == "IDLE"
    d.on_objects([WATER1])
    assert not of(d.on_utterance("r2", "응"), Deliver)


def test_unclear_answer_gives_the_full_time_again():
    d = dialog()
    ask(d)
    d.now["t"] = 8.0
    d.on_utterance("r2", "글쎄")
    d.now["t"] = 15.0
    assert not of(d.tick(), Say) and d.state == "CONFIRMING"
    d.on_objects([WATER1])                      # 물체 소식은 계속 온다
    assert of(d.on_utterance("r3", "응"), Deliver)


def test_second_request_while_delivering():
    d = dialog()
    ask(d)
    d.on_utterance("r2", "응")
    out = d.on_utterance("r3", "물 줘")
    assert not of(out, Deliver) and of(out, Say)
    assert of(d.on_utterance("r4", "취소"), Cancel)


def test_next_candidate_on_no():
    d = dialog(objs=[WATER2, WATER1])
    assert of(ask(d), Say)[0].object_id == "1"
    assert of(d.on_utterance("r2", "아니"), Say)[0].object_id == "2"
    d.on_utterance("r3", "아니")
    assert d.state == "IDLE"


def test_other_item_while_confirming():
    d = dialog(objs=[WATER1, Obj("3", "tissue", 0.8)])
    ask(d)
    assert of(d.on_utterance("r2", "휴지 줘"), Say)[0].object_id == "3"


def test_call_nurse_and_unknown():
    d = dialog()
    assert of(d.on_utterance("r1", "간호사 불러"), CallNurse)
    assert of(d.on_utterance("r2", "날씨 좋다"), Say) and d.state == "IDLE"


def test_emergency_calls_once():
    d = dialog()
    d.on_emergency("STOP", "e1", "멈춰")
    assert d.state == "STOPPED"
    assert len(of(d.on_emergency("EMERGENCY", "e2", "아파"), CallNurse)) == 1
    assert not of(d.on_emergency("EMERGENCY", "e2", "아파"), CallNurse)
    assert not of(d.on_utterance("r9", "물 줘"), Deliver)


def test_release_goes_idle_without_resume():
    d = dialog()
    ask(d)
    d.on_utterance("r2", "응")
    d.on_emergency("STOP", "e1", "멈춰")
    assert d.on_deliver_done(False, "정지") == [] and d.state == "STOPPED"
    assert d.on_released() == [] and d.state == "IDLE"


def test_record_failure_blocks_next_drink():
    d = dialog()
    d.store.fail = True
    ask(d)
    d.on_utterance("r2", "응")
    d.on_deliver_done(True, "")
    d.on_objects([WATER1])
    ask(d)
    assert not of(d.on_utterance("r3", "응"), Deliver)


def test_zz_spoken_texts_have_no_trigger_words():
    assert SPOKEN
    assert [t for t in SPOKEN if classify(t)] == []


@pytest.mark.parametrize("state", ["IDLE", "LOOKING", "CONFIRMING", "DELIVERING", "STOPPED"])
def test_nurse_can_be_called_in_every_state_without_items(state):
    d = dialog(objs=[] if state == "LOOKING" else [WATER1])
    if state in ("LOOKING", "CONFIRMING", "DELIVERING"):
        ask(d)
    if state == "DELIVERING":
        d.on_utterance("r2", "응")
    if state == "STOPPED":
        d.on_emergency("STOP", "e1", "멈춰")

    def boom():
        raise OSError("db")
    d.store.items = boom
    out = d.on_utterance("r3", "간호사 불러")
    assert of(out, CallNurse) and d.state == state


def test_cancel_while_confirming_does_not_ask_next():
    d = dialog(objs=[WATER1, WATER2])
    ask(d)
    out = d.on_utterance("r2", "취소")
    assert d.state == "IDLE" and not any(x.object_id for x in of(out, Say))


def test_cancel_while_looking_stays_cancelled():
    d = dialog(objs=[])
    ask(d)
    assert of(d.on_utterance("r2", "취소"), Cancel) and d.state == "IDLE"
    d.on_objects([WATER1])
    assert d.on_look_done(False) == [] and d.state == "IDLE"


def test_intake_recorded_even_if_stop_arrives_before_the_result():
    d = dialog()
    ask(d)
    d.on_utterance("r2", "응")
    d.on_emergency("STOP", "e1", "멈춰")
    assert d.on_deliver_done(True, "") == [] and d.state == "STOPPED"
    assert d.store.intakes == [("water", 200)]
    d.on_deliver_done(True, "")
    assert len(d.store.intakes) == 1


def test_precomputed_intent_is_used_instead_of_rules():
    from bedside_core.llm.fake import Intent
    d = dialog()
    out = d.on_utterance("r1", "목말라", Intent("deliver", "water"))
    assert of(out, Say)[0].object_id == "1" and d.state == "CONFIRMING"


def test_delivery_is_recorded_even_if_items_disappear_before_the_result():
    d = dialog()
    ask(d)
    d.on_utterance("r2", "응")
    d.store.items = lambda: {}
    d.on_deliver_done(True, "")
    assert d.state == "IDLE" and d.store.intakes == [("water", 200)]


def test_no_item_catalog_refuses_and_calls_nurse():
    d = dialog()
    d.store.items = lambda: {}
    out = d.on_utterance("r1", "물 줘")
    assert of(out, CallNurse) and of(out, Say) and d.state == "IDLE"


def test_cancel_while_delivering_works_without_item_catalog():
    d = dialog()
    ask(d)
    d.on_utterance("r2", "응")
    d.store.items = lambda: {}
    assert of(d.on_utterance("r3", "취소"), Cancel)


@pytest.mark.parametrize("answer", ["응", "아니"])
def test_item_removed_while_confirming(answer):
    d = dialog(objs=[WATER1, WATER2])
    ask(d)
    d.store.items = lambda: {}
    out = d.on_utterance("r2", answer)
    assert not of(out, Deliver) and of(out, CallNurse) and d.state == "IDLE"


def test_store_write_failure_blocks_next_drink():
    d = dialog()
    d.store.record_failed = True
    ask(d)
    assert not of(d.on_utterance("r2", "응"), Deliver)


@pytest.mark.parametrize("text", ["어지러워", "토할 것 같아", "도와줘", "몸이 불편해"])
def test_help_words_call_nurse(text):
    actions = dialog().on_utterance("r1", text)
    calls = of(actions, CallNurse)
    assert len(calls) == 1 and calls[0].urgent is False and calls[0].said == text
    assert not of(actions, Deliver)


def test_help_word_during_confirm_keeps_question():
    d = dialog()
    ask(d)
    assert of(d.on_utterance("r2", "어지러워"), CallNurse)
    assert d.state == "CONFIRMING"


def test_status_follows_delivery():
    d = dialog()
    assert d.status.result == "idle"
    ask(d)
    assert (d.status.step, d.status.result, d.status.item) == ("confirm", "running", "water")
    d.on_utterance("r2", "응")
    assert (d.status.step, d.status.result) == ("grasp", "running") and d.request_id == "r1"
    d.on_deliver_done(True, "")
    assert (d.status.step, d.status.result) == ("done", "done")


def test_status_refused_keeps_reason():
    d = dialog(card={"npo": True})
    ask(d)
    d.on_utterance("r2", "응")
    assert (d.status.step, d.status.result, d.status.reason) == ("safety", "refused", "지금은 금식 중이에요")


def test_status_not_found_cancel_stop():
    d = dialog(objs=())
    ask(d)
    d.on_look_done(True)
    assert (d.status.step, d.status.result) == ("find", "not_found")
    d = dialog()
    ask(d)
    d.on_utterance("r2", "아니")
    assert d.status.result == "cancelled"
    d = dialog()
    ask(d)
    d.on_emergency("STOP", "e1", "멈춰")
    assert (d.status.step, d.status.result) == ("confirm", "stopped")
    d.on_released()
    assert d.status.result == "idle"


# ── 전달 중 취소 ──
def _delivering(phase="", holding=False):
    d = dialog()
    ask(d)
    d.on_utterance("r2", "응")
    d.on_robot_phase(phase, holding)
    return d


@pytest.mark.parametrize("phase,holding,said", [("접근", False, "취소할게요"),
                                                 ("이동", True, "취소하고 제자리에 둘게요")])
def test_cancel_says_what_robot_will_do(phase, holding, said):
    out = _delivering(phase, holding).on_utterance("r3", "취소")
    assert of(out, Cancel) and of(out, Say)[0].text == said


def test_cancel_during_place_finishes_delivery():
    out = _delivering("놓기", True).on_utterance("r3", "취소")
    assert not of(out, Cancel) and of(out, Say)[0].text == "거의 다 왔어요. 마저 드릴게요"


@pytest.mark.parametrize("phase", ["되돌리기", "놓기", "복귀"])
def test_second_cancel_while_returning_does_not_cancel_again(phase):
    d = _delivering("이동", True)
    d.on_utterance("r3", "취소")
    d.on_robot_phase(phase, phase != "복귀")
    out = d.on_utterance("r4", "취소")
    assert not of(out, Cancel) and of(out, Say)[0].text == "제자리에 두는 중이에요"


def test_cancel_done_is_cancelled_not_failed():
    d = _delivering("이동", True)
    d.on_utterance("r3", "취소")
    out = d.on_deliver_done(False, "취소")
    assert d.status.result == "cancelled" and d.state == "IDLE"
    assert of(out, Say)[0].text == "취소하고 제자리로 돌아왔어요" and not of(out, CallNurse)


def test_return_failure_calls_nurse():
    d = _delivering("이동", True)
    d.on_utterance("r3", "취소")
    out = d.on_deliver_done(False, "가까이에 사람이 있어요")
    assert of(out, CallNurse) and d.status.result == "failed"


def test_cancel_flag_does_not_leak_into_next_delivery():
    d = _delivering("이동", True)
    d.on_utterance("r3", "취소")
    d.on_deliver_done(False, "취소")
    d.on_robot_phase("", False)
    ask(d)
    d.on_utterance("r5", "응")
    out = d.on_deliver_done(False, "동작 실패")
    assert not of(out, CallNurse) and d.status.result == "failed"


@pytest.mark.parametrize("kind", ["STOP", "EMERGENCY"])
def test_stop_words_do_not_cancel_delivery(kind):
    # 취소는 robot에게 '돌려놓아라'다. 정지는 robot이 /emergency를 직접 받아 그 자리에 선다
    assert not of(_delivering("이동", True).on_emergency(kind, "e1", "멈춰"), Cancel)


def test_stop_words_still_cancel_looking():
    d = dialog(objs=[])
    ask(d)
    assert d.state == "LOOKING" and of(d.on_emergency("STOP", "e1", "멈춰"), Cancel)


def test_questions_contain_no_yes_word():
    # 안내 중에도 긍정 대답을 받으므로, 로봇이 묻는 말에 긍정어가 있으면 자기 목소리를 승낙으로 들을 수 있다
    d = dialog()
    said = of(ask(d), Say) + of(d.on_utterance("r2", "글쎄"), Say)
    assert len(said) == 2
    for s in said:
        assert not re.search("응|네|예|어|그래|맞|좋|오케이|그럼|달라|줘", s.text), s.text


@pytest.mark.parametrize("answer", ["달라고", "달라", "맞다고", "맞다", "줘", "그거 줘"])
def test_give_it_words_are_yes(answer):
    # 시뮬에서 잘 알아듣고도 승낙으로 치지 않던 말 (2026-12-25, 사용자 요청: 긍정이면 통과)
    d = dialog()
    ask(d)
    assert of(d.on_utterance("r2", answer), Deliver)


@pytest.mark.parametrize("answer", ["주세요", "안 줘", "주지 마", "달라지 마", "맞나", "어흥"])
def test_not_yes(answer):
    d = dialog()
    ask(d)
    assert not of(d.on_utterance("r2", answer), Deliver)


# ── robot이 정지해 있으면 묻지 않고 알린다 ──
WAIT = "해제를 기다리고 있어요"


def test_latched_robot_does_not_ask():
    d = dialog()
    d.on_robot_latched(True)
    out = ask(d)
    assert [s.text for s in of(out, Say)] == [WAIT] and d.state == "IDLE" and not of(out, Look)


def test_latched_while_confirming_drops_the_question():
    d = dialog()
    ask(d)
    d.on_robot_latched(True)
    out = d.on_utterance("r2", "응")
    assert not of(out, Deliver) and of(out, Say)[0].text == WAIT and d.state == "IDLE"


def test_nurse_call_still_works_while_latched():
    d = dialog()
    d.on_robot_latched(True)
    assert of(d.on_utterance("r1", "간호사 불러"), CallNurse)


def test_release_allows_requests_again():
    d = dialog()
    d.on_robot_latched(True)
    d.on_robot_latched(False)
    assert of(ask(d), Say)[0].text.endswith("드릴까요?")


def test_latch_during_delivery_keeps_the_result():
    d = dialog()
    ask(d)
    d.on_utterance("r2", "응")
    d.on_robot_latched(True)
    assert d.state == "DELIVERING"
    d.on_deliver_done(False, "사람 감시 끊김")
    assert d.status.result == "failed"
