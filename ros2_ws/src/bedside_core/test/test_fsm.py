import re
from datetime import datetime

import pytest

from bedside_core.dialog import fsm
from bedside_core.dialog.emergency_words import classify
from bedside_core.dialog.fsm import (CallNurse, Cancel, Deliver, Dialog, Look, Obj, Say)
from bedside_core.dialog.fsm import POINT_OFF
from bedside_core.llm.fake import FakeLLM, Intent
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


def test_npo_only_tells_the_reason():          # 2026-12-25 사용자 결정: 거절은 알리기만, 호출은 환자가
    d = dialog(card=dict(npo=True))
    ask(d)
    out = d.on_utterance("r2", "응")
    assert not of(out, Deliver) and not of(out, CallNurse) and d.state == "IDLE"
    assert of(out, Say)[0].text == "지금은 금식 중이에요"
    assert of(d.on_utterance("r3", "간호사 불러"), CallNurse)


def test_not_found_looks_then_asks():
    d = dialog(objs=[])
    assert of(ask(d), Look)[0].place == "table"
    assert not d.on_look_done(True) and not d.tick() and d.state == "LOOKING"     # 멈춘 뒤 새로 볼 때까지 기다린다
    d.now["t"] = 3.1
    assert of(d.tick(), Say) and d.state == "IDLE"


def test_object_seen_after_the_arm_stopped():
    d = dialog(objs=[])
    ask(d)
    d.on_look_done(True)
    assert not d.on_objects([Obj("9", "tissue", 0.9)]) and d.state == "LOOKING"
    assert of(d.on_objects([WATER1]), Say)[0].object_id == "1" and d.state == "CONFIRMING"
    d = dialog(objs=[])
    ask(d)
    assert of(d.on_look_done(False), Say) and d.state == "IDLE"                    # 카메라를 못 돌렸으면 기다리지 않는다


def test_objects_do_not_interrupt_other_states():
    d = dialog()
    assert d.on_objects([WATER1]) == []
    ask(d)
    assert d.on_objects([WATER1]) == [] and d.state == "CONFIRMING"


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


def test_failed_delivery_calls_the_nurse_but_a_cancelled_one_does_not():
    d = dialog()
    ask(d)
    d.on_utterance("r2", "응")
    out = d.on_deliver_done(False, "2번 시도했지만 집지 못했어요")
    assert "집지 못했어요" in of(out, CallNurse)[0].reason and not of(out, CallNurse)[0].urgent and d.state == "IDLE"
    d.on_objects([WATER1])
    ask(d)
    d.on_utterance("r3", "응")
    assert of(d.on_utterance("r4", "취소"), Cancel)
    out = d.on_deliver_done(False, "취소")
    assert not of(out, CallNurse) and of(out, Say) and d.state == "IDLE"


def test_record_failure_blocks_next_drink():
    d = dialog()
    d.store.fail = True
    ask(d)
    d.on_utterance("r2", "응")
    d.on_deliver_done(True, "")
    d.on_objects([WATER1])
    ask(d)
    assert not of(d.on_utterance("r3", "응"), Deliver)


def delivering():
    d = dialog()
    ask(d)
    d.on_utterance("r2", "응")
    return d


def test_water_given_before_the_robot_stopped_is_counted():
    """건넨 뒤 물러나다 멈추면 전달은 실패지만 물은 환자에게 있다."""
    d = delivering()
    out = d.on_deliver_done(False, "관절값이 오지 않아요", True)
    assert d.store.intakes == [("water", 200)] and d.state == "IDLE"
    assert "가져다 드렸어요" in of(out, Say)[0].text and "건넨 뒤" in of(out, CallNurse)[0].reason
    d = delivering()
    d.on_emergency("STOP", "e", "멈춰")
    assert d.on_deliver_done(False, "음성 정지", True) == [] and d.store.intakes == [("water", 200)]
    d = delivering()
    d.on_deliver_done(False, "못 집음")
    assert d.store.intakes == []

# ── 테이블 저장과 되돌리기 ──
def saved(i, t, name="", items=("컵", "휴지")):
    return {"id": i, "t": t + "+09:00", "name": name, "items": list(items)}


EVE1, EVE2, MORN = saved("e1", "2026-12-27T19:10:00"), saved("e2", "2026-12-27T20:30:00"), saved("m", "2026-12-28T08:00:00", "밥 먹을 때")


def table_dialog(*tables):
    d = dialog()
    d.today = lambda: datetime(2026, 12, 28, 12, 0)
    d.on_tables(list(tables))
    return d


def test_save_the_table():
    d = table_dialog()
    assert d.on_utterance("r", "지금 테이블 저장해") == [Say("테이블을 볼게요"), Deliver("r", "", "", "save")] and d.state == fsm.DELIVERING
    assert d.on_deliver_done(True, "오늘 오후 12시 테이블로 저장했어요. 컵이 있어요") == [Say("오늘 오후 12시 테이블로 저장했어요. 컵이 있어요")] and d.state == fsm.IDLE
    assert d.on_utterance("r", "아침 먹을 때로 이 테이블 저장해")[1].destination == "save"
    assert d.on_deliver_done(False, "모르는 자리") == [Say("모르는 자리")]


def test_load_the_only_one_after_yes():
    d = table_dialog(EVE1, MORN)
    assert d.on_utterance("r", "어제 저녁 테이블로 해 줘") == [Say("어제 오후 7시 10분에 저장한 테이블로 할까요? 컵, 휴지가 있었어요. 컵은 비워 두셔야 해요")] and d.state == fsm.CONFIRMING
    assert d.on_utterance("r2", "응") == [Say("그때처럼 해 볼게요"), Deliver("r", "e1", "", "restore")]
    assert d.on_deliver_done(True, "1번 옮겨서 그때처럼 해 두었어요") == [Say("1번 옮겨서 그때처럼 해 두었어요")] and d.state == fsm.IDLE and d.tabling is None


@pytest.mark.parametrize("answer, got", [("두 번째", "e1"), ("첫 번째 거", "e2"), ("7시 거", "e1"), ("8시 반", "e2"), ("마지막 거", "e2")])
def test_which_one_of_many(answer, got):
    d = table_dialog(EVE1, EVE2, MORN)
    assert d.on_utterance("r", "어제 저녁 테이블 불러와") == [Say("어제 오후 8시 30분, 어제 오후 7시 10분 중에 어느 것으로 할까요?")]
    assert "할까요" in d.on_utterance("r2", answer)[0].text
    assert d.on_utterance("r3", "네")[1] == Deliver("r", got, "", "restore")


def test_a_yes_does_not_pick_one_of_many():
    d = table_dialog(EVE1, EVE2)
    d.on_utterance("r", "어제 저녁 테이블 불러와")
    assert not any(isinstance(a, Deliver) for a in d.on_utterance("r2", "응"))


def test_no_table_then():
    assert "저장한 테이블이 없어요" in table_dialog().on_utterance("r", "어제 테이블 불러와")[0].text
    d = table_dialog(EVE1)
    assert d.on_utterance("r", "5월 1일 테이블 불러와") == [Say("그때 저장한 테이블이 없어요. 마지막 것은 어제 오후 7시 10분에 저장한 테이블이에요")] and d.state == fsm.IDLE


@pytest.mark.parametrize("leave", [lambda d: d.on_utterance("r2", "아니"), lambda d: (d.now.update(t=99.0), d.tick())[1], lambda d: d.on_emergency("STOP", "e", "멈춰")])
def test_no_answer_no_and_stop_leave_the_table(leave):
    d = table_dialog(EVE1)
    d.on_utterance("r", "어제 테이블 불러와")
    assert not any(isinstance(a, Deliver) for a in leave(d)) and d.tabling is None
    assert not any(isinstance(a, Deliver) for a in d.on_utterance("r3", "응"))


def test_another_request_instead_of_an_answer():
    d = table_dialog(EVE1)
    d.on_utterance("r", "어제 테이블 불러와")
    assert d.on_utterance("r2", "물 줘")[0].text.startswith("물") and d.tabling is None and d.on_utterance("r3", "응")[-1].destination == "delivery"


def test_when_it_fails():
    def failed(reason, holding=False, cancel=False):
        d = table_dialog(EVE1)
        d.on_utterance("r", "어제 테이블 불러와")
        d.on_utterance("r2", "응")
        d.on_robot_phase("돌아오기", holding)
        if cancel:
            assert Cancel() in d.on_utterance("r3", "취소")
        out = d.on_deliver_done(False, reason)
        assert d.state == fsm.IDLE and d.tabling is None
        return out
    assert failed("휴지가 안 보여요") == [Say("휴지가 안 보여요")]
    assert isinstance(failed("컵을 놓쳤어요. 직원을 불러 주세요")[1], CallNurse) and isinstance(failed("그 자리에 섬", True, True)[1], CallNurse)
    assert failed("그 자리에 섬", False, True) == [Say("네, 취소했어요")] and failed("거부됨") == [Say("지금은 되돌릴 수 없어요")]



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


def test_no_item_catalog_refuses():
    d = dialog()
    d.store.items = lambda: {}
    out = d.on_utterance("r1", "물 줘")
    assert not of(out, CallNurse) and of(out, Say) and d.state == "IDLE"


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
    assert not of(out, Deliver) and not of(out, CallNurse) and d.state == "IDLE"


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
    d.on_look_done(False)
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
    assert [c.reason for c in of(out, CallNurse)] == ["전달 실패: 동작 실패"] and d.status.result == "failed"   # 취소가 아니라 실패로 본다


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


@pytest.mark.parametrize("text", ["간호사 부르라고", "강호사 불러", "깐호사 불러줘", "간호원 불러"])
def test_misheard_nurse_call_still_calls(text):      # 2026-12-25 실제 글자 변환 '강호사 불러'
    out = dialog().on_utterance("r1", text)
    assert [c.said for c in of(out, CallNurse)] == [text]


def lost(**card):
    """이름을 말했는데 화면에 없는 물. 둘러볼 수 있는 물건은 물뿐이다."""
    d = dialog(objs=[], card=card)
    d.search = ("water",)
    ask(d)
    return d, d.on_look_done(False)


def test_a_named_thing_out_of_view_is_searched_for_after_a_yes():
    d, out = lost()
    assert "안 보여요" in of(out, Say)[0].text and "둘러보고" in out[0].text and d.state == "CONFIRMING"
    out = d.on_utterance("r2", "응")
    assert of(out, Deliver) == [Deliver("r1", "", "water", "delivery")] and d.state == "DELIVERING"
    d.on_deliver_done(True, "")
    assert d.store.intakes == [("water", 200)]


def test_no_search_without_a_yes_or_against_the_card():
    d, _ = lost()
    out = d.on_utterance("r2", "아니")
    assert not of(out, Deliver) and d.state == "IDLE"
    d, _ = lost(npo=True)
    out = d.on_utterance("r2", "응")
    assert not of(out, Deliver) and not of(out, CallNurse) and of(out, Say)[0].text == "지금은 금식 중이에요"
    d, _ = lost()
    d.now["t"] = 10.1
    assert of(d.tick(), Say) and d.state == "IDLE"


def test_no_search_when_the_camera_is_silent_or_the_robot_cannot_look_around():
    d = dialog(objs=[])
    d.search = ("water",)
    ask(d)
    d.now["t"] = 5.0                                              # 그동안 목록이 한 번도 오지 않았다
    assert "둘러보고" not in d.on_look_done(False)[0].text and d.state == "IDLE"
    d = dialog(objs=[])
    d.search = ("water",)
    ask(d, "휴지 줘")
    assert "둘러보고" not in d.on_look_done(False)[0].text and d.state == "IDLE"


def test_a_thing_that_shows_up_before_the_yes_is_used():
    d, _ = lost()
    d.on_objects([WATER2])
    assert of(d.on_utterance("r2", "응"), Deliver) == [Deliver("r1", "2", "water", "delivery")]


@pytest.mark.parametrize("holding,nurse", [(False, 0), (True, 1)])
def test_cancel_on_an_arm_that_cannot_put_back_does_not_claim_it_did(holding, nurse):
    d = _delivering("가져오기", holding)
    out = d.on_utterance("r3", "취소")
    assert of(out, Say)[0].text == "취소할게요"
    out = d.on_deliver_done(False, fsm.STAYED)
    assert "제자리" not in of(out, Say)[0].text and len(of(out, CallNurse)) == nurse and d.status.result == "cancelled"


def test_put_back_is_said_even_though_the_arm_ends_in_the_return_phase():
    d = _delivering("이동", True)
    d.on_utterance("r3", "취소")
    d.on_robot_phase("되돌리기", True)
    d.on_robot_phase("복귀", False)
    assert of(d.on_deliver_done(False, "취소"), Say)[0].text == "취소하고 제자리로 돌아왔어요"


# ── 책상 카메라 (위에서 보는 카메라): 있는지 없는지만 안다 ──
def desk_dialog(seen, objs=(), search=("water",), absent=("water",)):
    """손목 카메라는 objs만 보고, 책상 카메라는 seen(이름 → 본 비율)을 본다."""
    d = dialog(objs)
    d.search, d.desk_cfg = search, {"present": 0.6, "absent": absent}
    if seen is not None:
        d.on_desk(seen)
    return d


def test_seen_only_by_the_desk_camera_is_offered_and_left_to_the_robot_to_find():
    d = desk_dialog({"water": 1.0})
    out = d.on_utterance("r1", "물 줘")
    assert out == [Say("물 드릴까요?")] and d.state == "CONFIRMING"
    goal = of(d.on_utterance("r2", "응"), Deliver)[0]
    assert (goal.object_id, goal.label) == ("", "water")           # 자리는 로봇이 손목 카메라로 찾는다


def test_seen_by_neither_camera_is_said_and_nothing_moves():
    d = desk_dialog({})
    out = d.on_utterance("r1", "물 줘")
    assert out == [Say("물이 책상에 안 보여요")]                       # 카메라를 돌리지도, 둘러볼지 묻지도 않는다
    assert d.state == "IDLE" and d.status.result == "not_found"


def test_wrist_camera_wins_when_the_desk_camera_misses_it():
    d = desk_dialog({}, objs=(WATER1,))
    assert d.on_utterance("r1", "물 줘") == [Say("물 드릴까요?", "1")]


@pytest.mark.parametrize("seen, absent, after", [
    (None, ("water",), 0.0),          # 영상이 온 적 없다
    ({}, ("water",), 2.5),            # 끊긴 지 오래다
    ({}, (), 0.0),                    # 이 카메라로 찾을 수 있는지 확인하지 않은 물건
    ({"water": 0.3}, ("water",), 0.0),  # 보였다 안 보였다 한다
])
def test_without_a_sure_answer_from_the_desk_it_works_as_before(seen, absent, after):
    d = desk_dialog(seen, absent=absent)
    d.now["t"] = after
    d.on_objects([])
    assert of(d.on_utterance("r1", "물 줘"), Look)
    assert "둘러보고" in d.on_look_done(False)[0].text


def test_on_the_desk_but_the_robot_cannot_look_around_for_it():
    d = desk_dialog({"tissue": 1.0}, search=())
    assert of(d.on_utterance("r1", "휴지 줘"), Look)
    out = d.on_look_done(False)
    assert out == [Say("휴지가 책상에는 있는데 로봇 카메라에는 안 보여요")] and d.state == "IDLE"


def test_desk_camera_alone_is_not_enough_when_the_wrist_camera_is_silent():
    d = desk_dialog({"water": 1.0})
    d.now["t"] = 2.5
    d.on_desk({"water": 1.0})                                      # 책상 영상만 새것이다. robot도 이때는 거부한다
    assert of(d.on_utterance("r1", "물 줘"), Look)


# ── 묻지 않고 바로 (휴지, VLA) ──
@pytest.mark.parametrize("said", ["휴지 갖다줘", "휴지 가져다줘", "휴지 줘"])
@pytest.mark.parametrize("seen", [(), (Obj("2", "tissue", 0.9),)])
def test_tissue_goes_straight_to_the_robot_without_asking(said, seen):
    d = dialog(seen)
    d.direct, d.at_once = ("tissue",), True
    out = d.on_utterance("r1", said)
    goal, = of(out, Deliver)
    assert (goal.object_id, goal.label, goal.destination) == ("", "tissue", "delivery") and d.state == "DELIVERING"
    assert not of(out, Look) and of(d.on_utterance("r2", "취소"), Cancel)


def test_other_things_are_still_asked_about():
    d = dialog((WATER1,))
    d.direct = ("tissue",)
    assert d.on_utterance("r1", "물 줘") == [Say("물 드릴까요?", "1")]


@pytest.mark.parametrize("before, after", [((), ()), ((Obj("2", "tissue", 0.9),), ()), ((), (Obj("2", "tissue", 0.9),))])
def test_tissue_is_asked_once_then_left_to_the_robot_even_when_the_wrist_camera_misses_it(before, after):
    """2026-12-26 사용자 결정: "드릴까요?"를 묻고 "응"이면 바로 VLA. 손목 카메라에서 깜빡여도 다시 묻지 않는다."""
    d = dialog(before)
    d.direct = ("tissue",)
    asked, = of(d.on_utterance("r1", "휴지 갖다줘"), Say)
    assert asked.text == "휴지 드릴까요?" and d.state == "CONFIRMING"
    d.on_objects(list(after))
    goal, = of(d.on_utterance("r2", "응"), Deliver)
    assert goal.label == "tissue" and d.state == "DELIVERING"


def test_tissue_that_the_desk_camera_does_not_see_is_not_offered():
    d = desk_dialog({}, absent=("tissue",))
    d.direct = ("tissue",)
    assert d.on_utterance("r1", "휴지 갖다줘") == [Say("휴지가 책상에 안 보여요")]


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


# ── "저거": 바라본 기록이 없으면 화면에서 고른다 ──
CUPLESS = (WATER1, Obj("t", "tissue", 0.9))


def test_that_without_gaze_asks_to_pick_on_the_screen_and_delivers():
    d = dialog(CUPLESS)
    assert of(ask(d, "저거 갖다줘"), Say)[0].text == fsm.POINT and d.state == "CHOOSING"
    assert (d.status.step, d.status.result, d.status.item) == ("choose", "running", "")
    assert of(d.on_utterance("r2", "휴지 줘"), Say)[0].object_id == "t" and d.state == "CONFIRMING"      # 화면에서 누르면 이 말이 온다
    assert of(d.on_utterance("r3", "응"), Deliver)[0].label == "tissue"


def test_that_with_nothing_seen_asks_the_name():
    d = dialog(())
    assert of(ask(d, "저거 갖다줘"), Say)[0].text == fsm.ASK_NAME and d.state == "IDLE"


@pytest.mark.parametrize("said", ["취소", "아니", "오늘 며칠이야"])
def test_leaving_the_choice_clears_the_screen(said):
    d = dialog(CUPLESS)
    ask(d, "저거 갖다줘")
    d.on_utterance("r2", said)
    assert d.state == "IDLE" and (d.status.step, d.status.result) == ("choose", "cancelled")


def test_choice_times_out_and_stop_and_latch_close_it():
    d = dialog(CUPLESS)
    ask(d, "저거 갖다줘")
    d.now["t"] = 11
    d.tick()
    assert d.state == "IDLE" and d.status.result == "no_answer"
    d.on_objects(list(CUPLESS))
    ask(d, "저거 갖다줘")
    d.on_emergency("STOP", "e1", "멈춰")
    assert d.state == "STOPPED" and d.status.result == "stopped"
    d.on_released()
    d.on_objects(list(CUPLESS))
    ask(d, "저거 갖다줘")
    d.on_robot_latched(True)
    d.on_utterance("r2", "휴지 줘")
    assert d.state == "IDLE" and d.status.result == "cancelled"


def gaze_dialog():
    now = {"t": 0.0}
    d = Dlg(FakeLLM(), Store(), 10, lambda: now["t"],
            gaze={"window_s": 4.0, "min_dwell_s": 1.0, "ratio": 2.0, "max_gap_s": 0.5})
    d.now = now
    return d


def look(d, label="water", seconds=2.0):
    for _ in range(int(seconds * 5)):
        d.on_gaze(label)
        d.now["t"] += 0.2
    d.on_objects([WATER1])


def test_gaze_off_points_on_screen_instead_of_using_gaze():
    d = gaze_dialog()
    look(d)
    d.on_gaze_enabled(False)
    said = of(d.on_utterance("r1", "저거 줘"), Say)
    assert d.status.step == "choose" and [s.text for s in said] == [POINT_OFF]


def test_gaze_off_ignores_new_gaze_and_on_again_does_not_reuse_old():
    d = gaze_dialog()
    d.on_gaze_enabled(False)
    look(d)
    d.on_gaze_enabled(True)
    d.on_utterance("r1", "저거 줘")
    assert d.status.step == "choose"


def test_gaze_on_still_picks_what_was_looked_at():
    d = gaze_dialog()
    d.on_gaze_enabled(True)
    look(d)
    d.on_utterance("r1", "저거 줘")
    assert d.status.step == "confirm"


def test_gaze_off_drops_the_ray_too():
    now = {"t": 0.0}
    d = Dlg(FakeLLM(), Store(), 10, lambda: now["t"], gaze={"window_s": 4.0, "min_dwell_s": 1.0, "ratio": 2.0, "max_gap_s": 0.5},
            ray={"same": 0.12, "limit": 0.14, "next": 0.28})
    for _ in range(10):
        d.on_ray((0.0, 0.0, 1.0), (1.0, 0.0, -1.0))
        now["t"] += 0.2
    d.on_objects([WATER1])
    assert d.rays.pick(now["t"])                          # 켜져 있었으면 골랐을 시선
    d.on_gaze_enabled(False)
    d.on_ray((0.0, 0.0, 1.0), (1.0, 0.0, -1.0))
    d.on_utterance("r1", "저거 줘")
    assert d.status.step == "choose"


@pytest.mark.parametrize("text,yes", [("갖다 달라고", True), ("갖다 줘", True), ("컵 갖다 달라고", True), ("컵을 갖다줘", True), ("컵 좀 줘", True), ("응 컵", False),
                                      ("컵", False), ("갖다", False), ("컵 말고 물 줘", False), ("컵 주지 마", False), ("안 갖다줘도 돼", False), ("물 갖다줘", False)])
def test_asking_again_for_the_same_thing_is_a_yes(text, yes):
    """2026-12-26 실물: "컵 드릴까요?"에 "갖다 달라고"라고 해도 "드릴지 말지 말씀해 주세요"만 되풀이했다."""
    from bedside_core.dialog.fsm import agrees
    assert agrees(text, ("컵", "종이컵")) is yes


def test_side_talk_after_the_question_is_not_answered_forever():
    d = desk_dialog({"water": 1.0})
    d.on_utterance("r1", "물 줘")
    said = [d.on_utterance(f"t{k}", "먼저 값을 잡고 그 다음에 넣어 줄게요") for k in range(5)]
    assert [len(a) for a in said] == [1, 1, 0, 0, 0] and d.state == "CONFIRMING"
    assert any(isinstance(a, Deliver) for a in d.on_utterance("r9", "응"))          # 그래도 대답은 받는다


# ── 먹여주기 (과자) ──

def snack_dialog(ingredients=()):
    """과자는 정해진 자리에 있어 카메라에 안 보여도 묻는다."""
    from bedside_core.dialog.fsm import WAITING
    d = dialog(())
    items = {**d.store.items(), "snack": Item("snack", ("과자",), "food", 0, ingredients)}
    d.store.items = lambda: items
    d.fixed = ("snack",)
    return d, WAITING


def feeding():
    d, waiting = snack_dialog()
    d.on_utterance("r1", "과자 줘")
    out = d.on_utterance("r2", "응")
    return d, waiting, out


def says(actions):
    return [a.text for a in of(actions, Say)]


def test_snack_is_asked_without_a_camera_and_fed():
    d, waiting = snack_dialog()
    assert says(d.on_utterance("r1", "과자 줘")) == ["과자 드릴까요?"]
    out = d.on_utterance("r2", "응")
    goal = [a for a in out if isinstance(a, fsm.Deliver)]
    assert goal and (goal[0].object_id, goal[0].label) == ("", "snack") and "가만히" in says(out)[0]
    assert says(d.on_robot_phase(waiting, True)) and not d.on_robot_phase(waiting, True)       # 한 번만 말한다
    assert says(d.on_deliver_done(True, "")) == ["과자를 제자리에 두었어요"]


@pytest.mark.parametrize("text", ["됐어", "응", "다 먹었어", "배불러", "취소"])
def test_finished_eating(text):
    d, waiting, _ = feeding()
    d.on_robot_phase(waiting, True)
    out = d.on_utterance("r3", text)
    assert any(isinstance(a, fsm.Cancel) for a in out) and not d.cancelling
    again = d.on_utterance("r4", text)
    assert says(again) and not any(isinstance(a, fsm.Cancel) for a in again)
    assert says(d.on_deliver_done(True, "")) == ["과자를 제자리에 두었어요"]


def test_other_words_while_eating_do_not_end_it():
    d, waiting, _ = feeding()
    d.on_robot_phase(waiting, True)
    assert not any(isinstance(a, fsm.Cancel) for a in d.on_utterance("r3", "맛있다"))
    d.on_robot_phase("돌아오기", False)
    assert not any(isinstance(a, fsm.Cancel) for a in d.on_utterance("r4", "됐어"))


def test_cancel_on_the_way_is_a_normal_cancel():
    d, _, _ = feeding()
    d.on_robot_phase("집기", False)
    assert any(isinstance(a, fsm.Cancel) for a in d.on_utterance("r3", "취소")) and d.cancelling


def test_snack_without_checked_ingredients_is_refused():
    d, _ = snack_dialog(None)
    d.on_utterance("r1", "과자 줘")
    out = d.on_utterance("r2", "응")
    assert not any(isinstance(a, fsm.Deliver) for a in out) and "성분" in says(out)[0]


def test_feeding_failure_tells_why():
    d, _, _ = feeding()
    out = d.on_deliver_done(False, "얼굴이 안 보여요")
    assert "얼굴이 안 보여요" in says(out)[0] and any(isinstance(a, fsm.CallNurse) for a in out)


def test_feeding_words_do_not_stop_the_robot():
    """스피커 소리를 마이크가 듣는다. 안내에 정지어가 들어 있으면 로봇이 선다."""
    d, waiting, out = feeding()
    said = [*says(out), *says(d.on_robot_phase(waiting, True)), *says(d.on_utterance("r3", "맛있다")), *says(d.on_utterance("r4", "됐어")), *says(d.on_utterance("r5", "됐어"))]
    assert said and all(classify(t, moving=True) is None and not fsm.is_yes(t) for t in said)


@pytest.mark.parametrize("holding,nurse", [(False, 0), (True, 1)])
def test_cancelled_put_back_that_stays_with_the_thing_calls_the_nurse(holding, nurse):
    """되돌리기를 취소하면 쥔 채 서도 "취소했어요"만 말했다 (2026-12-27)."""
    d = dialog(())
    d.on_undoable("u1", "컵")
    d.on_utterance("r1", "원래대로 돌려놔")
    d.on_utterance("r2", "응")
    d.on_robot_phase("가져오기", holding)
    d.on_utterance("r3", "취소")
    out = d.on_deliver_done(False, fsm.STAYED)
    assert len(of(out, CallNurse)) == nurse and d.state == "IDLE"


@pytest.mark.parametrize("reason,nurse", [("취소", 0), ("거부됨", 0), ("음성 정지", 1), ("정지가 확인되지 않습니다. 비상정지 버튼을 누르세요", 1)])
def test_cancelled_put_back_that_broke_down_calls_the_nurse(reason, nurse):
    """취소 중에 로봇이 고장으로 서도 "취소했어요"만 말했다 (2026-12-27)."""
    d = dialog(())
    d.on_undoable("u1", "컵")
    d.on_utterance("r1", "원래대로 돌려놔")
    d.on_utterance("r2", "응")
    d.on_utterance("r3", "취소")
    out = d.on_deliver_done(False, reason)
    assert len(of(out, CallNurse)) == nurse
    assert not any(classify(a.text) for a in of(out, Say))


# ── 장면을 보는 LLM (AMP1 방식)의 답 ──
CUP9 = Obj("9", "tissue", 0.8)


def failed(reason="물통이 안 보여요", objs=(WATER1, CUP9)):
    d = dialog(objs)
    ask(d)
    d.on_utterance("r1", "응")
    return d, d.on_deliver_done(False, reason)


def test_many_of_a_kind_says_why_and_does_not_go():
    d = dialog()
    out = d.on_utterance("r1", "왼쪽 물통 줘", Intent("many", "water"))
    assert "여러 개" in of(out, Say)[0].text and len(out) == 1 and d.state == "IDLE"


@pytest.mark.parametrize("reason, code", [("병이 안 보여요", "not_seen"), ("1번 관절이 배운 범위를 벗어나요 (-75도)", "no_path"), ("집다가 멈춤: 닿은 것 같아요. 직원을 불러 주세요", ""),
                                          ("금식 중이에요", ""), ("사람이 가까이 있어요", ""), ("고정 카메라에 머리가 안 보여요", ""), ("홈까지 갈 길이 없어요", ""), ("가는 길에 컵이 있어요 (손, 틈 3mm)", "no_path"), ("거부됨", ""), ("", ""), ("안 보여요. 멈춰", "")])
def test_only_harmless_reasons_can_be_tried_again(reason, code):
    assert fsm.trouble_code(reason) == code


@pytest.mark.parametrize("action, label, text", [("retry", "water", "다시 가져와 볼까요?"), ("other", "tissue", "대신 휴지를 드릴까요?")])
def test_advice_asks_first_and_still_calls_the_nurse(action, label, text):
    d, out = failed()
    assert of(out, CallNurse) and d.trouble == ("물 줘", "water", "not_seen")
    out = d.on_advice(action, label)
    assert text in out[0].text and not of(out, Deliver) and d.state == "CONFIRMING"
    d.on_objects([WATER1, CUP9])
    assert of(d.on_utterance("r2", "응"), Deliver)[0].label == label


def test_advice_only_once():
    d, _ = failed()
    d.on_advice("retry", "water")
    d.on_utterance("r2", "응")
    d.on_deliver_done(False, "물통이 안 보여요")
    assert d.trouble is None and d.on_advice("retry", "water") == []


def test_advice_still_meets_the_patient_card():
    d, _ = failed()
    d.on_advice("retry", "water")
    d.store._card = Store(npo=True)._card
    assert not of(d.on_utterance("r2", "응"), Deliver)


def test_advice_is_dropped_when_it_no_longer_fits():
    for change in (lambda d: d.on_utterance("r2", "휴지 줘"), lambda d: d.on_emergency("STOP", "e", "멈춰"), lambda d: d.on_robot_latched(True), lambda d: d.on_objects([])):
        d, _ = failed()
        change(d)
        assert d.on_advice("retry", "water") == []
    for bad in (("retry", "tissue"), ("other", "water"), ("other", "knife"), ("", ""), ("bring", "water")):
        d, _ = failed()
        assert d.on_advice(*bad) == [] and d.state == "IDLE"


def test_random_talk_with_advice_never_moves_without_a_yes():
    """말, 제안, 결과, 정지를 아무 순서로 넣어도 승낙("응") 없이는 출발하지 않고, 정지 뒤에는 묻지도 않는다."""
    import random
    for seed in range(300):
        rng, d = random.Random(seed), dialog((WATER1, CUP9))
        for _ in range(40):
            d.now["t"] += rng.random() * 3
            d.on_objects(rng.choice([[WATER1, CUP9], [WATER1], []]))
            k, asking, label = rng.randrange(6), d.state, d.label
            if k < 2:
                text = rng.choice(["물 줘", "휴지 줘", "응", "아니", "컵 옆에 있는 거 줘"])
                out = d.on_utterance("r", text, Intent(rng.choice(["deliver", "many"]), rng.choice(["water", "tissue"])) if text[0] == "컵" and asking == "IDLE" else None)
                yes = text == "응" or text == {"water": "물 줘", "tissue": "휴지 줘"}.get(label)      # 물은 물건의 이름을 다시 대도 승낙이다
                assert not of(out, Deliver) or yes and asking == "CONFIRMING", (seed, text)
            elif k < 4:
                out = d.on_advice(rng.choice(["retry", "other", ""]), rng.choice(["water", "tissue", "knife", ""]))
                assert not of(out, Deliver) and (not out or asking == "IDLE" and not d.latched)
            elif k == 4:
                out = d.on_deliver_done(rng.random() < 0.3, rng.choice(["물통이 안 보여요", "길이 없어요", "사람이 가까이 있어요"]))
            else:
                out = d.on_emergency("STOP", str(rng.random()), "멈춰") if rng.random() < 0.3 else d.on_robot_latched(rng.random() < 0.3)
