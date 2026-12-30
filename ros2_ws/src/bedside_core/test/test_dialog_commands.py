"""저거, 되돌려줘, 고르기, 이름 묻기 (dialog/commands.py, gaze_pick.py, fsm.py)."""
from datetime import datetime

import pytest

from bedside_core.dialog import fsm
from bedside_core.dialog.commands import asked_item, points_at, wants_closer, wants_undo
from bedside_core.dialog.emergency_words import classify
from bedside_core.dialog.gaze_pick import GazeHistory
from bedside_core.llm.fake import FakeLLM, Intent
from bedside_core.safety.patient import Card, Item

ITEMS = {"water": Item("water", ("물", "물통"), "drink", 200, ()), "tissue": Item("tissue", ("휴지",), "none", 0, ()),
         "charger": Item("charger", ("충전기",), "none", 0, ())}
GAZE = dict(window_s=4.0, min_dwell_s=1.0, ratio=2.0, max_gap_s=0.5)
OBJS = [fsm.Obj("1", "water", 0.9), fsm.Obj("2", "tissue", 0.9), fsm.Obj("3", "charger", 0.9)]


class Store:
    def __init__(self, npo=False):
        self.npo = npo

    def items(self):
        return ITEMS

    def card(self):
        return Card("P1", self.npo, "normal", True, 1500, (), datetime.now())

    def used_ml(self, now):
        return 0


def look(h, label, start, seconds):
    for i in range(round(seconds / 0.2)):
        h.add(label, start + i * 0.2)


def dialog(npo=False, looks=(("water", 2.0),), objs=OBJS):
    t = [0.0]
    d = fsm.Dialog(FakeLLM(), Store(npo), 10, lambda: t[0], gaze=GAZE)
    d.t = t
    for label, s in looks:
        for _ in range(round(s / 0.2)):
            d.on_gaze(label)
            t[0] += 0.2
    d.on_objects(list(objs))
    return d


def says(out):
    return [a.text for a in out if isinstance(a, fsm.Say)]


def test_points_at():
    for text in ("저거 줘", "그것 좀", "이거 갖다주세요", "저거를 가져다줘", "저거", "저기 저거 좀 줘", "저걸 집어줘"):
        assert points_at(text), text
    for text in ("저거 말고", "저거 치워", "됐어 그거", "저거 물통", "물 줘", "저거 뭐야?", "이거 왜 이래", "저거 꺼줘", "저거 가져가", ""):
        assert not points_at(text), text


def test_wants_undo():
    for text in ("되돌려줘", "원래대로 해줘", "다시 제자리에 놔줘", "원위치", "되돌려 놔"):
        assert wants_undo(text), text
    for text in ("되돌리지 마", "되돌려주지 말고", "아니 되돌려", "물 줘", "돌아가"):
        assert not wants_undo(text), text


def test_asked_item_only_for_a_plain_request():
    assert asked_item("물통 줘", ITEMS) == "water" and asked_item("충전기를 갖다주세요", ITEMS) == "charger" and asked_item("물 좀 줘", ITEMS) == "water"
    for text in ("선물 줘", "물 말고 휴지 줘", "물 버려 줘", "물", ""):
        assert asked_item(text, ITEMS) == "", text


def test_pick():
    h = GazeHistory(**GAZE)
    look(h, "water", 0.0, 2.0)
    assert h.pick(2.0) == "water" and h.pick(10.0) == ""                       # 오래된 시선은 쓰지 않는다
    h = GazeHistory(**GAZE)
    look(h, "water", 0.0, 1.2)
    look(h, "tissue", 1.2, 1.2)
    assert h.pick(2.4) == "" and h.rank(2.4) == []                             # 비슷하게 봄
    h = GazeHistory(**GAZE)
    look(h, "water", 0.0, 1.6)
    look(h, "", 1.6, 2.0)
    assert h.pick(3.6) == "water"                                              # 딴 데 본 시간은 후보가 아니다
    h = GazeHistory(**GAZE)
    h.add("water", 0.0)
    assert h.pick(3.0) == ""                                                   # 한 건은 0.5초까지만 센다
    assert GazeHistory(**GAZE).pick(0.0) == ""


def test_history_does_not_grow_forever():
    h = GazeHistory(**GAZE)
    look(h, "water", 0.0, 600.0)
    assert len(h.seen) < 30


def test_that_confirms_then_delivers():
    d = dialog()
    assert d.on_utterance("r1", "저거 줘") == [fsm.Say("물 드릴까요?", "1")]
    assert any(isinstance(a, fsm.Deliver) and a.label == "water" and a.request_id == "r1" for a in d.on_utterance("r2", "응"))


def test_no_gaze_asks_the_name():
    d = fsm.Dialog(FakeLLM(), Store(), 10, lambda: 0.0)          # 카메라에 보이는 것도 없다
    assert d.on_utterance("r1", "저거 줘") == [fsm.Say(fsm.ASK_NAME)] and d.state == fsm.IDLE


def test_no_gaze_with_things_on_the_table_shows_them_to_pick():
    d = dialog(looks=())
    assert d.on_utterance("r1", "저거 줘") == [fsm.Say(fsm.POINT)] and d.state == fsm.CHOOSING


def test_dead_gaze_is_not_used_later():
    d = dialog()
    d.t[0] += 5.0
    assert says(d.on_utterance("r1", "저거 줘")) == [fsm.ASK_NAME]


def test_card_still_refuses_when_pointing():
    d = dialog(npo=True)
    d.on_utterance("r1", "저거 줘")
    out = d.on_utterance("r2", "응")
    assert not any(isinstance(a, fsm.Deliver) for a in out) and not any(isinstance(a, fsm.CallNurse) for a in out)


def test_no_asks_the_next_one_then_the_name():
    d = dialog(looks=(("charger", 0.4), ("tissue", 0.6), ("water", 2.0)))
    assert says(d.on_utterance("r1", "저거 줘")) == ["물 드릴까요?"]
    assert says(d.on_utterance("r2", "아니")) == ["휴지 드릴까요?"]
    assert fsm.ASK_NAME in says(d.on_utterance("r3", "아니"))[0] and d.state == fsm.IDLE     # 두 번 틀리면 세 번째(충전기)는 대지 않는다
    assert says(d.on_utterance("r4", "충전기 줘")) == ["충전기 드릴까요?"]
    out = d.on_utterance("r5", "응")
    assert [a.label for a in out if isinstance(a, fsm.Deliver)] == ["charger"]


def test_next_one_delivers_the_right_label():
    d = dialog(looks=(("tissue", 0.6), ("water", 2.0)))
    d.on_utterance("r1", "저거 줘")
    d.on_utterance("r2", "아니")
    assert [(a.label, a.object_id) for a in d.on_utterance("r3", "응") if isinstance(a, fsm.Deliver)] == [("tissue", "2")]


def test_choose_asks_and_takes_the_answer():
    d = dialog()
    out = d.on_utterance("r1", "뭐 좀 줘", Intent("choose", options=("water", "tissue")))
    assert says(out) == ["물, 휴지 중에 어느 것을 드릴까요?"] and d.state == fsm.CHOOSING
    assert says(d.on_utterance("r2", "응")) == ["물, 휴지 중에 어느 것을 드릴까요?"]           # "응"은 답이 아니다
    assert says(d.on_utterance("r3", "휴지")) == ["휴지 드릴까요?"] and d.state == fsm.CONFIRMING


@pytest.mark.parametrize("text,state", [("취소", fsm.IDLE), ("아니", fsm.IDLE), ("충전기 줘", fsm.CONFIRMING), ("날씨 좋다", fsm.IDLE)])
def test_choose_other_answers(text, state):
    d = dialog()
    d.on_utterance("r1", "뭐 좀 줘", Intent("choose", options=("water", "tissue")))
    out = d.on_utterance("r2", text)
    assert d.state == state and not any(isinstance(a, fsm.Deliver) for a in out)


def test_choose_times_out():
    d = dialog()
    d.on_utterance("r1", "뭐 좀 줘", Intent("choose", options=("water", "tissue")))
    d.t[0] += 11
    assert says(d.tick()) and d.state == fsm.IDLE


def test_plain_request_works_when_the_llm_is_down():
    d = dialog()
    assert says(d.on_utterance("r1", "물통 줘", Intent("unknown"))) == ["물 드릴까요?"]
    d = dialog()
    assert says(d.on_utterance("r1", "목이 마르네", Intent("unknown"))) == ["다시 말씀해 주세요"]


def test_asks_to_repeat_only_twice_in_a_row():
    """"다시 말씀해 주세요"는 호출어 없이 듣는 시간을 연다. 옆 대화가 들어와 끝없이 되묻던 것 (2026-12-26)."""
    d, heard = dialog(), []
    for i in range(6):
        heard += says(d.on_utterance(f"r{i}", "날씨 좋다"))
        d.t[0] += 12                                      # 대답을 받는 시간(10초)에 말하기·글자 변환이 더 걸려도 이어진 것으로 센다
    assert heard == ["다시 말씀해 주세요"] * 2


def test_asks_to_repeat_again_after_a_while_or_after_understanding():
    d = dialog()
    for i in range(3):
        out = says(d.on_utterance(f"r{i}", "날씨 좋다"))
    assert out == []
    d.t[0] += 21
    assert says(d.on_utterance("r4", "날씨 좋다")) == ["다시 말씀해 주세요"]
    d.on_utterance("r5", "날씨 좋다")
    d.on_objects(OBJS)
    assert says(d.on_utterance("r6", "물 줘")) == ["물 드릴까요?"]      # 되묻기를 그친 뒤에도 요청은 받는다
    d.on_utterance("r7", "취소")
    assert says(d.on_utterance("r8", "날씨 좋다")) == ["다시 말씀해 주세요"]


def test_not_found_still_says_why_after_asking_twice():
    d, heard = dialog(objs=[]), []
    for i in range(3):
        d.on_utterance(f"r{i}", "물 줘")
        heard += says(d.on_look_done(False))
    assert heard == ["찾는 물건이 안 보여요. 다시 말씀해 주세요"] * 2 + ["찾는 물건이 안 보여요"]


def test_undo_without_anything_done():
    assert says(dialog().on_utterance("r1", "되돌려줘")) == ["되돌릴 것이 없어요"]


def test_new_sentences_have_no_stop_words():
    assert not any(classify(t) for t in (fsm.ASK_NAME, "물, 휴지 중에 어느 것을 드릴까요?", "되돌릴 것이 없어요"))


def undoing(name="병"):
    d = dialog()
    d.on_undoable("e1", name)
    assert says(d.on_utterance("r1", "되돌려줘")) == [f"{name}을 원래 자리에 돌려놓을까요?"] and d.state == fsm.CONFIRMING
    return d


def test_undo_is_asked_then_sent_and_reported():
    d = undoing()
    out = d.on_utterance("r2", "응")
    assert out[-1] == fsm.Deliver("r1", "e1", "병", fsm.ORIGIN) and d.state == fsm.DELIVERING
    assert says(d.on_deliver_done(True, "")) == ["제자리에 돌려놓았어요"] and d.state == fsm.IDLE
    assert says(d.on_utterance("r3", "휴지 줘")) == ["휴지 드릴까요?"]          # 되묻는 상태가 다음 요청에 남지 않는다
    assert any(isinstance(a, fsm.Deliver) and a.destination == "delivery" for a in d.on_utterance("r4", "응"))


@pytest.mark.parametrize("text,said", [("아니", "그대로 둘게요"), ("취소", "그대로 둘게요"), ("휴지 줘", "휴지 드릴까요?")])
def test_undo_not_wanted(text, said):
    d = undoing()
    out = d.on_utterance("r2", text)
    assert said in says(out)[0] and not any(isinstance(a, fsm.Deliver) for a in out) and d.undoing is None


def test_undo_works_while_fasting_and_the_next_thing_can_change():
    """돌려놓는 것은 주는 것이 아니다. 묻는 사이 마지막 일이 바뀌어도 물어본 것을 보낸다 (서버가 id를 견준다)."""
    d = dialog(npo=True)
    d.on_undoable("e1", "병")
    d.on_utterance("r1", "되돌려줘")
    d.on_undoable("e2", "컵")
    assert d.on_utterance("r2", "네")[-1].object_id == "e1"


@pytest.mark.parametrize("reason,said,calls", [("병이 안 보여요", "병이 안 보여요", 0), ("거부됨", "지금은 돌려놓을 수 없어요", 0), ("", "지금은 돌려놓을 수 없어요", 0),
                                               ("중지 버튼을 눌러 멈춰 있어요", "지금은 돌려놓을 수 없어요", 0), ("집지 못했어요. 직원을 불러 주세요", "돌려놓지 못했어요. 간호사를 부를게요", 1)])
def test_undo_that_did_not_work(reason, said, calls):
    d = undoing()
    d.on_utterance("r2", "응")
    out = d.on_deliver_done(False, reason)
    assert says(out) == [said] and sum(isinstance(a, fsm.CallNurse) for a in out) == calls and d.state == fsm.IDLE
    assert not any(classify(t) for t in says(out))


def test_stop_and_silence_end_the_undo():
    d = undoing()
    d.on_emergency("STOP", "x", "멈춰")
    d.on_released()
    assert d.undoing is None and d.state == fsm.IDLE
    d = undoing()
    d.t[0] += 11
    assert "취소" in says(d.tick())[0] and d.undoing is None


def test_wants_closer():
    for text in ("휴지 가까이 놔줘", "휴지 상자를 이쪽으로 밀어 줘", "휴지 좀 더 가까이 옮겨주세요", "휴지 내 옆에 갖다 놔줘", "휴지통 여기로 옮겨줘"):
        assert wants_closer(text, ITEMS) == "tissue", text
        assert classify(text) is None or not classify(text), text
    for text in ("휴지 줘", "휴지 가까이 놓지 마", "휴지 말고 물 가까이 놔줘", "가까이 놔줘", "휴지 치워줘", ""):
        assert wants_closer(text, ITEMS) == "", text


def closer(npo=False):
    d = dialog(npo=npo, looks=())
    d.movable = ("tissue",)
    return d


def test_closer_asks_and_pushes_instead_of_handing():
    d = closer(npo=True)                                             # 금식이어도 휴지는 된다
    out = d.on_utterance("r", "휴지 가까이 놔줘")
    assert says(out) == ["휴지를 가까이 옮겨 드릴까요?"] and d.state == fsm.CONFIRMING
    out = d.on_utterance("r2", "응")
    go = next(a for a in out if isinstance(a, fsm.Deliver))
    assert (go.object_id, go.label, go.destination) == ("2", "tissue", fsm.CLOSER) and says(out) == ["가까이 옮길게요"]
    assert says(d.on_deliver_done(True, "")) == ["가까이 옮겨 두었어요"]
    d.on_objects(list(OBJS))
    d.on_utterance("r3", "휴지 줘")                                    # 다음 요청에 남지 않는다
    assert next(a for a in d.on_utterance("r4", "응") if isinstance(a, fsm.Deliver)).destination == "delivery"


def test_closer_can_be_changed_to_handing_while_asking():
    d = closer()
    d.on_utterance("r", "휴지 가까이 놔줘")
    assert says(d.on_utterance("r2", "휴지 줘")) == ["휴지 드릴까요?"]
    assert says(d.on_utterance("r3", "휴지 이쪽으로 밀어줘")) == ["휴지를 가까이 옮겨 드릴까요?"]


def test_closer_only_for_things_that_can_be_pushed():
    d = closer()
    out = d.on_utterance("r", "물통 가까이 놔줘")
    assert says(out) == ["물은 옮겨 드릴 수 없어요"] and d.state == fsm.IDLE and not any(isinstance(a, fsm.CallNurse) for a in out)


def test_closer_failure_calls_the_nurse():
    d = closer()
    d.on_utterance("r", "휴지 가까이 놔줘")
    d.on_utterance("r2", "응")
    out = d.on_deliver_done(False, "밀 방향이 없어요")
    assert says(out) == ["가까이 옮기지 못했어요. 간호사를 부를게요"] and any(isinstance(a, fsm.CallNurse) for a in out)


def test_llm_answer_for_closer_is_checked():
    from bedside_core.llm.schema import schema, to_intent
    assert "closer" in schema(ITEMS)["properties"]["intent"]["enum"]
    assert to_intent({"intent": "closer", "item": "tissue", "options": []}, ITEMS) == Intent("closer", "tissue")
    assert to_intent({"intent": "closer", "item": "bed", "options": []}, ITEMS).kind == "unknown"


@pytest.mark.parametrize("text", ["저거 좀 갖다 줄래?", "저기 있는 거 줘", "그거 줘 봐"])
def test_more_ways_to_point(text):
    assert points_at(text)


@pytest.mark.parametrize("text", ["돌려놔", "다시 갖다 놔", "도로 갖다 놔 줘"])
def test_more_ways_to_undo(text):
    assert wants_undo(text)


@pytest.mark.parametrize("text, kind", [("콧물이 나", "unknown"), ("물건 좀 봐 줘", "unknown"), ("선물 왔어?", "unknown"), ("물통 치워 줘", "unknown"), ("시원한 물 좀", "deliver")])
def test_one_letter_names_match_only_as_a_word(text, kind):
    items = {"water": ITEMS["water"]}
    assert FakeLLM().interpret(text, items).kind == kind


@pytest.mark.parametrize("text", ["저거 가지고 와", "저거 가지고 와줘", "저거 가져와", "저기 있는거 가지고 와", "저기 있는거 달라고"])
def test_bring_that_is_pointing(text):
    from bedside_core.dialog.commands import points_at
    assert points_at(text)


def test_food_can_be_asked_to_be_fed_but_drinks_cannot():
    from types import SimpleNamespace as N

    from bedside_core.dialog.commands import asked_item
    items = {"snack": N(names=["간식", "과자"], intake="food"), "water": N(names=["물"], intake="drink")}
    assert [asked_item(t, items) for t in ("간식 먹여줘", "과자 먹여 주세요", "간식 줘")] == ["snack"] * 3
    assert asked_item("물 먹여줘", items) == "" and asked_item("간식 먹지마", items) == ""
