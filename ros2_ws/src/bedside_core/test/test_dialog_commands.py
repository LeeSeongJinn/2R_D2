"""저거, 되돌려줘, 고르기, 이름 묻기 (dialog/commands.py, gaze_pick.py, fsm.py)."""
from datetime import datetime

import pytest

from bedside_core.dialog import fsm
from bedside_core.dialog.commands import asked_item, points_at, wants_undo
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
    assert d.on_utterance("r1", "저거 줘") == [fsm.Say("물 맞나요?", "1")]
    assert any(isinstance(a, fsm.Deliver) and a.label == "water" and a.request_id == "r1" for a in d.on_utterance("r2", "응"))


def test_no_gaze_asks_the_name():
    for d in (dialog(looks=()), fsm.Dialog(FakeLLM(), Store(), 10, lambda: 0.0)):
        assert d.on_utterance("r1", "저거 줘") == [fsm.Say(fsm.ASK_NAME)] and d.state == fsm.IDLE


def test_dead_gaze_is_not_used_later():
    d = dialog()
    d.t[0] += 5.0
    assert says(d.on_utterance("r1", "저거 줘")) == [fsm.ASK_NAME]


def test_card_still_refuses_when_pointing():
    d = dialog(npo=True)
    d.on_utterance("r1", "저거 줘")
    out = d.on_utterance("r2", "응")
    assert not any(isinstance(a, fsm.Deliver) for a in out) and any(isinstance(a, fsm.CallNurse) for a in out)


def test_no_asks_the_next_one_then_the_name():
    d = dialog(looks=(("charger", 0.4), ("tissue", 0.6), ("water", 2.0)))
    assert says(d.on_utterance("r1", "저거 줘")) == ["물 맞나요?"]
    assert says(d.on_utterance("r2", "아니")) == ["휴지 맞나요?"]
    assert fsm.ASK_NAME in says(d.on_utterance("r3", "아니"))[0] and d.state == fsm.IDLE     # 두 번 틀리면 세 번째(충전기)는 대지 않는다
    assert says(d.on_utterance("r4", "충전기 줘")) == ["충전기 맞나요?"]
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
    assert says(d.on_utterance("r3", "휴지")) == ["휴지 맞나요?"] and d.state == fsm.CONFIRMING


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
    assert says(d.on_utterance("r1", "물통 줘", Intent("unknown"))) == ["물 맞나요?"]
    d = dialog()
    assert says(d.on_utterance("r1", "목이 마르네", Intent("unknown"))) == ["다시 말씀해 주세요"]


def test_undo_without_anything_done():
    assert says(dialog().on_utterance("r1", "되돌려줘")) == ["되돌릴 것이 없어요"]


def test_new_sentences_have_no_stop_words():
    assert not any(classify(t) for t in (fsm.ASK_NAME, "물, 휴지 중에 어느 것을 드릴까요?", "되돌릴 것이 없어요"))
