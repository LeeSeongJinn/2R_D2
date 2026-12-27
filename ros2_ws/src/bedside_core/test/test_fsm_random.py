"""대화 상태기계에 사건을 아무 순서로나 넣는다. 승낙 없이 출발하거나 정지 중에 출발하거나, 카드에 어긋나게 주거나, 끝나지 않는 상태가 없어야 한다."""
import random
from datetime import datetime

import pytest

from bedside_core.dialog import fsm
from bedside_core.dialog.commands import wants_undo
from bedside_core.dialog.emergency_words import classify, compact
from bedside_core.llm.fake import FakeLLM
from bedside_core.safety.patient import Card, Item, check_delivery

ITEMS = {"water": Item("water", ("물", "물통"), "drink", 200, ()), "tissue": Item("tissue", ("휴지",), "none", 0, ()),
         "charger": Item("charger", ("충전기",), "none", 0, ()), "tissue_box": Item("tissue_box", ("휴지 상자",), "none", 0, ())}
SAY = ("물 줘", "휴지 줘", "휴지 상자 가까이 놔줘", "충전기 줘", "아니", "취소", "되돌려줘", "저거 줘", "간호사 불러줘", "뭐라고", "물 말고 휴지", "그래 물 줘", "주스 줘")
GAZE = dict(window_s=4.0, min_dwell_s=1.0, ratio=2.0, max_gap_s=0.5)


class Store:
    record_failed = False

    def __init__(self):
        self.used, self.npo, self.down = 0, False, False

    def items(self):
        return {} if self.down else ITEMS

    def card(self):
        return None if self.down else Card("p", self.npo, "normal", True, 600, (), datetime.now())

    def used_ml(self, now):
        return None if self.down else self.used

    def record_intake(self, label, ml, now):
        if self.down:
            raise OSError("기록 못 함")
        self.used += ml


def run(seed: int) -> int:
    """대화 하나. 출발한 횟수."""
    r, t, st = random.Random(seed), [0.0], Store()
    d = fsm.Dialog(FakeLLM(), st, 10, lambda: t[0], gaze=GAZE, movable=("tissue_box",), search=("water", "charger"))
    d.on_objects([fsm.Obj("1", "water", 0.9), fsm.Obj("2", "tissue", 0.9)])
    goal, sent = None, 0
    for k in range(60):
        t[0] += r.choice((0.05, 0.3, 1, 5, 11)) if r.random() < 0.3 else 0.02
        before, text, acts = d.state, "", []
        what = "say" if before == fsm.CONFIRMING and r.random() < 0.6 else r.choice(("say", "say", "say", "see", "see", "gaze", "tick", "look", "done", "done", "undo", "card", "db", "stop", "release"))
        if what == "say":
            text = "응" if r.random() < 0.4 else r.choice(SAY)
            acts = d.on_utterance(f"r{k}", text)
        elif what == "see":
            acts = d.on_objects([fsm.Obj(str(i), n, r.random()) for i, n in enumerate(r.sample(list(ITEMS), r.randint(0, 4)))])
        elif what == "gaze":
            for _ in range(12):
                t[0] += 0.1
                d.on_gaze("water")
        elif what == "tick":
            acts = d.tick()
        elif what == "look":
            acts = d.on_look_done(r.random() < 0.7)
        elif what == "done" and goal:
            ok = r.random() < 0.5
            gone, used = ok or r.random() < 0.3, st.used
            gone = gone and goal.destination != fsm.ORIGIN
            acts = d.on_deliver_done(ok, "" if ok else r.choice(("거부됨", "정지", "집지 못함. 직원을 불러 주세요")), gone)
            assert st.used - used == (200 if gone and goal.label == "water" and not st.down else 0)
            goal = None
        elif what == "undo":
            d.on_undoable(*r.choice((("", ""), ("7", "물통"))))
        elif what == "card":
            st.npo = not st.npo
        elif what == "db":
            st.down = r.random() < 0.3
        elif what == "stop" and r.random() < 0.5:
            acts = d.on_emergency(r.choice(("STOP", "EMERGENCY")), f"e{k}", "")
        elif what == "release" and goal is None:
            acts = d.on_released()
        for a in acts:
            if isinstance(a, fsm.Say):
                assert classify(a.text) is None, a.text
            if isinstance(a, fsm.Deliver):
                assert goal is None and before == fsm.CONFIRMING and (fsm.agrees(text, ITEMS[a.label].names if a.label in ITEMS else ()) or wants_undo(text))
                if a.destination != fsm.ORIGIN:
                    assert not check_delivery(st.card(), ITEMS[a.label], st.used_ml(None), datetime.now(), 12).reason
                goal, sent = a, sent + 1
        assert d.state != fsm.DELIVERING or goal
    if goal:
        d.on_deliver_done(True, "")
    d.on_released()
    t[0] += 20
    d.on_look_done(False)
    d.tick()
    assert d.state == fsm.IDLE
    return sent


@pytest.mark.parametrize("first", range(0, 2000, 500))
def test_nothing_goes_wrong_in_any_order(first):
    assert sum(run(s) for s in range(first, first + 500)) > 50
