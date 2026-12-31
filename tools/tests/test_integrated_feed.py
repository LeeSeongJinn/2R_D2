"""과자 먹여주기와 화면에서 확인하기 (integrated/feeding.py, voice.confirm). 진짜 Feeder와 가짜 팔. 로봇을 움직이지 않는다."""
import copy
import queue
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as N

import numpy as np
import pytest

from test_integrated_plug import Watch
from integrated import feeding, plugging, session, voice
from bedside_core.safety import body
from bedside_robot.act_mock import MockJointArm
from bedside_robot.feeding.run import Feeder

ACT = feeding.rp.load_config(feeding.rp.config_path(feeding.ROOT, "act.yaml"))
MOUTH = N(point=np.array([1.155, 0.0, 0.60]), facing=np.array([-1.0, 0.0, 0.0]))


@pytest.fixture
def table(monkeypatch, tmp_path):
    """접시의 과자와 앞에 앉은 사람. bite: 기다린 지 이만큼 뒤에 문다."""
    monkeypatch.setattr(feeding, "MARK", tmp_path / "open")
    real = feeding.path.settings

    def quick(*a):
        c = copy.deepcopy(real(*a))
        c["approved"] = make.approved
        c["loop"].update(poll_s=0.002, start_wait_s=0.02)
        c["find"].update(wait_s=0.0, tell_s=0.0)
        for s in (c["speed"], c["speed"]["low"]):
            s["tip_max"] = 1e9
        return c
    monkeypatch.setattr(feeding.path, "settings", quick)

    def make(answer=lambda t: True, seen=None, bite=0.02, fixed=None):
        arm, watch, asked, steps = MockJointArm(ACT["start_joints"], held_width=0.010, fast=600.0), Watch(), [], []
        link = N(full=False)
        desk = N(got={"charger": [], **(seen or {})}, survey=lambda *a, **k: [], fixed=fixed or [], stood=lambda s: [], boxes=(seen or {}).get("tissue_box", []))
        build = lambda c: Feeder(arm, c, lambda: MOUTH, mock=True, bite=lambda t: t > bite, find=lambda: (0.44, -0.01, 10.0, {"at": [0.44, -0.01], "radius": 0.09, "top": 0.0}), scan=True)  # noqa: E731
        f = feeding.Feeding(arm, ACT, None, desk, watch, lambda t: None, steps.append, lambda t: asked.append(t) or answer(t), link, build)
        return N(f=f, arm=arm, watch=watch, asked=asked, steps=steps, link=link)
    make.approved = True
    return make


def home(t):
    return feeding.rt.at_home(t.arm, ACT)


def test_it_feeds_and_every_step_has_words_on_the_screen(table):
    t = table()
    assert t.f.do()[0] == "done" and home(t) and not feeding.MARK.exists() and not t.f.standing
    order = list(dict.fromkeys(t.steps))
    assert order == ["find", "pick", "face", "eat", "back"]
    assert t.asked == []                                          # 묻지 않는다 (2026-12-31 사용자)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from backend.app.state import JOBS
    assert set(order) | {"feed_check", "back_check"} == set(JOBS["feed"]["says"])


def test_nothing_moves_before_approval_or_without_a_way(table):
    cup = {"cup": [body.Post("컵", 0.45, -0.05, 0.04, 0.0, 0.10, round=True)]}
    wall = [body.Post("고정대", 0.44, 0.03, 0.03, 0.0, 0.20, 0.03)]      # 늘 있는 것은 길에서 피하고, 길이 없으면 집기 전에 그만둔다
    stopped = table()
    stopped.watch.why = "사람이 말로 멈춤"
    for t, why in ((table(seen=cup), "컵"), (table(fixed=wall), ""), (stopped, plugging.QUIT)):
        result, said = t.f.do()                                 # missed: 과자를 보러 갔다가 집지 않고 돌아옴
        assert result in ("refused", "missed") and why in said and t.arm.grips == [] and home(t) and not feeding.MARK.exists()
    table.approved = False
    t = table()
    assert t.f.do()[0] == "refused" and t.asked == [] and home(t)


def test_the_snack_itself_may_look_like_a_charger(table):
    post = lambda x: {"charger": [body.Post("충전기", x, -0.05, 0.02, 0.0, 0.05)]}  # noqa: E731
    assert table(seen=post(0.45)).f.do()[0] == "done"
    f = table(seen=post(0.70)).f
    assert f.do()[0] == "done" and [o.x for o in f.c["others"]] == [0.70]      # 접시 자리 밖의 진짜 충전기는 피해 간다


def test_it_feeds_around_other_things_and_refuses_when_they_block(table):
    far = {"cup": [body.Post("컵", 0.70, -0.30, 0.04, 0.0, 0.10, round=True)], "bottle": [body.Post("병", 0.60, -0.22, 0.033, 0.0, 0.20, round=True)]}
    t = table(seen=far)
    assert t.f.do()[0] == "done" and home(t)
    t = table(seen={"tissue_box": [body.Post("휴지 갑", 0.52, -0.01, 0.06, 0.0, 0.25, 0.04)]})
    result, why = t.f.do()
    assert result in ("refused", "missed") and "휴지 갑" in why and t.arm.grips == [] and home(t)


def test_enough_puts_the_snack_back(table):
    t = table(bite=1e9)
    t.f.show = lambda step: step == "eat" and threading.Timer(0.05, setattr, (t.link, "full", True)).start()
    assert t.f.do()[0] == "missed" and t.link.full and home(t) and t.arm.grips == ["close", "open"]


def stopped_at_the_mouth(t):
    t.f.show = lambda step: t.steps.append(step) or step == "eat" and setattr(t.watch, "why", voice.Screen.STOPPED)
    return t.f.do()


def test_after_a_stop_it_stays_until_a_person_says_yes(table):
    ok = [False]
    t = table(answer=lambda q: ok[0], bite=1e9)
    assert stopped_at_the_mouth(t) == ("halted", voice.Screen.STOPPED) and t.f.standing and feeding.MARK.exists()
    was, t.watch.why = np.array(t.arm.joints()), ""
    assert not t.f.recover() and t.f.no and np.allclose(t.arm.joints(), was)
    ok[0] = True
    assert t.f.recover() and home(t) and not feeding.MARK.exists() and t.arm.grips == ["close", "open"]


# --- 대화 ---
class Link:
    def __init__(self):
        self.shown, self.by_screen, self.full, self.marks = [], True, False, 0
        self.why, self.speak, self.busy, self.said = lambda: "", lambda t: None, False, ("q", False)
        self.soon = lambda text, s: True

    def show(self, item="", step="", result="idle", reason=""):
        self.shown.append((item, step, result))

    def mark(self):
        self.marks += 1


def talk(t, refuse=""):
    s = session.Session(t.arm, ACT, {}, None, N(home=lambda: "", _use=lambda *a: None), t.watch, lambda x: None, lambda x: "", 20,
                        card=N(name=lambda: "", refuse=lambda n: refuse, note=lambda n: " 성분 모름"), screen=Link(), feeder=t.f)
    t.f.show = lambda step: s.show("과자", step, "running")
    return s


def test_pressing_the_tile_feeds_after_the_card(table):
    t = table()
    s = talk(t, "성분이 확인되지 않았어요")
    assert s.once("과자 줘", "screen") is True and t.asked == [] and s.link.shown[-1] == ("feed", "safety", "refused")
    s = talk(t)
    assert s.once("과자 줘", "screen") is True and s.ok and s.link.shown[-1] == ("feed", "done", "done")
    assert t.asked == []


def test_the_stop_button_while_feeding_waits_for_a_person_then_goes_on(table):
    ok = iter([False, False, True, True])                           # 아니오, 아니오, 물러나기, 그리퍼 열기
    t = table(answer=lambda q: next(ok), bite=1e9)
    s = talk(t)
    show = t.f.show
    t.f.show = lambda step: show(step) or step == "eat" and setattr(t.watch, "why", voice.Screen.STOPPED)
    assert s.once("과자 줘", "screen") is False and not home(t)
    assert s.cancel() and home(t) and not s.away and len(t.asked) == 4


def test_a_spoken_stop_while_feeding_leaves_the_arm_and_restart_asks(table):
    t = table(bite=1e9)
    s = talk(t)
    s.link.by_screen = False
    show = t.f.show
    t.f.show = lambda step: show(step) or step == "eat" and setattr(t.watch, "why", "사람이 말로 멈춤")
    assert s.once("과자 줘", "screen") is False and not home(t)
    again, was = talk(t), np.array(t.arm.joints())
    t.arm.width = lambda: 0.1                                       # 쥔 것이 없을 때만 간다
    again.jobs.home = lambda: "5번 관절이 배운 범위를 벗어나요"          # 휴지·컵 기준으로는 늘 거부한다 (실물 2026-12-30)
    again.link.confirm = lambda text: False
    assert again.homeward() is False and np.allclose(t.arm.joints(), was) and feeding.MARK.exists()
    again.link.confirm = lambda text: True
    assert again.homeward() is True and home(t) and not feeding.MARK.exists() and t.arm.grips == ["close"]      # 쥔 과자는 놓지 않는다


@pytest.mark.parametrize("said", ["과자 줘", "과자", "과자 먹여 줘", "간식 먹고 싶어", "막대과자 주세요"])
def test_asking_for_a_snack(said):
    assert voice.feeds(said) and voice.wanted(said) == []


@pytest.mark.parametrize("said", ["과자 먹었어?", "과자 필요 없어", "과자 말고", "컵 줘", ""])
def test_not_asking_for_a_snack(said):
    assert not voice.feeds(said)


def test_a_snack_and_another_thing_do_neither(table):
    t = table()
    assert talk(t).once("과자랑 물 줘", "screen") is True and t.asked == [] and t.arm.grips == []


# --- 화면에서 확인하기 ---
@pytest.fixture
def ear(monkeypatch):
    monkeypatch.setattr(sys, "stdin", N(isatty=lambda: False))
    s = object.__new__(voice.Screen)
    s.__dict__.update(heard=queue.Queue(), answers=queue.Queue(), busy=True, stopped=float("-inf"), marked=float("-inf"), by_screen=False, watch=None,
                      task={"request_id": "", "step": "plug_check", "result": "running", "item": "plug", "reason": ""})
    return s


def asking(ear, *what):
    """묻는 동안 차례로 온 것들. confirm의 답."""
    def go():
        while not ear.task["reason"]:
            time.sleep(0.005)
        for f in what:
            f()
            time.sleep(0.08)
    threading.Thread(target=go, daemon=True).start()
    return ear.confirm("누를까요? (기울었으면 q)")


def test_only_the_button_for_this_question_counts(ear):
    ear.asked = 4
    seen = []
    assert asking(ear, lambda: seen.append(ear.task["reason"]), lambda: ear._hear("확인 4", "screen"), lambda: ear._hear("확인 5"), lambda: ear._hear("응"), lambda: ear._hear("아니오 5", "screen")) is False
    assert seen == ["5\n누를까요? (기울었으면 [아니오])"] and ear.task["reason"] == ""
    assert asking(ear, lambda: ear._hear("확인 6", "screen")) is True


def test_an_early_press_does_not_answer_the_next_question(ear):
    ear.answers.put((1, True))
    assert asking(ear, lambda: ear._hear("아니오 1", "screen")) is False


def test_a_stop_while_asking_is_a_no(ear):
    assert asking(ear, lambda: ear._stop(N(source="screen", kind=0, EMERGENCY=1))) is False


def test_enough_is_heard_only_in_front_of_the_mouth(ear):
    ear._hear("다 먹었어", "screen")
    assert not ear.full
    ear.task["step"] = "eat"
    ear._hear("다 먹었어", "screen")
    assert ear.full
