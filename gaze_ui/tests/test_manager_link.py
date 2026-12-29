"""시선 화면 → manager 연결부. ROS 없이."""
import os
import sys
import threading

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "web"))

import flow as fl  # noqa: E402
from manager_link import ManagerLink, domain, screen_lost  # noqa: E402

NAMES = {"휴지": "tissue", "컵": "cup", "물통": "water"}


class Rig:
    def __init__(self):
        self.now, self.said, self.halts = 100.0, [], 0
        self.link = ManagerLink(NAMES, lambda text, rid: self.said.append((text, rid)), self.halt, lambda: (True, ""), clock=lambda: self.now)
        self.robot()
        self.task()

    def halt(self):
        self.halts += 1

    def robot(self, stopped=False, needs_release=False, phase="", reason=""):
        self.link.on_robot(stopped, needs_release, phase, reason)

    def task(self, rid="", step="", result="idle", item="", reason=""):
        self.link.on_task(rid, step, result, item, reason)

    def fetch(self, name="컵"):
        out = self.link.fetch(name)
        return out, (self.said[-1][1] if self.said else "")

    def texts(self):
        return [t for t, _ in self.said]


def test_fetch_is_an_utterance_and_yes_only_for_our_question():
    r = Rig()
    out, rid = r.fetch()
    assert out["accepted"] and r.texts() == ["컵 줘"]
    r.task("other", "confirm", "running", "cup")           # 남의 요청의 확인
    assert r.texts() == ["컵 줘"]
    r.task(rid, "confirm", "running", "cup")
    r.task(rid, "confirm", "running", "cup")               # 0.5초마다 다시 온다
    assert r.texts() == ["컵 줘", "응"]


def test_never_says_yes_to_another_item():
    r = Rig()
    _, rid = r.fetch()
    r.task(rid, "confirm", "running", "water")
    assert "응" not in r.texts() and r.link.state()["result"] == "refused"


def test_states_follow_manager_and_robot():
    r = Rig()
    _, rid = r.fetch()
    r.task(rid, "grasp", "running", "cup")
    r.robot(phase="집기")
    assert r.link.state()["state"] == "working"
    r.robot(phase="건네기")
    assert r.link.state()["state"] == "handover"
    r.task(rid, "done", "done", "cup")
    s = r.link.state()
    assert (s["state"], s["result"]) == ("idle", "handed")


def test_refusal_keeps_the_reason():
    r = Rig()
    _, rid = r.fetch()
    r.task(rid, "safety", "refused", "cup", "금식 중이에요")
    s = r.link.state()
    assert (s["result"], s["message"]) == ("refused", "금식 중이에요")


def test_no_answer_from_manager_is_a_refusal():
    r = Rig()
    r.fetch()
    r.now += 9
    r.robot(), r.task()
    assert r.link.state()["result"] == "refused"


def test_voice_request_in_the_middle_ends_ours_without_yes():
    r = Rig()
    _, rid = r.fetch()
    r.task(rid, "find", "running", "cup")
    r.task("voice", "confirm", "running", "cup")
    assert "응" not in r.texts() and r.link.state()["result"] == "failed"


def test_busy_manager_blocks_a_new_fetch():
    r = Rig()
    r.task("voice", "grasp", "running", "water")
    assert r.link.state()["state"] == "working"
    assert not r.link.fetch("컵")["accepted"] and r.said == []


def test_unknown_thing_sends_nothing():
    r = Rig()
    assert not r.link.fetch("물 따르기")["accepted"] and r.said == []


def test_stop_and_stopped_robot():
    r = Rig()
    assert r.link.stop()["ok"] and r.halts == 1
    r.robot(stopped=True, needs_release=True, reason="화면 정지")
    assert r.link.state()["state"] == "stopped"


def test_silence_disconnects_and_halts_our_job_once():
    r = Rig()
    r.fetch()
    r.now += 3
    assert r.link.state()["connected"] is False
    r.link.state()
    assert r.halts == 1


def test_screen_lost():
    assert screen_lost("run", page_at=10.0, now=13.1)
    assert not screen_lost("run", page_at=10.0, now=12.9)
    assert not screen_lost("select", page_at=10.0, now=20.0)


def test_stopped_job_is_over_after_release():
    r = Rig()
    _, rid = r.fetch()
    r.task(rid, "grasp", "running", "cup")
    r.task(rid, "grasp", "stopped", "cup", "화면 멈춤")
    r.robot(stopped=True, needs_release=True)
    assert r.link.state()["state"] == "stopped"
    r.robot(), r.task()                                    # 정지 해제 뒤
    r.link.state()
    assert r.link.state()["state"] == "idle"
    assert r.link.fetch("컵")["accepted"]


def test_stop_says_when_the_robot_cannot_hear_it():
    r = Rig()
    r.now += 3
    out = r.link.stop()
    assert r.halts == 1 and not out["ok"]                  # 보내기는 한다


@pytest.mark.parametrize("state", [fl.IDLE, fl.SELECT, fl.CONFIRM, fl.DONE, fl.RUN])
def test_stop_button_reaches_the_robot_in_every_screen_state_once(state):
    r = Rig()
    flow = fl.Flow.__new__(fl.Flow)
    flow.lock, flow.robot, flow.state = threading.RLock(), r.link, state
    flow._end = flow._set = lambda *a: None
    flow.stop()
    assert r.halts == 1


def test_domain_is_the_robot_one_unless_given():
    assert domain({}) == "60"
    assert domain({"ROS_DOMAIN_ID": ""}) == "60"
    assert domain({"ROS_DOMAIN_ID": "77"}) == "77"
