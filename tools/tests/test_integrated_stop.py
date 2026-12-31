"""화면의 [멈춤] 뒤: 하던 일만 취소하고 다음 일을 받는다 (integrated/session.py cancel). 가짜 팔. 로봇을 움직이지 않는다."""
from types import SimpleNamespace as N

import numpy as np
import pytest

from test_integrated import rig  # noqa: F401  (integrated를 찾게 먼저)
from integrated import session, voice

SCREEN = voice.Screen.STOPPED


class Link:
    """환자 화면 자리. says: 차례로 들어오는 말. 다 떨어지면 q."""
    def __init__(self, says=()):
        self.says, self.by_screen, self.shown, self.held = list(says), False, [], 0
        self.why, self.soon, self.mark = lambda: "", lambda text, s: True, lambda: None
        self.aloud = self.speak = lambda text: None

    def hear(self, prompt):
        return self.says.pop(0) if self.says else ("q", False)

    def show(self, item="", step="", result="idle", reason=""):
        self.shown.append((step, result, reason))

    def holds(self):
        self.held += 1


def make(r, says=(), why=SCREEN, by_screen=True, width=None):
    """첫 일은 홈에서 벗어난 자리에서 why로 멈춘다. 그다음 일은 된다."""
    link, did = Link(says), []
    s = session.Session(r.w, r.do.act, r.do.cfgs, r.table, r.do, r.do.watch, r.said.append, lambda t: "", 20,
                        card=N(name=lambda: "", refuse=lambda n: "", patient=lambda: "", record=lambda *a: ""), screen=link)

    def pull():
        did.append(session.rt.at_home(r.w, r.do.act))
        if len(did) > 1:
            return "done", ""
        r.w.q = np.asarray(r.w.joints()) + np.radians([8, 0, 0, 0, 0, 0])
        link.by_screen = by_screen
        if width:
            r.w.width = lambda: width
        return "halted", why
    r.do.pull = pull
    return N(s=s, link=link, did=did)


PICK = ("휴지 줘", "screen")


def test_after_stop_on_the_screen_the_next_pick_starts_from_home(rig):  # noqa: F811
    r = rig()
    t = make(r, [PICK, PICK])
    assert t.s.run() == 0 and t.did == [True, True]
    assert ("", "cancelled", "화면 정지") in t.link.shown and t.link.shown[-1][1] == "done"


def test_the_arm_does_not_move_by_itself_after_the_stop(rig):  # noqa: F811
    r = rig()
    t = make(r, [PICK])
    assert t.s.run() == 0 and not session.rt.at_home(r.w, r.do.act)


@pytest.mark.parametrize("why,by_screen", [("무언가에 닿은 것 같아요 (31.0N)", True), ("사람이 말로 멈춤", False)])
def test_any_other_stop_keeps_the_program_and_asks_before_going_home(rig, why, by_screen):  # noqa: F811
    """오류로 멈춰도 프로그램은 꺼지지 않는다 (2026-12-30 사용자). 팔은 옆 사람이 확인한 뒤에만 다시 움직인다."""
    r, asked = rig(), []
    t = make(r, [PICK, PICK, PICK], why, by_screen)
    t.link.confirm = lambda text: asked.append(text) or len(asked) > 1       # 아니오, 예
    assert t.s.run() == 0 and t.did == [True, True] and len(asked) == 2


def test_the_arm_stays_when_nobody_confirms(rig):  # noqa: F811
    r = rig()
    t = make(r, [PICK, PICK], "무언가에 닿은 것 같아요 (31.0N)", False)
    t.link.confirm = lambda text: False
    assert t.s.run() == 0 and len(t.did) == 1 and not session.rt.at_home(r.w, r.do.act)


@pytest.mark.parametrize("why,lost", [("사람이 멈춤", False), ("음성이 끊겨 멈추라는 말을 들을 수 없음", True)])
def test_ctrl_c_and_a_lost_voice_still_end_the_program(rig, why, lost):  # noqa: F811
    t = make(rig(), [PICK, PICK], why, False)
    t.link.lost = lambda: lost
    assert t.s.run() == 1 and len(t.did) == 1


def test_an_unexpected_error_stops_the_arm_and_keeps_the_program(rig):  # noqa: F811
    """'Number of samples, -15, must be non-negative.'로 프로그램이 꺼졌다 (실물 2026-12-30)."""
    r = rig()
    t, stopped = make(r, [PICK, PICK]), []
    t.link.confirm = lambda text: True
    ok, stop = r.do.pull, r.w.stop

    def boom():
        r.do.pull = lambda: ("done", "")
        raise ValueError("Number of samples, -15, must be non-negative.")
    r.do.pull, r.w.stop = boom, lambda: stopped.append(1) or stop()
    assert t.s.run() == 0 and stopped and t.link.shown[-1][1] == "done"


def test_a_stop_that_is_not_confirmed_ends_the_program(rig):  # noqa: F811
    r = rig()
    t = make(r, [PICK, PICK])

    def stop():
        raise RuntimeError("정지가 확인되지 않습니다")
    r.w.stop = stop
    assert t.s.run() == 1 and len(t.did) == 1


def test_a_held_thing_is_let_go_only_by_the_button(rig):  # noqa: F811
    r = rig()
    t, opened = make(r, [PICK, PICK, ("놓기", True), ("저장", False)], width=0.062), []
    r.w.open_gripper = lambda: opened.append(1) or setattr(r.w, "width", lambda: 0.1)
    was = None
    assert t.s.run() == 0 and len(t.did) == 1 and t.s.held and not opened and t.link.held >= 2
    was = np.array(r.w.joints())
    assert t.s.once("놓기", "screen") is True and opened == [1] and not t.s.held and np.allclose(r.w.joints(), was)
    assert t.s.once(*PICK) is True and t.did == [True, True]


def test_let_go_does_nothing_when_nothing_is_held(rig):  # noqa: F811
    r = rig()
    t, opened = make(r), []
    r.w.open_gripper = lambda: opened.append(1)
    assert t.s.once("놓기", "screen") is True and not opened


def test_when_home_cannot_be_reached_the_arm_stays_and_the_program_too(rig, monkeypatch):  # noqa: F811
    r = rig()
    t = make(r, [PICK, PICK])
    home, n = r.do.home, []
    monkeypatch.setattr(r.do, "home", lambda *a: n.append(1) or (home() if len(n) == 1 else "길이 막힘"))
    assert t.s.run() == 0 and len(t.did) == 1 and t.s.away


def test_who_stopped_it():
    """화면의 [멈춤]만 by_screen이다. "아파"는 화면에서 와도 아니다."""
    s = object.__new__(voice.Voice)
    s.__dict__.update(busy=False, watch=None, marked=0.0, beat=float("inf"), speak=lambda text: None)
    for source, kind, want, why in (("screen", 0, True, SCREEN), ("voice", 0, False, "사람이 말로 멈춤"), ("screen", 1, False, "사람이 말로 멈춤")):
        s._stop(N(source=source, kind=kind, EMERGENCY=1))
        assert (s.by_screen, s.why()) == (want, why)


def test_a_box_beyond_the_desk_is_left_out_and_said(rig, monkeypatch):  # noqa: F811
    """책상 끝 너머, 책상보다 15cm 낮은 휴지 갑 (앞 98cm, 실물 2026-12-30). 높이가 음수라 모델 사진을 지우는 계산이 깨졌다."""
    from dataclasses import replace
    from integrated import table as desk
    r, real = rig(), desk.sp.table_of
    monkeypatch.setattr(desk.sp, "table_of", lambda found, *a, **k: [replace(o, x=0.977, top_z=-0.15) if found[0].label == "tissue_box" else o for o in real(found, *a, **k)])
    r.table.survey(["휴지"], ways=False)
    assert r.table.boxes == [] and r.table.away == {"tissue_box"} and r.table.got["cup"]
    assert r.do._pull() == ("refused", "휴지 갑이 책상 밖에 있어요. 책상 위로 옮겨 주세요") and session.rt.at_home(r.w, r.do.act)


@pytest.mark.parametrize("where,code", [("home", 0), ("away", 1)])
def test_one_ctrl_c_during_a_job_ends_the_program(rig, where, code):  # noqa: F811
    """일이 "안 됨"으로 끝나면 프로그램이 다시 말을 기다려 Ctrl+C를 두 번 눌러야 했다 (2026-12-30 사용자)."""
    r = rig()
    t, n = make(r, [PICK, PICK]), []

    def pull():
        n.append(1)
        t.s.watch.why = "사람이 멈춤"
        if where == "away":
            r.w.q = np.asarray(r.w.joints()) + np.radians([8, 0, 0, 0, 0, 0])
        return ("refused", "사람이 멈춤") if where == "home" else ("halted", "사람이 멈춤")
    r.do.pull = pull
    assert t.s.run() == code and n == [1]
