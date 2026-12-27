"""휴지 상자를 환자 쪽으로 밀고 도로 밀어 놓기. 가짜 팔과 만들어 낸 그림만 쓴다. 장비를 안 움직인다."""
import threading

import numpy as np
import pytest
from test_clutter import fs, ft, station
from test_fetch_server import keep_polling, service, wait_idle

from bedside_robot import push

BOX = fs.thing_config("tissue_box", moves=False)["things"]["tissue_box"]
TO, NEAR = BOX["push"]["to"], BOX["push"]["near"]


def shove(st, goal=TO, watch=lambda: "", **kw):
    said = []
    out = ft.slide(st, goal, watch, said.append, lambda s: None, **kw)
    return out, said


@pytest.mark.parametrize("x, y, yaw", ((0.45, 0.06, 0.2), (0.42, 0.14, 1.0), (0.50, 0.0, 0.7), (0.41, -0.05, 1.4)))
@pytest.mark.parametrize("swerve", (0.0, 1.0))
def test_the_box_reaches_the_patient_side_and_comes_back(x, y, yaw, swerve):
    """swerve: 1m 미는 동안 상자가 1rad 돌아가는 미끄러운 테이블."""
    st, w, _ = station("tissue_box", {"tissue_box": (x, y, yaw)})
    w.swerve, seen = swerve, []
    (state, text), _ = shove(st, note=lambda spot, scene: seen.append(spot))
    b = w.bodies[0]
    assert state == "handed", text
    assert push.off((b.x, b.y), TO) <= NEAR + 0.005 and len(seen) == 1 and np.hypot(seen[0].x - x, seen[0].y - y) < 0.01
    assert w.grips[-1] == "open" and np.abs(w.joints() - st.cfg["start_joints"]).max() < 0.01
    (state, text), _ = shove(st, ft.around(seen[0], 0.015), done=("returned", "제자리"))
    assert state == "returned", text
    assert np.hypot(b.x - x, b.y - y) < 0.045


def test_already_there_means_no_command():
    st, w, _ = station("tissue_box", {"tissue_box": (0.45, -0.20, 0.0)})
    (state, text), _ = shove(st)
    assert state == "already" and not w.log and not w.grips, text


def test_a_stuck_box_stops_the_arm():
    st, w, _ = station("tissue_box", {"tissue_box": (0.45, 0.06, 0.2)})
    w.stuck = True
    (state, text), _ = shove(st)
    assert state == "halted" and "닿은 것 같아요" in text, text
    assert not w.moving() and w.stops >= 1 and "open" not in w.grips


def test_something_between_closed_fingers_stops_before_moving():
    st, w, _ = station("tissue_box", {"tissue_box": (0.45, 0.06, 0.2)})
    real = w.width
    w.width = lambda: 0.03 if w.grips and w.grips[-1] == "close" else real()
    (state, text), _ = shove(st)
    assert state == "halted" and "닫히지" in text and not w.log


def test_a_box_that_did_not_follow_is_reported():
    st, w, _ = station("tissue_box", {"tissue_box": (0.45, 0.06, 0.2)})
    w._shove = lambda p: None                              # 손가락이 상자를 스쳐 지나갔다
    (state, text), _ = shove(st)
    assert state == "missed" and "생각과 다르게" in text and "직원" in text


def test_it_does_not_start_when_it_cannot_finish():
    st, w, _ = station("tissue_box", {"tissue_box": (0.42, 0.14, 1.0)})
    st.thing["push"] = {**st.thing["push"], "tries": 1}
    (state, text), _ = shove(st)
    assert state == "refused" and not w.log and not w.grips, text


def test_no_way_home_after_a_push_says_why(monkeypatch):
    """민 뒤에 홈으로 갈 길이 없으면 그 이유를 말하고 선다. 전에는 이유 글자를 길로 알고 오류가 났다 (2026-12-25 코드 점검)."""
    st, w, _ = station("tissue_box", {"tissue_box": (0.45, 0.06, 0.2)})
    real = push.home_paths
    monkeypatch.setattr(push, "home_paths", lambda now, cfg: "여기서는 위로 올라갈 수 없어요" if w.log else real(now, cfg))
    (state, text), _ = shove(st)
    assert state == "halted" and "올라갈 수 없어요" in text and "직원" in text, text
    assert not w.moving() and w.stops >= 1 and "open" not in w.grips


def test_stop_while_pushing():
    st, w, _ = station("tissue_box", {"tissue_box": (0.45, 0.06, 0.2)})
    (state, text), said = shove(st, watch=lambda: "멈춰 달라고 했어요" if w.hit else "")
    assert state == "halted" and "멈춰" in text and "open" not in w.grips


@pytest.mark.parametrize("cup", ((0.47, -0.17), (0.47, -0.08), (0.42, 0.18)))
def test_other_things_are_never_pushed(cup):
    """목표 자리, 가는 길, 손이 내려갈 자리에 있는 컵."""
    st, w, _ = station("tissue_box", {"tissue_box": (0.45, 0.05, 0.1), "cup": cup})
    (state, text), _ = shove(st)
    c, b = w.bodies[1], w.bodies[0]
    assert np.hypot(c.x - cup[0], c.y - cup[1]) < 0.002, text
    assert np.hypot(b.x - c.x, b.y - c.y) > 0.06 + 0.03
    assert state in ("handed", "refused", "missed"), text


def test_server_pushes_and_undoes_and_tells_where_the_box_front_is(monkeypatch):
    svc, b = service()
    fronts, run = [], push.PushRun.go

    def go(self):
        old = self._leg

        def leg(name, *a, **kw):
            if name in ("push", "off"):
                fronts.append((name, getattr(self.arm, "front", None)))
            return old(name, *a, **kw)
        self._leg = leg
        return run(self)
    monkeypatch.setattr(push.PushRun, "go", go)
    done = threading.Event()
    keep_polling(svc, done)
    assert svc.fetch("휴지 상자")[0] == 202
    st = wait_idle(svc, 60)
    assert st["result"] == "handed" and st["undo"]["name"] == "휴지 상자", st
    assert all((f is not None) == (n == "push") for n, f in fronts) and fronts
    svc.undo()
    st = wait_idle(svc, 60)
    done.set()
    assert st["result"] == "returned" and st["undo"] is None, st


def test_the_front_of_the_box_is_part_of_the_way_ahead():
    st, w, cfg = station("tissue_box", {"tissue_box": (0.45, 0.06, 0.2)})
    before = fs.where(w, cfg["limits"]["links"])["ahead"]
    w.front = [0.4, -0.2, 0.06]
    assert fs.where(w, cfg["limits"]["links"])["ahead"] == [*before, [0.4, -0.2, 0.06]]


def test_a_person_approved_the_push_for_the_real_arm():
    assert BOX["approved"] is True and BOX["push"]["force_n"] == 10          # 사용자 승인 2026-12-27. 힘을 바꾸면 다시 승인받는다
    fs.thing_config("tissue_box", moves=True)


def test_the_card_covers_the_box_too(tmp_path):
    import card_gate
    gate = card_gate.make_gate(fs.ROOT, "mock", fs.load_config(fs.config_path(fs.ROOT, "act.yaml")))
    assert gate.labels["tissue_box"] == "tissue" and gate.labels["bottle"] == "water"
