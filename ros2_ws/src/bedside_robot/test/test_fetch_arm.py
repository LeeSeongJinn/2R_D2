"""robot 노드 → 로봇 서버(모의)까지. 가짜 팔이다. 환자 카드, 사람 감시, 정지는 robot 노드가 그대로 지킨다.

한 프로세스에서 사진을 그리면 신호가 늦어져 감시 끊김으로 멈춘다. 그래서 여기서는 사진이 없는 휴지 뽑기로 돌리고, 병은 bringup 시험에서 서버를 따로 띄워 본다.
"""
import copy
import json
import math
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("bedside_interfaces")
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/act"))
import fetch_server as fs                                                # noqa: E402
from test_robot_node import ROOT, Rig, config_path, load_config          # noqa: E402

from bedside_interfaces.action import Deliver                            # noqa: E402
from bedside_interfaces.msg import Emergency, RobotStatus                # noqa: E402
from bedside_robot.fetch_arm import FetchArm                             # noqa: E402

TAKE = (0.50, -0.25, 0.30)                    # 건네줄 곳 근처


class FetchRig(Rig):
    def __init__(self, tmp_path, lift_s=0.3, **link):
        act = load_config(config_path(ROOT, "act.yaml"))
        act["fetch"]["mock"].update(fast=60.0, lift_s=lift_s)
        act["give"].update(after_open_s=0.1, clear_s=8.0)
        self.back = fs.MockBackend(act)
        self.svc = fs.FetchService(act, self.back)
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), fs.make_handler(self.svc, "t"))
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        super().__init__(tmp_path)
        c = copy.deepcopy(self.node.cfg["fetch_link"])
        c.update(url=f"http://127.0.0.1:{self.http.server_port}", poll_s=0.03, items={"water": "휴지"}, **link)
        # 이 시험에서만 늘린다. 서버와 노드가 한 프로세스라 서로 밀려 0.5초를 넘기도 한다 (따로 띄우면 최대 0.38초, 2026-12-25). 끊겼을 때 멈추는지는 test_robot_node.py가 원래 값으로 본다
        self.node.cfg["safety"]["position_stale_s"] = self.node.cfg["timeouts"]["monitor_stale_s"] = self.node.watch.stale_s = 1.5
        self.node.arm = FetchArm(c, "mock", "t")
        assert self.wait(lambda: self.node.arm.position() is not None)
        self.ready()

    def close(self):
        self.node.arm.close()
        super().close()
        self.http.shutdown()
        self.http.server_close()


@pytest.fixture
def make(tmp_path):
    rigs = []

    def start(**kw):
        rclpy.init()
        rigs.append(FetchRig(tmp_path, **kw))
        return rigs[-1]
    yield start
    for r in rigs:
        r.close()
        rclpy.shutdown()


def result(rig, handle, sec=40):
    return rig.future(handle.get_result_async(), sec).result


def test_voice_request_is_picked_and_handed_over_by_the_server(make):
    rig = make()
    handle = rig.deliver()
    assert handle.accepted
    r = result(rig, handle)
    assert r.success, r.reason
    assert rig.back.arm.grips == ["close", "open"] and {"집기", "건네기", "받기 기다림"} <= set(rig.phases)
    assert rig.wait(lambda: rig.state().state == RobotStatus.IDLE and not rig.state().holding_object_id)
    assert any(s.holding_object_id == "1" for s in rig.states)


@pytest.mark.parametrize("npo", ["true", "null"])
def test_fasting_patient_gets_nothing(make, npo):
    rig = make()
    rig.write_card(npo=npo)
    assert not rig.deliver().accepted and rig.back.commands() == 0


def test_stop_word_halts_the_server_and_needs_release(make):
    rig = make(lift_s=60.0)
    handle = rig.deliver()
    assert rig.wait(lambda: rig.node.arm.still, 30), (rig.node.latch.reason, rig.svc.status.get())
    rig.stop(Emergency.STOP)
    r = result(rig, handle, 10)
    assert not r.success and rig.svc.status.get()["done"]["result"] == "halted" and rig.back.arm.grips == ["close"]
    assert rig.wait(lambda: rig.state().state == RobotStatus.STOPPED) and not rig.deliver().accepted
    assert rig.wait(lambda: rig.release().success, 5)                    # 모의 서버는 바로 홈으로 되돌린다
    assert rig.wait(lambda: rig.state().state == RobotStatus.IDLE and not rig.state().holding_object_id)


def test_the_server_says_why_the_robot_node_stopped_it(make):
    """음성 정지인데 서버가 "중지 버튼을 눌렀어요"라고 해서, 누르지 않은 사람이 원인을 찾을 수 없었다 (실물 2026-12-26)."""
    rig = make(lift_s=60.0)
    handle = rig.deliver()
    assert rig.wait(lambda: rig.node.arm.still, 30), (rig.node.latch.reason, rig.svc.status.get())
    rig.stop(Emergency.STOP)
    result(rig, handle, 10)
    message = rig.svc.status.get()["done"]["message"]
    assert "음성 정지" in message and "버튼" not in message, message


@pytest.mark.parametrize("why", ["가" * 20000, "깨진 글자 \udcff", "줄\n바꿈"])
def test_a_strange_reason_never_keeps_the_stop_from_arriving(make, why):
    """이유에는 오류 문구도 들어온다. 그 때문에 정지를 보내는 스레드가 죽거나 서버가 거절하면 안 된다."""
    rig = make()
    rig.node.arm.stop(why)
    assert rig.wait(lambda: not rig.node.arm.stops, 3) and rig.svc.stop_ev.is_set()


def test_stop_that_arrives_just_before_the_job_still_stops_it(make):
    """"멈춰"가 가져오기 요청보다 먼저 서버에 닿으면, 서버는 새 일을 시작하며 그 정지를 지운다. 그래도 멈춰야 한다 (2026-12-25 코드 점검)."""
    rig = make(lift_s=60.0)
    arm, halt, call = rig.node.arm, threading.Event(), rig.node.arm._call

    def late(path, *a):
        if path == "/fetch":
            halt.set()                                                   # robot 노드의 _trip과 같은 순서
            arm.stop("음성 정지")
            end = time.monotonic() + 5
            while arm.stops and time.monotonic() < end:
                time.sleep(0.01)
            assert not arm.stops
        return call(path, *a)
    arm._call = late
    assert not arm.deliver("water", halt)
    assert rig.svc.status.get()["done"]["result"] == "halted" and rig.back.arm.grips == []
    assert "음성 정지" in rig.svc.status.get()["done"]["message"]


def test_stop_after_letting_go_reports_that_the_patient_has_it(make):
    rig = make()
    handle = rig.deliver()
    end = time.monotonic() + 30
    while "open" not in rig.back.arm.grips and time.monotonic() < end:
        time.sleep(0.002)
    rig.stop(Emergency.STOP)
    r = result(rig, handle, 10)
    assert not r.success and r.handed and r.reason == "음성 정지"
    assert rig.wait(lambda: rig.release().success, 5)
    handle = rig.deliver()                                               # 다음 일에는 남지 않는다
    assert rig.wait(lambda: rig.node.arm.still or rig.node.arm.gone, 20)
    r = result(rig, handle)
    assert r.success and r.handed


def test_person_near_the_path_stops_it(make):
    rig = make()
    handle = rig.deliver()
    assert rig.wait(lambda: "집기" in rig.phases, 10)
    rig.hands = [rig.node.arm.position()[0]]
    r = result(rig, handle, 10)
    assert not r.success and rig.svc.status.get()["done"]["result"] == "halted"
    assert rig.wait(lambda: rig.state().stop_cause == RobotStatus.CAUSE_SAFETY)


def test_person_near_the_elbow_stops_it(make):
    """손끝과는 멀어도 팔꿈치 옆에 사람이 있으면 멈춘다."""
    rig = make()
    tip, = [rig.node.arm.position()[0]]
    elbow = rig.node.arm.bones()[0][0][1]
    rig.hands = [(elbow[0], elbow[1], elbow[2] + 0.35)]
    assert math.dist(rig.hands[0], tip) > 0.4
    assert rig.wait(lambda: rig.node.crowd.people)
    assert not rig.deliver().accepted and rig.back.commands() == 0
    rig.hands = [(elbow[0], elbow[1], elbow[2] + 0.8)]
    assert rig.wait(lambda: rig.node.crowd.people and rig.node.crowd.people[0][1][2] > elbow[2] + 0.7)
    assert rig.deliver().accepted


def test_hand_may_come_to_take_it_but_the_arm_waits_until_it_leaves(make):
    rig = make(lift_s=1.0)
    handle = rig.deliver()
    assert rig.wait(lambda: rig.node.arm.still, 30), (rig.node.latch.reason, rig.svc.status.get())
    rig.hands = [rig.node.arm.position()[0]]                            # 받으러 온 손
    assert rig.wait(lambda: rig.back.arm.grips == ["close", "open"], 10)
    n = rig.back.commands()
    time.sleep(1.0)
    assert rig.back.commands() == n and rig.node.arm.still               # 놓았지만 물러나지 않는다
    rig.hands = []
    assert result(rig, handle).success and rig.back.commands() > n


def test_lost_server_stops_and_release_is_refused(make):
    rig = make(lift_s=60.0)
    handle = rig.deliver()
    assert rig.wait(lambda: rig.node.arm.still, 30), (rig.node.latch.reason, rig.svc.status.get())
    rig.http.shutdown()
    rig.http.server_close()
    r = result(rig, handle, 15)
    assert not r.success and rig.wait(lambda: rig.state().state == RobotStatus.STOPPED)
    assert not rig.release().success and "비상정지" in rig.release().reason
    assert rig.wait(lambda: rig.back.arm.stops >= 1, 5)                # 물음이 끊긴 서버는 스스로 멈춘다


def test_wrong_kind_of_server_or_place_is_refused(make):
    rig = make()
    rig.node.arm.mode = "real"
    assert not rig.deliver().accepted
    rig.node.arm.mode = "mock"
    assert rig.node.arm.refuse("water", "table") and rig.node.arm.refuse("soap", "delivery")
    assert rig.node.arm.refuse("water", "delivery") == "" and rig.back.commands() == 0


def test_screen_polling_does_not_hide_a_lost_robot_node():
    """화면이 계속 물어도, 일을 맡긴 robot 노드의 물음이 끊기면 멈춰야 한다."""
    act = load_config(config_path(ROOT, "act.yaml"))
    act["fetch"].update(link_timeout_s=0.1)
    svc = fs.FetchService(act, fs.MockBackend(act))
    svc.status.set(state="working")
    svc.who, svc.last_poll = "robot", time.monotonic() - 1
    svc.poll()
    assert "끊겼어요" in svc.watch()
    svc.poll("robot")
    assert svc.watch() == ""


def undoable(rig, out=("returned", "제자리에 돌려놓았어요"), sec=0.3):
    """서버에 되돌릴 일을 하나 넣어 둔다. 집고 옮기는 것은 tools/tests/test_clutter.py에서 본다."""
    i = rig.svc.past.begin("물통", "bottle", "병", {"x": .6, "y": 0., "z": .1, "yaw": 0., "top": .19, "table": -.005}, [])
    rig.svc.past.end(i, "handed", "patient")
    rig.svc._tell_undo()

    def undo(label, goal, watch, say, state, note):
        note(goal, [])
        end = time.monotonic() + sec
        while time.monotonic() < end:
            if watch():
                return "halted", watch()
            time.sleep(0.01)
        return out
    rig.back.undo = undo
    assert rig.wait(lambda: rig.state() and rig.state().undo_id == i and rig.state().undo_name == "병")
    return i


def back(rig, i):
    goal = Deliver.Goal(request_id="r1", object_id=i, label="병", destination="origin")
    return rig.future(rig.client.send_goal_async(goal, lambda m: rig.phases.append(m.feedback.phase)))


def test_undo_goes_through_the_robot_node_even_while_fasting(make, monkeypatch):
    rig = make()
    i = undoable(rig)
    monkeypatch.setattr(rig.node, "_card_refusal", lambda label: "금식 중")
    assert not rig.deliver().accepted                      # 주는 것은 막히고
    assert not back(rig, "다른 일").accepted
    handle = back(rig, i)                                  # 돌려놓는 것은 된다
    assert handle.accepted and result(rig, handle).success and "되돌리기" in rig.phases
    assert rig.wait(lambda: not rig.state().undo_id) and not back(rig, i).accepted


def test_undo_reason_and_stop_reach_the_dialog(make):
    rig = make()
    i = undoable(rig, ("refused", "원래 자리에 컵이 있어요"), 0.1)
    r = result(rig, back(rig, i))
    assert not r.success and r.reason == "원래 자리에 컵이 있어요" and rig.state().undo_id == i
    undoable(rig, sec=10)
    handle = back(rig, rig.state().undo_id)
    rig.spin(0.3) if hasattr(rig, "spin") else time.sleep(0.3)
    rig.stop()
    assert not result(rig, handle, 5).success and rig.wait(lambda: rig.state().state == RobotStatus.STOPPED)


def tabling(rig, monkeypatch, out, sec=0.3):
    """서버의 재고 옮기는 일만 흉내 낸다. 그것은 tools/tests/test_fetch_server.py에서 본다."""
    def work(*a):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            if rig.svc.watch():
                return "halted", rig.svc.watch()
            time.sleep(0.01)
        return out
    monkeypatch.setattr(rig.svc, "_save_table", work)
    monkeypatch.setattr(rig.svc, "_restore", work)


def table(rig, where, i="", name=""):
    goal = Deliver.Goal(request_id="r1", object_id=i, label=name, destination=where)
    return rig.future(rig.client.send_goal_async(goal, lambda m: rig.phases.append(m.feedback.phase)))


def test_table_is_saved_and_restored_through_the_robot_node(make, monkeypatch):
    rig = make()
    lists = []
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_msgs.msg import String
    rig.node.create_subscription(String, "saved_tables", lambda m: lists.append(json.loads(m.data)), QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    monkeypatch.setattr(rig.node, "_card_refusal", lambda label: "금식 중")                 # 환자에게 주는 일이 아니다
    tabling(rig, monkeypatch, ("saved", "저장했어요. 컵이 있어요"))
    r = result(rig, table(rig, "save", name="아침"))
    assert r.success and r.reason == "저장했어요. 컵이 있어요" and "테이블 보기" in rig.phases
    e = rig.svc.tables.save("아침", [{"label": "cup", "name": "컵", "x": 0.6, "y": 0.0}])
    rig.svc._tell_tables()
    assert rig.wait(lambda: lists and lists[-1] and lists[-1][0]["id"] == e["id"]) and lists[-1][0]["items"] == ["컵"] and "0.6" not in json.dumps(lists[-1])
    assert not table(rig, "restore", "없는 것").accepted
    tabling(rig, monkeypatch, ("restored", "1번 옮겨서 그때처럼 해 두었어요"))
    r = result(rig, table(rig, "restore", e["id"]))
    assert r.success and r.reason.startswith("1번") and "테이블 되돌리기" in rig.phases
    tabling(rig, monkeypatch, ("refused", "휴지가 안 보여요"))
    r = result(rig, table(rig, "restore", e["id"]))
    assert not r.success and r.reason == "휴지가 안 보여요"


def test_stop_and_people_hold_a_restore(make, monkeypatch):
    rig = make()
    e = rig.svc.tables.save("", [{"label": "cup", "name": "컵", "x": 0.6, "y": 0.0}])
    rig.svc._tell_tables()
    assert rig.wait(lambda: rig.node.arm.tables)
    tabling(rig, monkeypatch, ("restored", "x"), sec=10)
    with monkeypatch.context() as m:
        m.setattr(rig.node, "_people_check", lambda targets: "사람이 가까이 있어요")
        assert not table(rig, "restore", e["id"]).accepted
    handle = table(rig, "restore", e["id"])
    assert handle.accepted
    time.sleep(0.3)
    rig.stop()
    assert not result(rig, handle, 5).success and rig.wait(lambda: rig.state().state == RobotStatus.STOPPED)


@pytest.mark.parametrize("alive", [True, False])
def test_closing_the_node_waits_until_the_stop_reached_the_server(alive):
    """Ctrl+C로 끌 때 정지를 보내기만 하고 끝나 서버에 닿지 않았고, 멀쩡한데도 "정지를 확인하지 못했습니다"가 나왔다 (2026-12-25)."""
    from http.server import BaseHTTPRequestHandler
    from types import SimpleNamespace as N

    from bedside_robot import robot_node
    got, errors = [], []

    class Slow(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body: bytes) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(b'{"mode": "mock", "state": "idle"}')

        def do_POST(self):
            time.sleep(0.2)
            got.append(self.path)
            self._send(b"{}")

    http = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    link = load_config(config_path(ROOT, "common.yaml"), config_path(ROOT, "mock.yaml"))["fetch_link"]
    arm = FetchArm({**link, "url": f"http://127.0.0.1:{http.server_port}"}, "mock")
    try:
        end = time.monotonic() + 5
        while not arm.state() and time.monotonic() < end:
            time.sleep(0.02)
        if not alive:
            http.shutdown()
            http.server_close()
        node = N(arm=arm, busy=False, _trip=lambda *a: arm.stop(), get_logger=lambda: N(error=errors.append))
        t = time.monotonic()
        robot_node._shutdown(node, N(spin_once=lambda timeout_sec: time.sleep(timeout_sec)), 1.5)
        assert (got == ["/stop"] and not errors) if alive else (errors and not got)
        assert time.monotonic() - t < 2.5
    finally:
        arm.close()
        if alive:
            http.shutdown()
            http.server_close()


@pytest.mark.parametrize("after,want", [
    (dict(job=8, state="working", done={"job": 7, "result": "handed", "message": "건넸어요"}), "건넸어요"),     # 끝나자마자 화면이 다음 일을 시켰다
    (dict(job=8, state="idle", done={"job": 8, "result": "handed", "message": "다른 일"}), "RobotError"),       # 우리 일의 결과를 못 봤다
    (dict(job=0, state="idle"), "RobotError")])                                                                # 서버가 다시 켜졌다
def test_finished_job_is_not_missed_when_another_starts_right_away(after, want):
    """끝난 일을 놓쳐 로봇 노드가 남의 일이 끝난 뒤에도 '동작 중'으로 남았다 (2026-12-25 코드 검토)."""
    from bedside_robot.real_arm import RobotError
    link = load_config(config_path(ROOT, "common.yaml"), config_path(ROOT, "mock.yaml"))["fetch_link"]
    seen = [dict(mode="mock", state="idle", job=6)]

    class Arm(FetchArm):
        def _call(self, path, body=None, timeout=None):
            if path.startswith("/state"):
                return 200, dict(seen[-1])
            if path == "/fetch":
                seen.append(dict(mode="mock", state="working", job=7))
                threading.Timer(0.4, lambda: seen.append(dict(mode="mock", **after))).start()
                return 202, {"job": 7}
            return 200, {}
    arm, out, halt = Arm(link, "mock"), [], threading.Event()

    def work():
        try:
            out.append(arm.deliver("water", halt) and arm.why)
        except RobotError as e:
            out.append("RobotError")
    t = threading.Thread(target=work, daemon=True)
    try:
        assert not time.sleep(0.2) and arm.state()
        t.start()
        t.join(3)
        assert out == [want]
    finally:
        halt.set()
        arm.close()


@pytest.mark.parametrize("state,word", [("idle", ""), ("working", "다른 일"), ("handover", "다른 일"), ("stopping", "다른 일"), ("stopped", "확인이 필요"), ("error", "확인이 필요")])
def test_patient_hears_whether_the_robot_is_busy_or_needs_staff(state, word):
    arm = FetchArm.__new__(FetchArm)
    arm.stops, arm.mode, arm.state = 0, "mock", lambda: {"mode": "mock", "state": state}
    assert word in arm.fault if word else arm.fault == ""


# ── 먹여주기 (과자) ──

def snack_goal(rig):
    goal = Deliver.Goal(request_id="r1", object_id="", label="snack", destination="delivery")
    return rig.future(rig.client.send_goal_async(goal, lambda m: rig.phases.append(m.feedback.phase)))


def snack_rig(make, ingredients=()):
    from dataclasses import replace
    rig = make()
    rig.back.cfg["loop"]["start_wait_s"] = 0.05
    items = rig.node.store.items()
    rig.node.store.items = lambda: {**items, "snack": replace(items["snack"], ingredients=ingredients)}
    rig.node.arm.c["items"]["snack"] = "과자"
    return rig


def test_cancel_in_front_of_the_mouth_means_finished(make):
    """입 앞에 선 뒤의 취소("됐어")는 그 자리에 멈추지 않고 물러나 홀더를 제자리에 둔다."""
    rig = snack_rig(make)
    handle = snack_goal(rig)
    assert handle.accepted
    assert rig.wait(lambda: rig.node.arm.feeding, 30)
    rig.future(handle.cancel_goal_async())
    r = result(rig, handle)
    assert r.success and r.handed, r.reason
    assert rig.back.arm.grips == ["close", "open"] and rig.back.arm.stops == 0
    assert rig.wait(lambda: rig.state().state == RobotStatus.IDLE and not rig.state().holding_object_id)


def test_stop_word_in_front_of_the_mouth_stops_there(make):
    rig = snack_rig(make)
    handle = snack_goal(rig)
    assert rig.wait(lambda: rig.node.arm.feeding, 30)
    rig.stop()
    r = result(rig, handle)
    assert not r.success and rig.back.arm.grips == ["close"] and rig.state().needs_release


def test_snack_needs_checked_ingredients(make):
    rig = snack_rig(make, None)
    assert not snack_goal(rig).accepted and rig.back.commands() == 0


def test_cancel_while_carrying_the_snack_says_it_is_still_held(make):
    """과자를 들고 입 쪽으로 가는 중에는 '쥐고 있음'이 아니어서, 그때 취소하면 간호사를 부르지 않았다 (2026-12-27)."""
    rig = snack_rig(make)
    close = rig.back.arm.close_gripper

    def close_and_linger():
        close()
        time.sleep(2.0)                # 쥔 채 가는 동안 노드가 상태를 물을 틈
    rig.back.arm.close_gripper = close_and_linger
    handle = snack_goal(rig)
    assert handle.accepted
    assert rig.wait(lambda: rig.state().holding_object_id == "snack", 30)
    assert not rig.node.arm.feeding
    rig.future(handle.cancel_goal_async())
    r = result(rig, handle)
    assert not r.success and rig.state().holding_object_id == "snack"


@pytest.mark.parametrize("extra,want", [({"holding": True}, True), ({}, None)])
def test_what_is_held_at_the_end_of_a_job_is_told_and_an_old_server_clears_nothing(extra, want):
    """끝난 때 쥐고 있는지 알린다. holding을 보내지 않는 예전 서버는 알던 것을 지우지 않는다."""
    link = load_config(config_path(ROOT, "common.yaml"), config_path(ROOT, "mock.yaml"))["fetch_link"]
    seen = [dict(mode="mock", state="idle", job=6)]

    class Arm(FetchArm):
        def _call(self, path, body=None, timeout=None, headers=None):
            if path.startswith("/state"):
                return 200, dict(seen[-1])
            if path == "/fetch":
                seen.append(dict(mode="mock", state="working", job=7))
                done = {"job": 7, "result": "missed", "message": "못 집었어요", **extra}
                threading.Timer(0.4, lambda: seen.append(dict(mode="mock", state="idle", job=7, done=done))).start()
                return 202, {"job": 7}
            return 200, {}
    arm, told = Arm(link, "mock"), []
    try:
        time.sleep(0.2)
        arm.deliver("water", threading.Event(), lambda phase, holding: told.append(holding))
        assert (True in told) == bool(want) and (want is None or told[-1] is True)
    finally:
        arm.close()


def test_after_the_server_recovers_the_next_request_is_taken(make):
    """과자를 들고 가다 취소하면 서버가 복구한 뒤에도 '물건을 쥐고 있음'으로 거부하면 안 된다."""
    rig = snack_rig(make)
    close = rig.back.arm.close_gripper

    def close_and_linger():
        close()
        time.sleep(2.0)
    rig.back.arm.close_gripper = close_and_linger
    handle = snack_goal(rig)
    assert rig.wait(lambda: rig.state().holding_object_id == "snack", 30)
    rig.future(handle.cancel_goal_async())
    result(rig, handle)
    rig.back.arm.close_gripper = close
    assert rig.wait(lambda: not rig.node.arm.fault and rig.node.arm.state().get("holding") is False, 20)
    assert snack_goal(rig).accepted, rig.node.refused
