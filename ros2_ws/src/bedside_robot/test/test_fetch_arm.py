"""robot 노드 → 로봇 서버(모의)까지. 가짜 팔이다. 환자 카드, 사람 감시, 정지는 robot 노드가 그대로 지킨다.

한 프로세스에서 사진을 그리면 신호가 늦어져 감시 끊김으로 멈춘다. 그래서 여기서는 사진이 없는 휴지 뽑기로 돌리고, 병은 bringup 시험에서 서버를 따로 띄워 본다.
"""
import copy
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
    assert rig.back.arm.grips == ["close", "open"] and {"집기", "건네기"} <= set(rig.phases)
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


def test_person_near_the_path_stops_it(make):
    rig = make()
    handle = rig.deliver()
    assert rig.wait(lambda: "집기" in rig.phases, 10)
    rig.hands = [rig.node.arm.position()[0]]
    r = result(rig, handle, 10)
    assert not r.success and rig.svc.status.get()["done"]["result"] == "halted"
    assert rig.wait(lambda: rig.state().stop_cause == RobotStatus.CAUSE_SAFETY)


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
