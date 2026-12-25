import threading
import time
from datetime import datetime
from pathlib import Path

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("bedside_interfaces")
from action_msgs.msg import GoalStatus                                  # noqa: E402
from geometry_msgs.msg import Point                                      # noqa: E402
from rclpy.action import ActionClient                                    # noqa: E402
from rclpy.executors import MultiThreadedExecutor                        # noqa: E402

from bedside_core.config import config_path, load_config                              # noqa: E402
from bedside_core.store.file_store import FileStore                      # noqa: E402
from bedside_core.store.neo4j_store import Neo4jStore                    # noqa: E402
from bedside_interfaces.action import Deliver, LookAt                    # noqa: E402
from bedside_interfaces.msg import (DetectedObject, DetectedObjects, Emergency, Heartbeat,   # noqa: E402
                                    HumanState, RobotStatus)
from bedside_interfaces.srv import ReleaseStop                           # noqa: E402
from bedside_robot.mock_arm import MockArm                               # noqa: E402
from bedside_robot.robot_node import RobotNode                           # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PHASE_S = 0.4


class Rig:
    def __init__(self, tmp_path):
        self.card_path = tmp_path / "card.yaml"
        self.write_card(npo="false")
        cfg = load_config(config_path(ROOT, "common.yaml"), config_path(ROOT, "mock.yaml"))
        store = FileStore(self.card_path, config_path(ROOT, "mock.yaml").parent / "mock" / "items.yaml", tmp_path / "intakes.jsonl")
        self.node = RobotNode(cfg, store, MockArm(PHASE_S, cfg["mock"]["start"]))
        self.probe = rclpy.create_node("probe")
        p = self.probe
        self.pub = {t: p.create_publisher(m, t, 10) for m, t in (
            (Heartbeat, "heartbeat"), (HumanState, "human_state"),
            (DetectedObjects, "detected_objects"), (Emergency, "emergency"))}
        self.states, self.phases = [], []
        p.create_subscription(RobotStatus, "robot_status", self.states.append, 50)
        self.client = ActionClient(p, Deliver, "deliver")
        self.look_client = ActionClient(p, LookAt, "look_at")
        self.release_client = p.create_client(ReleaseStop, "release_stop")
        self.sources, self.human_valid = ["voice", "gaze"], True
        self.hands, self.object_x, self.stamped = [], 0.5, True
        p.create_timer(0.1, self.signals)
        self.exe = MultiThreadedExecutor()
        self.exe.add_node(self.node)
        self.exe.add_node(p)
        self.thread = threading.Thread(target=self.exe.spin, daemon=True)
        self.thread.start()
        assert self.client.wait_for_server(5) and self.release_client.wait_for_service(5)

    def write_card(self, npo):
        self.card_path.write_text(
            f"patient: P1\nnpo: {npo}\nswallow: normal\nhead_up: true\nfluid_limit_ml: 1500\n"
            f"allergies: []\nupdated_at: {datetime.now().isoformat()}\n", encoding="utf-8")

    def signals(self):
        for s in self.sources:
            self.pub["heartbeat"].publish(Heartbeat(source=s))
        if self.human_valid is not None:
            human = HumanState(valid=self.human_valid, hands=[Point(x=x, y=y, z=z) for x, y, z in self.hands])
            human.header.frame_id = "base_link"
            if self.stamped:
                human.header.stamp = self.probe.get_clock().now().to_msg()
            self.pub["human_state"].publish(human)
            m = DetectedObjects()
            m.header.frame_id = "base_link"
            o = DetectedObject(id="1", label="water", confidence=0.9)
            o.position.x, o.position.y, o.position.z = self.object_x, -0.2, 0.1
            m.objects = [o]
            self.pub["detected_objects"].publish(m)

    def wait(self, cond, sec=5.0):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            if cond():
                return True
            time.sleep(0.02)
        return False

    def future(self, f, sec=5.0):
        assert self.wait(f.done, sec)
        return f.result()

    def deliver(self, label="water"):
        goal = Deliver.Goal(request_id="r1", object_id="1", label=label, destination="delivery")
        return self.future(self.client.send_goal_async(goal, lambda m: self.phases.append(m.feedback.phase)))

    def stop(self, kind=Emergency.STOP):
        self.pub["emergency"].publish(Emergency(kind=kind, event_id="e1", source="test"))

    def release(self):
        return self.future(self.release_client.call_async(ReleaseStop.Request(released_by="test")))

    def state(self):
        return self.states[-1] if self.states else None

    def ready(self):
        assert self.wait(lambda: self.node.ready())

    def close(self):
        self.exe.shutdown()
        self.node.destroy_node()
        self.probe.destroy_node()


@pytest.fixture
def rig(tmp_path):
    rclpy.init()
    r = Rig(tmp_path)
    yield r
    r.close()
    rclpy.shutdown()


@pytest.fixture
def ok(rig):
    rig.ready()
    return rig


def test_rejects_before_signals(rig):
    rig.sources, rig.human_valid = [], None
    time.sleep(1.5)
    assert not rig.deliver().accepted


def test_delivers(ok):
    handle = ok.deliver()
    assert handle.accepted
    assert ok.future(handle.get_result_async()).result.success
    assert ok.phases == ["접근", "잡기", "이동", "놓기"]
    assert ok.wait(lambda: ok.state().state == RobotStatus.IDLE and not ok.state().holding_object_id)


def test_stop_during_motion(ok):
    handle = ok.deliver()
    result = handle.get_result_async()
    assert ok.wait(lambda: "이동" in ok.phases)
    t = time.monotonic()
    ok.stop()
    assert not ok.future(result).result.success
    assert time.monotonic() - t < 1.0
    assert ok.wait(lambda: ok.state().state == RobotStatus.STOPPED)
    assert ok.state().stop_cause == RobotStatus.CAUSE_VOICE_STOP and ok.state().needs_release
    assert ok.state().holding_object_id == "1"
    assert ok.release().success
    assert not ok.deliver().accepted          # 물건을 쥔 채로는 새 전달 거부


def test_no_new_goal_while_stopped(ok):
    ok.stop(Emergency.EMERGENCY)
    assert ok.wait(lambda: ok.state() and ok.state().stop_cause == RobotStatus.CAUSE_EMERGENCY)
    assert not ok.deliver().accepted


def test_release_does_not_resume(ok):
    handle = ok.deliver()
    assert ok.wait(lambda: "접근" in ok.phases)
    ok.stop()
    ok.future(handle.get_result_async())
    assert ok.release().success
    ok.states.clear()
    time.sleep(2 * PHASE_S)
    assert ok.states and all(s.state == RobotStatus.IDLE for s in ok.states)
    assert ok.deliver().accepted


def test_heartbeat_loss_stops_and_blocks_release(ok):
    ok.sources = ["gaze"]
    assert ok.wait(lambda: ok.state() and ok.state().stop_cause == RobotStatus.CAUSE_LOST)
    r = ok.release()
    assert not r.success and "voice" in r.reason


def test_human_invalid_stops(ok):
    ok.human_valid = False
    assert ok.wait(lambda: ok.state() and ok.state().state == RobotStatus.STOPPED)


def test_card_turns_npo_before_start(ok):
    ok.write_card(npo="true")
    assert not ok.deliver().accepted


def test_wrong_label_rejected(ok):
    assert not ok.deliver("tissue").accepted


def test_look_at_place_only(ok):
    def look(target, place):
        goal = LookAt.Goal(request_id="r1", target_type=target, place=place)
        return ok.future(ok.look_client.send_goal_async(goal))
    assert not look(LookAt.Goal.GAZE, "").accepted
    assert not look(LookAt.Goal.PLACE, "nowhere").accepted
    handle = look(LookAt.Goal.PLACE, "table")
    assert handle.accepted and ok.future(handle.get_result_async()).result.success


def _look(rig):
    goal = LookAt.Goal(request_id="r1", target_type=LookAt.Goal.PLACE, place="table")
    return rig.future(rig.look_client.send_goal_async(goal))


def test_arm_without_delivery_rejects_deliver(ok):
    ok.node.arm.can_deliver = False
    assert not ok.deliver().accepted


def test_arm_error_latches_and_frees_action(ok):
    def broken(place, stop):
        raise RuntimeError("드라이버 오류")
    ok.node.arm.look = broken
    handle = _look(ok)
    assert not ok.future(handle.get_result_async()).result.success
    assert ok.wait(lambda: ok.state().state == RobotStatus.STOPPED and ok.state().stop_cause == RobotStatus.CAUSE_SAFETY)
    assert not ok.node.busy


def test_arm_fault_blocks_release(ok):
    ok.stop()
    assert ok.wait(lambda: ok.node.latch.stopped)
    ok.node.arm.fault = "정지 확인 실패"
    r = ok.release()
    assert not r.success and "정지 확인" in r.reason


def _stopped_by_safety(rig, result):
    assert not rig.future(result).result.success
    assert rig.wait(lambda: rig.state().stop_cause == RobotStatus.CAUSE_SAFETY), \
        f"정지 원인 {rig.state().stop_cause} ({rig.state().reason!r}), 상태 {rig.state().state}, 단계 {rig.phases}"


def test_forbidden_box_between_points_rejected(ok):
    ok.node.cfg["forbidden_boxes"] = [{"min": [0.44, -0.02, 0.2], "max": [0.46, 0.02, 0.3]}]
    assert not ok.deliver().accepted          # 물체와 놓는 자리는 상자 밖, 옮기는 길만 지난다


def test_hand_on_route_rejects_goal(ok):
    ok.hands = [(0.4, 0.3, 0.25)]
    assert ok.wait(lambda: ok.node.people)
    assert not ok.deliver().accepted


def test_hand_appears_while_moving(ok):
    result = ok.deliver().get_result_async()
    assert ok.wait(lambda: "잡기" in ok.phases), f"상태 {ok.state()}, 단계 {ok.phases}"
    ok.node.arm.phase_s = 4 * PHASE_S          # "이동"이 끝나기 전에 손 메시지가 도착하도록 (짧으면 "놓기"에서 잡혀 실패)
    assert ok.wait(lambda: "이동" in ok.phases), \
        f"정지 원인 {ok.state().stop_cause} ({ok.state().reason!r}), 단계 {ok.phases}"
    ok.hands = [(0.4, 0.3, 0.25)]
    _stopped_by_safety(ok, result)
    time.sleep(0.3)
    ok.hands = []                               # 손이 빠져도 스스로 다시 움직이지 않는다
    time.sleep(2 * PHASE_S)
    assert ok.state().state == RobotStatus.STOPPED and "놓기" not in ok.phases


def test_object_moves_before_grasp(ok):
    result = ok.deliver().get_result_async()
    assert ok.wait(lambda: "접근" in ok.phases)
    ok.object_x = 0.6
    _stopped_by_safety(ok, result)
    assert not ok.state().holding_object_id


def test_arm_position_lost_stops(ok):
    real_position = ok.node.arm.position
    result = ok.deliver().get_result_async()
    assert ok.wait(lambda: "접근" in ok.phases)
    ok.node.arm.position = lambda: (real_position()[0], time.monotonic() - 5)
    _stopped_by_safety(ok, result)


def test_stop_while_gripping_keeps_holding(ok):
    result = ok.deliver().get_result_async()
    assert ok.wait(lambda: "잡기" in ok.phases)
    ok.stop()
    ok.future(result)
    assert ok.wait(lambda: ok.state().holding_object_id == "1")


def test_hand_without_stamp_is_refused(ok):
    ok.stamped, ok.hands = False, [(5.0, 5.0, 5.0)]
    assert ok.wait(lambda: ok.node.people_lag is None and ok.node.people)
    assert not ok.deliver().accepted


class HungDB:
    """응답하지 않는 Neo4j."""

    def __init__(self):
        self.release = threading.Event()

    def read(self, patient_id):
        self.release.wait()
        raise OSError("closed")

    def used_ml(self, patient_id, day):
        return 0


def test_hung_db_refuses_delivery_and_does_not_delay_stop(rig):
    db = HungDB()
    rig.node.store = Neo4jStore(db, db, "demo-01", 0.5, 0.05)
    rig.node.store.start()
    try:
        assert rig.wait(rig.node.ready)
        pending = rig.client.send_goal_async(Deliver.Goal(request_id="r1", object_id="1", label="water",
                                                          destination="delivery"))
        t = time.monotonic()
        rig.pub["emergency"].publish(Emergency(kind=Emergency.STOP, event_id="e1", text="멈춰"))
        assert rig.wait(lambda: rig.states and rig.states[-1].state == RobotStatus.STOPPED, 1.0)
        assert time.monotonic() - t < 0.5
        assert not rig.future(pending).accepted
    finally:
        rig.node.store.close()
        db.release.set()


def test_screen_stop_says_screen(ok):
    ok.pub["emergency"].publish(Emergency(kind=Emergency.STOP, event_id="s1", source="screen", text="화면 멈춤"))
    assert ok.wait(lambda: ok.state().state == RobotStatus.STOPPED)
    assert ok.state().stop_cause == RobotStatus.CAUSE_VOICE_STOP and ok.state().reason == "화면 정지"


# ── 취소하면 제자리에 돌려놓고 출발 위치로 ──
ORIGIN, START = (0.5, -0.2, 0.1), (0.3, 0.0, 0.4)


def _start_and_wait(rig, phase):
    handle = rig.deliver()
    result = handle.get_result_async()
    assert rig.wait(lambda: phase in rig.phases)
    return handle, result


def _cancel(rig, handle):
    return rig.future(handle.cancel_goal_async()).goals_canceling


def _record(rig):
    seen, run = [], rig.node.arm.run_phase

    def spy(name, stop, targets):
        seen.append((name, [tuple(t) for t in targets]))
        return run(name, stop, targets)
    rig.node.arm.run_phase = spy
    return seen


def _assert_back(rig, result):
    r = rig.future(result, 10)
    assert r.status == GoalStatus.STATUS_CANCELED
    assert not r.result.success and r.result.reason == "취소"
    assert rig.node.arm.position()[0] == pytest.approx(START)
    assert rig.wait(lambda: rig.state().state == RobotStatus.IDLE and rig.state().holding_object_id == "")


def test_cancel_before_grasp_goes_home(ok):
    handle, result = _start_and_wait(ok, "접근")
    assert _cancel(ok, handle)
    _assert_back(ok, result)
    assert ok.phases == ["접근", "복귀"]


def test_cancel_while_holding_puts_object_back(ok):
    moves = _record(ok)
    handle, result = _start_and_wait(ok, "이동")
    assert _cancel(ok, handle)
    _assert_back(ok, result)
    assert ok.phases == ["접근", "잡기", "이동", "되돌리기", "놓기", "복귀"]
    assert dict(moves)["놓기"][0] == pytest.approx(ORIGIN)
    assert ok.deliver().accepted            # 다음 요청을 받는다


def test_cancel_during_place_is_rejected(ok):
    handle, result = _start_and_wait(ok, "놓기")
    assert not _cancel(ok, handle)
    assert ok.future(result).result.success


def test_second_cancel_does_not_break_return(ok):
    handle, result = _start_and_wait(ok, "이동")
    assert _cancel(ok, handle)
    assert ok.wait(lambda: "되돌리기" in ok.phases)
    assert not _cancel(ok, handle)
    _assert_back(ok, result)


def test_stop_during_return_keeps_holding(ok):
    handle, result = _start_and_wait(ok, "이동")
    _cancel(ok, handle)
    assert ok.wait(lambda: "되돌리기" in ok.phases)
    ok.stop()
    assert not ok.future(result).result.success
    assert ok.wait(lambda: ok.state().state == RobotStatus.STOPPED)
    assert ok.state().holding_object_id == "1" and "놓기" not in ok.phases


def test_hand_on_return_route_stops(ok):
    handle, result = _start_and_wait(ok, "이동")
    ok.hands = [(0.5, -0.2, 0.2)]           # 돌려놓을 자리 위의 손
    _cancel(ok, handle)
    r = ok.future(result)
    assert not r.result.success and r.result.reason != "취소"
    assert ok.wait(lambda: ok.state().state == RobotStatus.STOPPED)
    assert ok.state().holding_object_id == "1"
