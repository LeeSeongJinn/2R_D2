"""DsrPose: 두산 읽기 서비스 두 개만 부른다. 가짜 드라이버로 확인한다 (로봇 없음)."""
import os
import sys
import threading

import pytest

rclpy = pytest.importorskip("rclpy")
srv = pytest.importorskip("dsr_msgs2.srv")
from std_msgs.msg import Float64MultiArray

from vision.capture.sources import DsrPose, SourceError

FLANGE = [367.4, 8.1, 423.0, 63.0, -180.0, 63.0]
TCP = [367.4, 8.1, 210.0, 63.0, -180.0, 63.0]


@pytest.fixture
def domain(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", str(100 + os.getpid() % 100))     # 로봇(60)·mock(77)과 겹치지 않게
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")


def test_reads_flange_and_tcp(domain):
    ctx = rclpy.Context()
    rclpy.init(context=ctx)
    node = rclpy.create_node("fake_dsr", context=ctx)

    def flange(_, res):
        res.pos, res.success = FLANGE, True
        return res

    def posx(_, res):
        res.task_pos_info, res.success = [Float64MultiArray(data=[*TCP, 2.0])], True
        return res

    base = "/fake/dsr_controller2/aux_control/"
    node.create_service(srv.GetCurrentToolFlangePosx, base + "get_current_tool_flange_posx", flange)
    node.create_service(srv.GetCurrentPosx, base + "get_current_posx", posx)
    ex = rclpy.executors.SingleThreadedExecutor(context=ctx)
    ex.add_node(node)
    stop = threading.Event()
    t = threading.Thread(target=lambda: [ex.spin_once(timeout_sec=0.05) for _ in iter(stop.is_set, True)])
    t.start()
    try:
        pose = DsrPose(robot_ns="fake", timeout_s=5.0)
        try:
            got = pose.read()
        finally:
            pose.close()
    finally:
        stop.set()
        t.join()
        node.destroy_node()
        rclpy.shutdown(context=ctx)
    assert got["flange_posx"] == pytest.approx(FLANGE) and got["tcp_posx"] == pytest.approx(TCP)
    assert "leash_arm" not in sys.modules or "handover" not in str(sys.modules["leash_arm"].__file__)


def test_no_driver_is_an_error(domain):
    with pytest.raises(SourceError):
        DsrPose(robot_ns="nobody", timeout_s=0.5)
