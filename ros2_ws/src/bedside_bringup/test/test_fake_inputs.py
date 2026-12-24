"""fake_inputs의 objects 파라미터: false면 perception 노드와 섞이지 않게 물체를 보내지 않는다."""
from pathlib import Path

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("bedside_interfaces")
from bedside_bringup.fake_inputs import FakeInputs                       # noqa: E402
from bedside_core.config import config_path, load_config                 # noqa: E402

ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize("args,sends", [([], True), (["--ros-args", "-p", "objects:=false"], False)])
def test_objects_can_be_turned_off(args, sends):
    rclpy.init(args=args)
    try:
        node = FakeInputs(load_config(config_path(ROOT, "common.yaml"), config_path(ROOT, "mock.yaml")))
        assert any(p.topic_name.endswith("detected_objects") for p in node.publishers) is sends
    finally:
        rclpy.shutdown()
