"""호출어만 부른 것은 로봇을 움직이지 않는다: 크기와 화자를 보지 않고 "띵". 뒤따르는 명령은 검사한다 (2026-12-27 사용자 승인)."""
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("bedside_interfaces")

from bedside_interfaces.msg import Utterance                        # noqa: E402
from test_voice_node import AUDIO, CFG, WAKE, Who, hear, node, of   # noqa: E402,F401


def test_quiet_name_alone_still_chimes(node):
    chimes = []
    node.chime = lambda: chimes.append(1)
    node.said["text"] = WAKE
    node.process(AUDIO * 0.01, speaking=False)
    assert chimes == [1]


def test_name_alone_is_not_speaker_checked_but_the_command_is(node):
    chimes, node.voice_id = [], Who()
    node.chime = lambda: chimes.append(1)
    assert hear(node, WAKE, "물 줘") == []
    assert chimes == [1] and node.voice_id.shorts == [False]       # 확인은 명령에서 한 번


def test_heard_quiet_voice_is_now_loud_enough(node):      # 실제로 버려진 크기 0.009 (2026-12-27)
    assert CFG["stt"]["command_rms"] == 0.005
    node.said["text"] = WAKE + " 물 줘"
    node.process(AUDIO * 0.09, speaking=False)
    node.spin()
    assert [m.text for m in of(node, Utterance)] == ["물 줘"]
