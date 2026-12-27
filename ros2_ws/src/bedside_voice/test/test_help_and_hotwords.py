"""긴 도움 요청은 버리지 않는다. 글자 변환이 hotwords 목록을 그대로 적은 것은 명령이 아니다 (2026-12-27)."""
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("bedside_interfaces")

from test_voice_node import WAKE, hear, node    # noqa: E402,F401


@pytest.mark.parametrize("text", ["나 지금 숨쉬기가 너무 힘드니까 빨리 좀 도와줘",
                                  "아까부터 속이 안 좋고 자꾸 어지러운데 어떻게 해야 해",
                                  "미안한데 지금 바로 간호사 좀 불러 줄 수 있겠어"])
def test_long_call_for_help_is_not_dropped(node, text):
    assert hear(node, text) == [text]


@pytest.mark.parametrize("text", ["귀요미 물 휴지 충전기", "귀요미 물 컵 휴지 충전기 과자 맞아", "휴지, 충전기, 과자."])
def test_the_hotword_list_read_back_is_not_a_command(node, text):
    node.gate.wake(__import__("time").monotonic())
    assert hear(node, text) == []


@pytest.mark.parametrize("text,sent", [("귀요미 물 줘", "물 줘"), ("귀요미 물 컵 줘", "물 컵 줘"), ("귀요미 충전기", "충전기"),
                                       ("귀요미 과자 충전기 휴지", "과자 충전기 휴지")])
def test_real_requests_still_go_through(node, text, sent):
    assert hear(node, text) == [sent]
