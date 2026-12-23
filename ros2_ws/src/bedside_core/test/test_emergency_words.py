import pytest

from bedside_core.dialog.emergency_words import EMERGENCY, STOP, classify, compact


@pytest.mark.parametrize("text", ["멈춰", "멈춰 줘!", "그만해", "정지", "스톱", "멈추지 마"])
def test_stop(text):
    assert classify(text) == STOP


@pytest.mark.parametrize("text", ["아파", "아 배가 아파요", "숨이 차", "살려 줘", "안 아파"])
def test_emergency(text):          # "안 아파"처럼 헷갈리면 멈추는 쪽
    assert classify(text) == EMERGENCY


def test_emergency_wins_over_stop():
    assert classify("멈춰 너무 아파") == EMERGENCY


@pytest.mark.parametrize("text", ["물 갖다줘", "아파트 얘기 좀 해", "", None])
def test_ordinary(text):
    assert classify(text) is None


def test_compact():
    assert compact(" 물, 줘! ") == "물줘"
