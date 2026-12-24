import pytest

from bedside_core.dialog.emergency_words import EMERGENCY, STOP, classify, compact, wants_help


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


@pytest.mark.parametrize("text", ["멈처", "움직이지 마", "오지 마세요", "위험해"])
def test_more_stops(text):
    assert classify(text) == STOP


@pytest.mark.parametrize("text", ["숨쉬기가 힘들어", "숨이 가빠", "호흡이 곤란해", "손이 끼었어요", "아야!", "아야, 손", "아악", "피가 나요", "피 나", "쓰러질 것 같아", "응급이에요"])
def test_more_emergencies(text):
    assert classify(text) == EMERGENCY


@pytest.mark.parametrize("text", ["약을 받아야 돼", "커피나 한 잔 줘", "커피가 나왔어", "음악 틀어 줘", "악기 소리"])
def test_words_that_only_look_like_a_cry(text):
    assert classify(text) is None and classify(text, moving=True) is None


@pytest.mark.parametrize("text", ["잠깐만요", "하지 마", "안 돼!", "비켜", "부딪히겠어"])
def test_everyday_words_stop_only_while_moving(text):
    assert classify(text) is None and classify(text, moving=True) == STOP


@pytest.mark.parametrize("text", ["속이 안 좋아", "선생님 불러 줘", "넘어졌어", "누구 없어요"])
def test_help(text):
    assert wants_help(text) and classify(text) is None
