"""테이블 저장과, 말로 그때를 찾기."""
from datetime import date, datetime, timedelta, timezone

import pytest

from bedside_core.dialog.commands import table_name, wants_table, wants_undo
from bedside_core.memory.tables import Tables, When, brief, look_for, match, say_table, when

NOW = datetime(2026, 12, 28, 12, 0)                    # 월요일
KST = timezone(timedelta(hours=9))


def e(i, t, name=""):
    return {"id": i, "t": t + "+09:00", "name": name, "objects": []}


ALL = [e("old", "2026-12-20T19:00:00"), e("eve1", "2026-12-27T19:10:00"), e("eve2", "2026-12-27T20:30:00"), e("night", "2026-12-28T01:30:00"),
       e("morn", "2026-12-28T08:00:00", "밥 먹을 때"), e("last", "2026-12-28T11:30:00")]


def find(text):
    return [x["id"] for x in match(ALL, look_for(text, ALL, NOW))]


def test_save_and_read_back(tmp_path):
    clock = [datetime(2026, 12, 28, 11, 30, 5, tzinfo=KST)]
    t = Tables(tmp_path, lambda: clock[0])
    a = t.save(" 아침  먹을 때 ", [{"label": "cup", "name": "컵", "x": 0.6, "y": 0.1}])
    clock[0] += timedelta(hours=1)
    b = t.save("", [])
    assert a["t"] == "2026-12-28T11:30:05+09:00" and a["name"] == "아침 먹을 때"          # 날짜, 시각, 시간대
    again = Tables(tmp_path)                              # 껐다 켜도
    assert again.all() == [a, b] and again.get(a["id"]) == a and again.get("없음") is None
    assert brief(a) == {"id": a["id"], "t": a["t"], "name": "아침 먹을 때", "items": ["컵"]}


def test_broken_files_are_skipped(tmp_path):
    t = Tables(tmp_path)
    good = t.save("", [])
    for name, body in (("a.json", "{"), ("b.json", "[]"), ("c.json", '{"id": "c", "t": "언제", "name": "", "objects": []}'), ("d.json", '{"id": "d", "t": "2026-12-28T00:00:00", "name": "", "objects": [3]}')):
        (t.dir / name).write_text(body, encoding="utf-8")
    assert t.all() == [good]


@pytest.mark.parametrize("text, want", [
    ("어제 저녁 7시 10분 테이블", When(date(2026, 12, 27), "저녁", 7, 10)), ("그저께 점심", When(date(2026, 12, 26), "점심")), ("3일 전 테이블", When(date(2026, 12, 25))),
    ("이틀 전", When(date(2026, 12, 26))), ("12월 5일 오후 세 시 반", When(date(2026, 12, 5), "오후", 3, 30)), ("12월 30일", When(date(2025, 12, 30))), ("28일 아침", When(date(2026, 12, 28), "아침")),
    ("30일", When(date(2026, 11, 30))), ("2025년 3월 1일", When(date(2025, 3, 1))), ("토요일 밤", When(date(2026, 12, 26), "밤")), ("지난주 월요일", When(date(2026, 12, 21))), ("월요일", When(date(2026, 12, 28))),
    ("열두 시", When(None, "", 12)), ("열한시", When(None, "", 11)), ("다섯 시", When(None, "", 5)), ("아까 테이블", When(last=True)), ("2월 30일", When(date.min)), ("테이블", When()), ("두 시간", When()),
])
def test_when(text, want):
    assert when(text, NOW) == want


@pytest.mark.parametrize("text, ids", [
    ("어제 저녁 테이블로 해 줘", ["eve2", "eve1"]), ("어제 저녁 7시 테이블로 해 줘", ["eve1"]), ("어제 8시 반", ["eve2"]), ("어제 오전 7시", []), ("어제 밤", ["night", "eve2", "eve1"]), ("어제 밤 1시 반", ["night"]),
    ("오늘 새벽", ["night"]), ("12월 20일 테이블", ["old"]), ("밥 먹을 때 테이블 불러와", ["morn"]), ("오늘 아침", ["morn"]), ("마지막에 저장한 테이블 불러와", ["last"]), ("저장한 테이블 불러와", ["last"]), ("5월 1일", []), ("2월 30일", []), ("어제 25시", []),
])
def test_match(text, ids):
    assert find(text) == ids


def test_a_name_from_the_llm():
    assert [x["id"] for x in match(ALL, When(name="밥 먹을 때"))] == ["morn"] and match(ALL, When(name="생일")) == []
    assert [x["id"] for x in match(ALL, When(date(2026, 12, 20), name="생일"))] == ["old"]


def test_words_to_say():
    assert say_table(ALL[1], NOW) == "어제 오후 7시 10분에 저장한 테이블" and say_table(ALL[4], NOW) == "오늘 오전 8시에 저장한 '밥 먹을 때' 테이블"
    assert say_table(e("a", "2025-01-02T00:05:00"), NOW) == "2025년 1월 2일 오전 12시 5분에 저장한 테이블"


@pytest.mark.parametrize("text, kind", [
    ("지금 테이블 저장해", "save"), ("지금 이 테이블 저장해 줘", "save"), ("이대로 저장해", "save"), ("책상 기억해 줘", "save"), ("테이블을 아침 먹을 때로 저장해", "save"),
    ("어제 저녁 테이블로 해 줘", "load"), ("어제 저장한 테이블 불러와", "load"), ("저장한 거 불러와", "load"), ("12월 28일 아침 테이블 불러와", "load"), ("어제 저녁처럼 해 줘", "load"), ("어제 저녁 테이블로 되돌려줘", "load"), ("28일 책상 그대로 재현해 줘", "load"),
    ("테이블 저장하지 마", ""), ("되돌려줘", ""), ("원래대로 돌려놔", ""), ("테이블 원위치로 돌려놔", ""), ("컵 줘", ""), ("테이블 치워 줘", ""), ("어제 잠을 못 잤어", ""), ("오늘 날씨 알려 줘", ""), ("저장", ""), ("7시에 약 줘", ""), ("책상에 있는 컵 줘", ""), ("저장 말고 취소", ""),
])
def test_which_command(text, kind):
    assert wants_table(text) == kind
    assert wants_undo(text) == (text in ("되돌려줘", "원래대로 돌려놔", "테이블 원위치로 돌려놔"))


@pytest.mark.parametrize("text, name", [("지금 테이블 저장해", ""), ("이대로 저장해", ""), ("지금 상태로 저장해", ""), ("지금 테이블 이대로 저장해", ""), ("아침 먹을 때로 저장해", "아침 먹을 때"), ("지금 테이블을 아침 먹을 때로 저장해 줘", "아침 먹을 때"),
                                        ("테이블 손님 올 때라고 저장해", "손님 올 때"), ("이 테이블 공부로 기억해 줘", "공부")])
def test_name(text, name):
    assert table_name(text) == name
