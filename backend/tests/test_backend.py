"""간호사 화면 서버 (backend/app). ROS 없이 가짜 다리로 본다. 실행: 저장소 최상위에서 python -m pytest backend/tests"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fastapi.testclient import TestClient  # noqa: E402

from backend.app.calls import Calls  # noqa: E402
from backend.app.nurse_main import CardBook, make_app  # noqa: E402

FORM = {"patient": "demo-01", "npo": False, "swallow": "normal", "head_up": True, "fluid_limit_ml": 1500, "allergies": []}
NURSE = {"X-Nurse-Password": "pw"}


class Clock:
    t = datetime(2026, 12, 25, 9, 0)

    def __call__(self):
        self.t += timedelta(seconds=1)
        return self.t


class FakeBridge:
    asked = ()

    def snapshot(self):
        return {"links": {"로봇": True}, "robot": None}

    def release(self, by):
        self.asked += (by,)
        return False, "마이크 신호 없음"


class Used:
    def used_ml(self, now):
        return 200


@pytest.fixture
def ward(tmp_path):
    calls, bridge = Calls(tmp_path / "calls.jsonl", 5, Clock()), FakeBridge()
    book = CardBook(tmp_path / "card.yaml", tmp_path / "history.jsonl", Clock())
    app = make_app(book, Used(), calls, bridge, "pw", "tok")
    return TestClient(app, client=("127.0.0.1", 1)), TestClient(app, client=("192.168.1.7", 1)), calls, bridge, tmp_path


def test_only_the_nurse_can_see_and_change(ward):
    web, _, _, bridge, _ = ward
    body = {"form": FORM, "by": "A", "seen": ""}
    for h in ({}, {"X-Nurse-Password": "x"}):
        assert web.get("/state", headers=h).status_code == web.put("/card", json=body, headers=h).status_code == web.post("/release", json={"by": "A"}, headers=h).status_code == 401
    assert bridge.asked == () and web.get("/state", headers=NURSE).json()["card"]["updated_at"] == ""
    assert web.put("/card", json=body, headers=NURSE).status_code == 200
    d = web.get("/state", headers=NURSE).json()
    assert d["card"]["npo"] is False and d["history"][0]["by"] == "A" and d["used_ml"] == 200
    r = web.put("/card", json=body, headers=NURSE)                       # 오래된 화면에서 저장
    assert r.status_code == 409 and "다른 사람" in r.json()["detail"]


def test_without_a_password_nobody_gets_in(ward, tmp_path):
    app = make_app(None, None, None, None, "")
    assert TestClient(app).get("/state", headers={"X-Nurse-Password": ""}).status_code == 401


def test_korean_password():
    app = make_app(None, None, Calls("/nonexistent/x", 5), FakeBridge(), "간호사")
    r = TestClient(app).post("/release", json={"by": "A"}, headers={"X-Nurse-Password": "간호사".encode()})
    assert r.status_code == 200


def test_calls_are_listed_acked_and_survive_a_restart(ward):
    web, _, calls, _, tmp = ward
    calls.add("금식인데 물을 찾아요", False, "a", "물 줘")
    calls.add("긴급 호출", True, "b", "숨이 차요")
    calls.add("긴급 호출", True, "b", "숨이 차요")                             # voice와 manager 두 곳에서 온 같은 것
    got = web.get("/state", headers=NURSE).json()["calls"]
    assert [c["id"] for c in got] == ["b", "a"] and got[0]["said"] == "숨이 차요"
    assert web.post("/calls/b/ack", json={"by": "A"}, headers=NURSE).status_code == 200
    assert web.post("/calls/x/ack", json={"by": "A"}, headers=NURSE).status_code == 404
    with (tmp / "calls.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"id": "c", "t"')
    again = Calls(tmp / "calls.jsonl", 5)
    assert [(c["id"], bool(c["acked"])) for c in again.list()] == [("a", False), ("b", True)]
    assert again.add("긴급 호출", True, "b") == "b" and len(again.list()) == 2          # 다시 켜졌을 때 manager가 다시 보내도 울리지 않는다
    text = (tmp / "calls.jsonl").read_text(encoding="utf-8")
    assert "숨이" not in text and "물 줘" not in text                                   # 환자가 한 말은 적지 않는다


def test_unacked_calls_are_never_dropped(ward):
    calls = ward[2]
    for k in range(9):
        calls.add(f"r{k}", False, str(k))
    assert len(calls.list()) == 9
    for k in range(9):
        calls.ack(str(k), "A")
    calls.add("new", False, "n")
    assert len(calls.list()) == 5 and calls.list()[0]["id"] == "n"


def test_alerts_from_this_pc_or_with_the_token(ward):
    web, far, calls, _, _ = ward
    body = {"kind": "확인 요청", "reason": "표정이 평소와 달라요"}
    assert web.post("/alerts", json=body).status_code == 200
    assert far.post("/alerts", json=body).status_code == 401
    assert far.post("/alerts", json=body, headers={"X-Alert-Token": "tok"}).status_code == 200
    assert web.post("/alerts", json={"kind": "", "reason": ""}).status_code == 422
    (c,) = calls.list()                                                               # 확인 전에는 하나로 모은다
    assert c["n"] == 2 and not c["urgent"]
    calls.ack(c["id"], "A")
    web.post("/alerts", json=body)
    assert len(calls.list()) == 2


def test_release_reason_reaches_the_screen(ward):
    web, _, _, bridge, _ = ward
    assert web.post("/release", json={"by": "A"}, headers=NURSE).json() == {"ok": False, "reason": "마이크 신호 없음"} and bridge.asked == ("A",)


def test_full_disk_still_rings(ward, monkeypatch):
    calls = ward[2]
    monkeypatch.setattr(type(calls.path), "open", lambda *a, **k: (_ for _ in ()).throw(OSError(28, "No space left")))
    calls.add("긴급 호출", True, "z")
    assert calls.list()[0]["id"] == "z" and "저장하지 못" in calls.lost
    assert json.dumps(calls.list())
