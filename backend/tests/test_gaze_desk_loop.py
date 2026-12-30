"""환자 화면의 책상 시선(desk_loop.py): 물건 찾기의 거르기, 시선 자리, 책상 점 저장. 카메라와 모델 없이 돈다."""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as N

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gaze"))
pytest.importorskip("PIL")
import desk_loop as dl  # noqa: E402

CORNERS = [(100, 100), (540, 100), (540, 440), (100, 440)]


def obj(label, *box):
    return N(label=label, name=label, conf=0.9, box=box, poly=[])


@pytest.fixture
def state(monkeypatch):
    table = dl.make_table(grid=(45, 45), eye=(55, 60), corners=CORNERS)
    s = {"table": table, "items": [], "skipped": [], "cards": True, "desk": N(ok=True, frame=np.zeros((480, 640, 3), np.uint8), t=time.time()),
         "seg": lambda f: [obj("컵", 400, 300, 440, 360), obj("물통", 200, 220, 240, 330), obj("휴지", 80, 70, 120, 110), obj("충전기", 300, 0, 340, 20)]}
    monkeypatch.setattr(dl, "S", s)
    return s


def test_find_sorts_and_skips(state):
    items, skipped, err = dl.find()
    assert not err and [i["label"] for i in items] == ["물통", "컵"]             # 왼쪽부터
    assert {i["label"]: i["why"] for i in skipped} == {"휴지": "예/아니오 카드 옆", "충전기": "책상 밖"}
    state["cards"] = None                                                     # 예·아니오 점을 안 쓰면 그 옆의 물건도 고른다
    assert [i["label"] for i in dl.find()[0]] == ["휴지", "물통", "컵"]
    state["desk"].t -= 2
    assert dl.find()[2] and not dl.find()[0]


def test_spot_is_drawn_on_the_thing_not_behind_it(state):
    state["items"] = dl.find()[0]
    bottle = state["items"][0]
    want = state["table"].px(*bottle["xy"])
    assert max(abs(a - b) for a, b in zip(dl.seen_at(state["table"], bottle["angle"]), want)) <= 2


def test_table_is_saved_and_old_items_are_dropped(state, monkeypatch, tmp_path):
    monkeypatch.setattr(dl.gr, "SETUP", str(tmp_path / "new" / "setup.json"))
    state["items"] = [1]
    table = dl.make_table(grid=[40, 45], eye=[55, 60], corners=CORNERS)
    dl.use_table(table)
    assert state["table"] is table and state["items"] == [] and table.cards == table.points[:2]
    assert json.loads((tmp_path / "new/setup.json").read_text())["grid"] == [40, 45]
