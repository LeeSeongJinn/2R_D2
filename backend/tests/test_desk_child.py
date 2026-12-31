import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.desk_child import Worker, latest_table, nearest, stricter, to_pixels, turn, turned, unturn, use_cards  # noqa: E402

CUP = {"label": "컵", "name": "cup", "box": [64, 48, 128, 96], "angle": [-15, -40]}
TISSUE = {"label": "곽티슈", "name": "tissue_box", "box": [320, 240, 480, 360], "angle": [10, -45]}
CARDS = [((60, 30), [-25, -30]), ((320, 30), [0, -30])]


def apart(a, b):
    return math.dist(a, b)


def line(angle=(-15, -40), state="ok", now=10.0, **kw):
    v = {"face_ok": True, "gaze": {"state": state, "angle": list(angle), "t": 9.9}, "desk_ok": True, "size": (640, 480), "ready": True,
         "items": [CUP, TISSUE], "items_at": 9.5, "cards": CARDS, "spot": (96, 72), **kw}
    return Worker(apart, 8.0).line(now, **v)


def test_yes_and_no_points_are_off_on_the_screen_that_does_not_ask():
    """켜 두면 점 옆의 컵과 병이 빠진다 (2026-12-29 실물)."""
    assert use_cards({}, 20, 8) and not use_cards({"GAZE_CARDS": "0"}, 20, 8) and not use_cards({}, 7, 8)


def test_the_turned_screen_agrees_with_itself():
    """화면만 왼쪽으로 90도 돌린다 (2026-12-31 사용자: 로봇 베이스가 위로). 고른 것은 그대로다."""
    v = turned(line())
    b = v["boxes"][0]
    assert v["aspect"] == 0.75 and v["target"] == 0 and v["spot"] == [0.15, 0.85]
    assert [round(b[k], 6) for k in "xywh"] == [0.1, 0.8, 0.1, 0.1]
    assert turn([1, 0.5]) == [0.5, 0]                    # 오른쪽 끝이 위로
    assert all(math.isclose(a, c) for a, c in zip(unturn([turn([0.2, 0.7])])[0], [0.2, 0.7])) and unturn("x") == "x"
    assert turned(line(desk_ok=False))["spot"] is None


def test_nearest_needs_the_limit():
    things = [("a", [0, 0]), ("b", [10, 0])]
    assert nearest([4, 0], things, apart) == "a"
    assert nearest([6, 0], things, apart) == "b"
    assert nearest([-9, 0], things, apart) is None
    assert nearest(None, things, apart) is None and nearest([0, 0], [], apart) is None


def test_line_gives_ratios_and_what_is_looked_at():
    v = line()
    assert v["target"] == 0 and v["card"] is None and v["spot"] == [0.15, 0.15]
    assert v["boxes"][0] == {"n": 0, "label": "컵", "name": "cup", "x": 0.1, "y": 0.1, "w": 0.1, "h": 0.1}
    assert line(angle=(-25, -31))["card"] == "yes" and line(angle=(1, -30))["card"] == "no"


def test_nothing_is_picked_when_the_desk_camera_is_gone():
    v = line(desk_ok=False)
    assert (v["desk"], v["boxes"], v["target"], v["card"], v["spot"]) == (False, [], None, None, None)


def test_old_items_are_dropped():
    v = line(items_at=6.0)
    assert v["boxes"] == [] and v["target"] is None


def test_found_but_not_usable_is_told():
    """2026-12-29: 책상 점이 옛것이라 곽티슈를 찾고도 뺐는데 화면은 "보이는 물건이 없어요"라고만 했다."""
    out = [{**TISSUE, "why": "책상 밖"}]
    assert line(items=[], skipped=out)["skipped"] == [{"label": "곽티슈", "why": "책상 밖"}]
    assert line(items=[], skipped=out, items_at=6.0)["skipped"] == [] and line(items=[], skipped=out, desk_ok=False)["skipped"] == []


def test_no_calibration_stale_gaze_and_blink_pick_nothing():
    assert line(ready=False)["target"] is None
    old = line(now=11.0, items_at=10.9)
    assert old["target"] is None and old["face"] is False
    v = line(state="blink")
    assert v["blink"] is True and v["target"] is None


def test_cards_too_close_are_not_used():
    near = [((60, 30), [0, -30]), ((90, 30), [5, -30])]
    v = line(angle=(0, -30), cards=near)
    assert v["cards"] == [] and v["card"] is None


def test_points_that_were_not_saved_are_used_again():
    assert latest_table("옛 점", ("새 점", None)) == "새 점"
    assert latest_table("옛 점", None) == "옛 점" and latest_table(None, None) is None


def test_power_strip_is_not_a_tissue():
    from types import SimpleNamespace as O
    found = [O(name="tissue_box", conf=0.97), O(name="tissue_box", conf=0.85), O(name="cup", conf=0.8)]
    assert stricter(lambda frame: found, {"tissue_box": 0.9})(None) == [found[0], found[2]]


def test_to_pixels():
    assert to_pixels([[0.5, 0.25]], (640, 480)) == [[320.0, 120.0]]
    assert to_pixels("x", (640, 480)) is None and to_pixels(None, (640, 480)) is None
