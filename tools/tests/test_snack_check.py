"""먹여주기의 과자 확인: 모델이 과자를 알 때만 덧붙고, 못 보면 가지 않는다. 카메라, 모델, 로봇 없음."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/act"), str(ROOT / "tools/tests")]
import eyes  # noqa: E402
from test_snack_photos import setup  # noqa: E402  (로봇 패키지 경로도 넣는다)
from bedside_perception import snack  # noqa: E402
from bedside_robot.feeding import camera  # noqa: E402
from bedside_robot.feeding import path as feed  # noqa: E402
from bedside_robot.feeding.path import NoWay  # noqa: E402


def model(tmp_path, classes):
    (tmp_path / "m").mkdir()
    (tmp_path / "m/info.json").write_text(json.dumps({"dataset": {"classes": classes}}))
    return {"rfdetr": "m"}


def finder(seen, monkeypatch):
    """깊이로 재는 것은 test_snack.py가 본다. 여기서는 잰 자리를 주고, 모델에게 확인하는 부분만 본다."""
    f = setup((0.47, -0.05))
    fx, fy, cx, cy = f.eye(f.arm.joints())[0][[0, 1, 0, 1], [0, 1, 2, 2]]
    f.cam.depth = lambda: (f.cam.read()[1], (fx, fy, cx, cy))
    got = snack.Snack(0.47, -0.05, 10.0, 0.04, 0.05, 0.01, snack.Plate(0.47, -0.05, 0.09, 0.0, -0.005))
    monkeypatch.setattr(snack, "find", lambda shot, c: got)
    c = feed.settings(ROOT)
    return camera.finder(ROOT, f.arm, f.cam, c["limits"]["links"], c["plate"], c["snack"], seen)


def orange(img, home):
    assert home                                   # 홈에서만 가림막을 쓴다
    return [(img == (40, 80, 160)).all(2)], []


def test_a_model_that_does_not_know_snacks_changes_nothing(tmp_path):
    assert eyes.snack_check(lambda: pytest.fail("모델을 켰다"), model(tmp_path, ["cup"]), tmp_path) is None


def test_a_model_that_knows_snacks_is_asked(tmp_path):
    see = [SimpleNamespace(label="cup", mask=1), SimpleNamespace(label="snack", mask=2)]
    asked = []
    e = SimpleNamespace(knows=["cup", "snack"], find=lambda img, whole: asked.append(whole) or see)
    look = eyes.snack_check(lambda: e, model(tmp_path, ["cup", "snack"]), tmp_path)
    assert look("img", True) == ([2], [1]) and look("img", False) == ([2], [1]) and asked == [False, True]


def test_the_place_still_comes_from_depth_when_the_model_agrees(monkeypatch):
    assert finder(None, monkeypatch)()[:3] == finder(orange, monkeypatch)()[:3] == (0.47, -0.05, 10.0)


def test_no_snack_there_means_no_way(monkeypatch):
    with pytest.raises(NoWay, match="과자로 보이지"):
        finder(lambda img, home: ([], []), monkeypatch)()
    with pytest.raises(NoWay, match="과자로 보이지"):                       # 다른 곳의 과자
        finder(lambda img, home: ([np.roll(orange(img, home)[0][0], 120, 1)], []), monkeypatch)()


def test_a_silent_model_means_no_way(monkeypatch):
    def dead(img, home):
        raise RuntimeError("RF-DETR이 답하지 않습니다")
    with pytest.raises(NoWay, match="답하지"):
        finder(dead, monkeypatch)()
