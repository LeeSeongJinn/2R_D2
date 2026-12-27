"""입 위치 보기 도구 (tools/probe/mouth_look.py). 카메라·로봇 없음."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "probe"))
import mouth_look as ml  # noqa: E402

FRAME = (np.zeros((4, 4, 3), np.uint8), np.zeros((4, 4)), np.eye(3))


def run(monkeypatch, poses):
    used = []
    monkeypatch.setattr(ml.mouth, "measure", lambda px, depth, K, T, c: used.append(T) or "입")
    q = iter(np.array(p, float) for p in poses)
    shot = ml.shooter(lambda: FRAME, lambda img: ["얼굴"], {}, (lambda: next(q)) if poses else None, lambda now: now[0] * np.eye(4))
    return shot, used


def test_robot_pose_is_used(monkeypatch):
    shot, used = run(monkeypatch, [[3.0] * 6, [3.0] * 6])
    assert shot() == "입" and used[0][0, 0] == 3.0


def test_refuses_while_the_arm_moves(monkeypatch):
    shot, used = run(monkeypatch, [[3.0] * 6, [3.01] * 6])
    with pytest.raises(ml.mouth.NotSeen, match="움직이는 중"):
        shot()
    assert not used


def test_without_a_robot_it_measures_from_the_camera(monkeypatch):
    shot, used = run(monkeypatch, [])
    assert shot() == "입" and np.array_equal(used[0], np.eye(4))
