"""먹여주기 화면 (view.py): 가짜 카메라와 가짜 얼굴로 그림이 나오는지, 저장하지 않는지."""
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from bedside_core.safety import joint_path  # noqa: E402
from bedside_perception import mouth as mo  # noqa: E402
from bedside_robot.feeding import view  # noqa: E402

from test_feeding_path import C  # noqa: E402

LINKS = C["limits"]["links"]


class Cam:
    k = (603.0, 603.0, 423.0, 247.0)

    def peek(self):
        return np.full((480, 848, 3), 90, np.uint8), np.full((480, 848), 600, np.uint16), time.monotonic()


def T_of(q):
    """손끝에서 앞(z)을 보는 카메라."""
    p, r = joint_path.frame(q, LINKS)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = r, p
    return T


def make(faces=lambda img: []):
    q = np.asarray(C["start_joints"], float)
    return view.FeedView(Cam(), lambda: q, T_of, LINKS, faces, {}, 0.03, 0.18), q


def test_phase_follows_what_the_robot_says():
    v, _ = make()
    for text, phase, held in [("얼굴을 볼게요. 가만히 계세요", "measuring the face", False), ("과자를 드릴게요", "bringing the snack", True),
                              ("입으로 물고 살짝 당기세요", "waiting for a bite", True), ("홈으로 돌아갈게요", "going home", False)]:
        v.say(text)
        assert v.phase == phase and v.held is held


def test_no_face_still_draws_and_says_so(tmp_path, monkeypatch):
    v, _ = make()
    before = set(os.listdir(tmp_path))
    monkeypatch.chdir(tmp_path)
    v.once()
    jpg = v.jpg()
    assert jpg and jpg[:2] == b"\xff\xd8" and set(os.listdir(tmp_path)) == before          # jpg 한 장만 메모리에. 파일은 없다


def test_found_face_draws_the_mouth_and_the_snack_distance(monkeypatch):
    v, q = make(faces=lambda img: [np.full((478, 2), 400.0)])
    p, r = joint_path.frame(q, LINKS)
    target = p + r[:, 2] * 0.40                                                  # 손끝 앞 40cm
    monkeypatch.setattr(mo, "measure", lambda faces, d, K, T, c: mo.Mouth(target, -r[:, 2], 0.09))
    seen = {}
    real = view.draw
    monkeypatch.setattr(view, "draw", lambda *a: seen.setdefault("args", a) and real(*a))
    v.say("과자를 드릴게요")
    v.once()
    img, faces, m, why, tip, T, K, phase, guard, gap = seen["args"]
    assert m is not None and tip is not None and abs(np.linalg.norm(target - tip) - 0.37) < 1e-6       # 과자 끝은 손끝 앞 3cm
    out = real(img, faces, m, why, tip, T, K, phase, guard, gap)
    assert out.shape == img.shape and (out != img).any()


def test_runs_in_the_background_and_stops_clean():
    v, _ = make()
    v.every = 0.02
    v.start()
    end = time.monotonic() + 2.0
    while v.jpg() is None and time.monotonic() < end:
        time.sleep(0.01)
    assert v.jpg() is not None
    v.stop()
    assert v.jpg() is None and not any(t.is_alive() for t in v.threads)


def test_a_broken_frame_does_not_stop_the_view():
    v, _ = make()
    v.cam = SimpleNamespace(k=Cam.k, peek=lambda: (_ for _ in ()).throw(RuntimeError("카메라 사진이 오지 않아요")))
    v.every = 0.01
    v.start()
    time.sleep(0.1)
    assert all(t.is_alive() for t in v.threads) and v.jpg() is None
    v.stop()


def test_slow_face_finding_does_not_slow_the_picture():
    """얼굴 찾기가 0.2초 걸려도 그림은 카메라 속도로 바뀐다 (2026-12-30 사용자: 화면이 끊긴다)."""
    v, _ = make(faces=lambda img: time.sleep(0.2) or [])
    n, real = [], v.paint
    v.paint = lambda: (real(), n.append(v.drawn))
    v.start()
    time.sleep(1.0)
    v.stop()
    assert len(set(n)) >= 15                                 # 전에는 5장


def test_an_old_face_is_not_shown_as_found(monkeypatch):
    v, _ = make()
    args = []
    monkeypatch.setattr(view, "draw", lambda *a: args.append(a) or a[0])
    v.seen = (time.monotonic() - 2.0, [np.zeros((478, 2))], object(), "")
    v.paint()
    assert args[0][1] == [] and args[0][2] is None
