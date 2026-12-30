"""실물 시험 프로그램의 홈으로 가기. 가짜 팔만 쓴다."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
import real_trial as rt  # noqa: E402
from bedside_robot.act_mock import MockJointArm  # noqa: E402

CFG = rt.load_config(rt.config_path(rt.ROOT, "act.yaml"))
CFG["loop"].update(poll_s=0.001, start_wait_s=0.02)
CFG["speed"]["tip_max"] = CFG["speed"]["low"]["tip_max"] = 1e9


class Watch:
    why = ""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def __call__(self):
        return self.why


TOP = np.radians([0, 2.83, 68.06, 0, 109.11, 90])
LINKS = CFG["limits"]["links"]
LOW = rt.joint_path.line(TOP, [0.36, 0.08, 0.15], LINKS)[-1]


@pytest.fixture
def arm():
    return MockJointArm(LOW, fast=2000.0)


def test_from_low_it_goes_straight_up_first(arm, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "")
    p0 = rt.joint_path.pose(LOW, CFG["limits"]["links"])[0]
    assert p0[2] < 0.3 and rt.start_at_home(arm, copy.deepcopy(CFG), Watch()) and rt.at_home(arm, CFG)
    first = [rt.joint_path.pose(q, CFG["limits"]["links"])[0] for q in arm.log[0][1]]
    assert len(arm.log) == 2 and all(np.linalg.norm(p[:2] - p0[:2]) < 1e-3 for p in first) and first[-1][2] >= 0.374


def test_no_means_no_motion_and_home_is_left_alone(arm, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "q")
    assert not rt.start_at_home(arm, CFG, Watch()) and arm.log == []
    arm.q = np.array(CFG["start_joints"])
    assert rt.start_at_home(arm, CFG, Watch()) and arm.log == []


def test_strange_pose_is_refused_before_moving(arm, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: "")
    arm.q = LOW + [0, 0, 0, 0.8, 0, 0]
    assert not rt.start_at_home(arm, CFG, Watch()) and arm.log == [] and "못함" in capsys.readouterr().out


def test_contact_on_the_way_home_stops(arm, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "")
    arm.fast, start = 1.0, arm.start_path
    arm.start_path = lambda p, s: (start(p, s), setattr(arm, "push", np.array([0, 0, CFG["force"]["travel"] + 1])))
    assert not rt.start_at_home(arm, CFG, Watch()) and arm.stops == 1 and len(arm.log) == 1


def test_far_low_pose_is_lifted_before_pulled_in(arm, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "")
    links = CFG["limits"]["links"]
    far = LOW
    while np.hypot(*rt.joint_path.pose(far, links)[0][:2]) < 0.55:
        p = rt.joint_path.pose(far, links)[0]
        far = rt.joint_path.line(far, [p[0] * 1.05, p[1] * 1.05, 0.145], links)[-1]
    arm.q, p0 = far.copy(), rt.joint_path.pose(far, links)[0]
    assert rt.start_at_home(arm, copy.deepcopy(CFG), Watch()) and len(arm.log) == 3
    lift = [rt.joint_path.pose(q, links)[0] for q in arm.log[0][1]]
    assert all(np.linalg.norm(p[:2] - p0[:2]) < 1e-3 for p in lift) and lift[-1][2] > p0[2] + 0.09


def _go(arm, monkeypatch, tmp_path, seen, ok=True):
    """--go로 한 번. 무엇이든 물으면 실패한다. 돌아온 값, 기다린 초, 뽑기를 시작한 자세들."""
    from types import SimpleNamespace
    waits, began, real_run, real_sleep = [], [], rt.ActRun, rt.time.sleep
    cfg = copy.deepcopy(CFG)
    cfg["model"] = rt.pick_model(cfg)

    class Run:
        def __init__(self, cfg, arm, cam, policy, watch, *more):
            self.arm, self.before = arm, more[1]

        def run(self):
            assert self.before("내려가기") == ""
            began.append(self.arm.joints())
            return SimpleNamespace(ok=ok, reason="" if ok else "갑 전체가 안 보여요", widths=[], segments=1, peak_n=1.0, closed_at=[], aim=None, trace=[])
    monkeypatch.setattr("builtins.input", lambda text: pytest.fail("물었다: " + text))
    monkeypatch.setattr(rt.time, "sleep", lambda s: waits.append(s) if s == cfg["go_wait_s"] else real_sleep(s))
    monkeypatch.setattr(rt, "see_box", lambda *_: seen)
    monkeypatch.setattr(rt, "box_finder", lambda *_: None)
    monkeypatch.setattr(rt, "aimer", lambda *_: None)
    monkeypatch.setattr(rt, "LOG", tmp_path / "logs/act_trials.jsonl")
    monkeypatch.setattr(rt, "ActRun", lambda cfg, arm, cam, *more: (Run if cam else real_run)(cfg, arm, cam, *more))   # 홈으로 가는 길은 진짜 코드
    return rt.trial(arm, cfg, "카메라", None, None, Watch(), False, go_on=True), waits, began


def test_go_asks_nothing_but_warns_and_waits_before_the_first_move(arm, monkeypatch, tmp_path, capsys):
    code, waits, began = _go(arm, monkeypatch, tmp_path, [0.9])
    out = capsys.readouterr().out
    assert code == 0 and waits == [CFG["go_wait_s"]] and "비상정지" in out and out.index("비상정지") < out.index("홈에 왔습니다")
    assert len(began) == 1 and np.allclose(began[0], CFG["start_joints"], atol=0.02) and rt.at_home(arm, CFG)
    assert len(out.splitlines()) == 5 and "참고" not in out and "mm" not in out      # 알림, 홈, 갑 찾음, 결과, 홈
    assert '"person": ""' in (tmp_path / "logs/act_trials.jsonl").read_text(encoding="utf-8")


def test_go_still_stops_without_a_box_or_after_a_failure(arm, monkeypatch, tmp_path, capsys):
    code, _, began = _go(arm, monkeypatch, tmp_path, [])
    assert code == 1 and began == []
    capsys.readouterr()
    code, _, began = _go(arm, monkeypatch, tmp_path, [0.9], ok=False)
    assert code == 1 and len(began) == 1 and np.allclose(arm.joints(), began[0])        # 멈춘 뒤 스스로 움직이지 않는다
    assert "멈춤: 갑 전체가 안 보여요" in capsys.readouterr().out                         # 멈춘 이유는 줄여도 꼭 보인다


def test_open_works_without_a_camera(arm, monkeypatch):
    def no_camera():
        raise RuntimeError("No device connected")
    opened, arm.q = [], np.array(CFG["start_joints"])
    arm.open_gripper = lambda: opened.append(1)
    for name, f in (("connect", lambda *a: arm), ("topic_camera", no_camera), ("Camera", no_camera)):
        monkeypatch.setattr(rt, name, f)
    monkeypatch.setattr(sys, "argv", ["real_trial.py", "--open"])
    assert rt.main() == 0 and opened == [1] and arm.log == []


def test_open_only_opens_at_home_and_never_moves_the_arm(arm, monkeypatch):
    opened = []
    monkeypatch.setattr(arm, "open_gripper", lambda: opened.append(1))
    assert rt.open_only(arm, CFG) == 1 and opened == []
    arm.q = np.array(CFG["start_joints"])
    assert rt.open_only(arm, CFG) == 0 and opened == [1] and arm.log == []


def test_enter_in_the_window_is_ignored_but_other_keys_stop():
    w = rt.Watch(None)
    for k in (-1, 13, 10, 141, 225, 0x100000 | 13):
        w.key(k)
        assert w.why == ""
    for k in (32, ord("q"), 27):
        w.why = ""
        w.key(k)
        assert "카메라 창" in w.why


def _depth(q, box, hand, k, shape=(480, 848)):
    """바닥(0)과 높이 0.118m 갑 윗면만 있는 깊이 그림. box: (x, y, 돌린 각)"""
    p, r = rt.joint_path.frame(q, LINKS)
    at, rot = p - r[:, 2] * 0.213 + r @ hand[:3, 3] / 1000, r @ hand[:3, :3]
    v, u = np.mgrid[0:shape[0], 0:shape[1]]
    ray = np.stack([(u - k[2]) / k[0], (v - k[3]) / k[1], np.ones(shape)], -1) @ rot.T
    s = (0.118 - at[2]) / ray[..., 2]
    x, y, c, n = at[0] + ray[..., 0] * s - box[0], at[1] + ray[..., 1] * s - box[1], np.cos(box[2]), np.sin(box[2])
    top = (abs(c * x + n * y) < 0.059) & (abs(c * y - n * x) < 0.059)
    return np.where(top, s, -at[2] / ray[..., 2])


def test_box_is_measured_and_outside_distance_is_right():
    hand, k = np.load(rt.ROOT / "ros2_ws/src/bedside_perception/config/flange_to_cam.npy"), (603.0, 603.0, 423.0, 247.0)
    q = rt.joint_path.line(TOP, [0.42, 0.05, 0.34], LINKS)[-1]
    corners, short = rt.measure_box(_depth(q, (0.45, 0.02, 0.5), hand, k), k, q, hand, 0.213, CFG)
    off = rt.outside(corners, short, CFG)
    assert np.allclose(corners.mean(0), [0.45, 0.02], atol=0.006) and off((0.45, 0.02)) == 0
    assert off((0.45 + 0.149 * np.cos(0.5), 0.02 + 0.149 * np.sin(0.5))) == pytest.approx(0.09, abs=0.012)
    assert rt.measure_box(_depth(q, (3.0, 3.0, 0.0), hand, k), k, q, hand, 0.213, CFG) is None


def test_slow_only_lowers_the_speed():
    v, s = CFG["speed"], rt.pick_speed(CFG["speed"], True)
    assert s["tip"] < v["tip"] and s["joint"] < v["joint"] and s["tip"] <= v["low"]["tip"]
    assert (s["tip_max"], s["low"], s["margin"]) == (v["tip_max"], v["low"], v["margin"]) and rt.pick_speed(v, False) == v
    a = np.array(CFG["start_joints"])
    b = [a + [0.6, 0, 0, 0, 0, 0]]           # 너무 짧으면 가장 짧은 시간(min_s)에 걸려 비교가 안 된다
    assert rt.joint_path.duration(a, b, CFG["limits"], s) > 1.9 * rt.joint_path.duration(a, b, CFG["limits"], v)


def test_tissue_model_is_smolvla_and_keeps_the_shared_values():
    m = rt.pick_model(CFG)
    assert m["name"] == "tissue-smolvla" and len(m["sha256"]) == 64 and m["port"] != CFG["smolvla_pour"]["port"] and m["task"]      # 붓기 모델과 함께 켜 둔다
    assert all(m[k] == CFG["model"][k] for k in ("host", "timeout_s", "chunk"))


def test_broken_or_unknown_compressed_picture_is_refused():
    from cam import decode_color, decode_depth
    with pytest.raises(ValueError):
        decode_color(b"not a picture")
    for data, fmt in ((bytes(20), "16UC1; compressedDepth png"), (bytes(20), "16UC1; compressedDepth rvl"), (bytes(20), "32FC1; compressedDepth png")):
        with pytest.raises(ValueError):
            decode_depth(data, fmt)


def test_without_the_window_nothing_is_drawn_and_other_stops_still_work(monkeypatch):
    """통합 프로그램은 카메라 창을 띄우지 않는다. 말과 화면의 멈춤(ear)과 Ctrl+C는 그대로다."""
    import signal
    import cv2
    monkeypatch.setattr(cv2, "imshow", lambda *a: pytest.fail("창을 띄움"))
    w = rt.Watch(lambda: (np.zeros((4, 4, 3), np.uint8), 0.0))
    w.window = False
    assert w() == ""
    w.ear = lambda: "사람이 말로 멈춤"
    assert w() == "사람이 말로 멈춤"
    w.why, w.ear = "", lambda: ""
    with w:
        signal.raise_signal(signal.SIGINT)
        assert w() == "사람이 멈춤"
