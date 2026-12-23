"""손목 카메라 컵 집기: 좌표 계산, 말 해석, 안전하게 멈추는지 (장비 없이)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from leash_arm.config import load_config
from leash_arm.gates import ActionGate, TaskGate
from leash_arm.hw.io import ScriptIO
from leash_arm.hw.wrist import (Cup, PickError, WristPicker, choose, cloud, find_target, is_negative, measure_cup,
                                pose_to_T, table_height)
from leash_arm.llm import MockLLM
from leash_arm.robot import make_robot
from leash_arm.world import MockWorld

ROOT = Path(__file__).resolve().parents[1]
TABLE = 53.0


def render(cup_xy, h, r, flange, X, K, shape=(480, 848)):
    """위가 열린 컵(옆면 + 안쪽 바닥)과 테이블을 카메라에서 본 깊이 그림."""
    T = pose_to_T(flange) @ X
    v, u = np.mgrid[0:shape[0], 0:shape[1]]
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(shape)], -1) @ T[:3, :3].T
    o = T[:3, 3]
    best = (TABLE - o[2]) / d[..., 2]
    p = o + d * best[..., None]
    inside = np.hypot(p[..., 0] - cup_xy[0], p[..., 1] - cup_xy[1]) < r
    best = np.where(inside, np.minimum(best, (TABLE + 5 - o[2]) / d[..., 2]), best)
    for z in np.arange(TABLE, TABLE + h + .1, 1.0):              # 벽 두께 3mm인 고리를 쌓는다
        t = (z - o[2]) / d[..., 2]
        q = o + d * t[..., None]
        rad = np.hypot(q[..., 0] - cup_xy[0], q[..., 1] - cup_xy[1])
        best = np.where((rad < r) & (rad > r - 3), np.minimum(best, t), best)
    return best


@pytest.fixture
def geo():
    K = np.array([[615.0, 0, 424], [0, 615.0, 240], [0, 0, 1]])
    return K, np.load(ROOT / "config" / "flange_to_cam.npy"), [367.0, 8.0, 423.0, 30.0, 180.0, 30.0]


@pytest.mark.parametrize("dx,dy,yaw", [(0, 0, 0), (60, 20, 0), (-60, -20, 0), (0, 0, 40)])
def test_open_cup_center_from_wrist_camera(geo, dx, dy, yaw):
    K, X, fl = geo
    fl = [*fl[:3], fl[3] + yaw, fl[4], fl[5]]
    c = (pose_to_T(fl) @ X)[:2, 3] + [dx, dy]
    w = load_config()["wrist"]
    rng = np.random.default_rng(0)
    depth = render(c, 90, 38, fl, X, K)
    depth = depth + rng.normal(0, 1.0, depth.shape)
    T = pose_to_T(fl) @ X
    table = table_height(cloud(depth, K, T, step=4), w["table_z_range"])
    assert abs(table - TABLE) < 1.5
    cup = measure_cup(cloud(depth, K, T), table, w)
    assert np.hypot(cup.x - c[0], cup.y - c[1]) < 3
    assert abs(cup.height - 90) < 4 and abs(cup.diameter - 76) < 6


def test_lying_or_flat_things_are_not_cups():
    w = load_config()["wrist"]
    rng = np.random.default_rng(0)
    box = np.c_[rng.uniform(0, 200, 5000), rng.uniform(0, 40, 5000), np.full(5000, TABLE + 80)]
    with pytest.raises(PickError):
        measure_cup(box, TABLE, w)
    with pytest.raises(PickError):
        table_height(np.c_[box[:, :2], np.full(5000, 300.0)], w["table_z_range"])


def test_words():
    w = load_config()["wrist"]
    assert find_target("빨간컵 잡아", w)[1] == ["red cup"]
    assert "cup" in find_target("컵 집어 줘", w)[1]
    assert find_target("가위 잡아", w) is None and find_target("칼 줘", w) is None
    assert is_negative("컵 잡지 마") and not is_negative("컵 잡아 줘")


def test_choose_merges_and_refuses_ambiguous():
    w = load_config()["wrist"]
    a, a2 = Cup("cup", 300, 0, 143, 53, 76, .9), Cup("red cup", 303, 1, 143, 53, 76, .5)
    b = Cup("cup", 300, 250, 143, 53, 76, .8)
    assert choose([a, a2], ["red cup"], w) is a
    for cups, want in (([a, b], ["cup"]), ([a], ["blue cup"]), ([], ["cup"]),
                       ([a, Cup("blue cup", 300, 100, 143, 53, 76)], ["blue cup"])):
        with pytest.raises(PickError):
            choose(cups, want, w)


# ───────── 말 → 잡기 → 놓기 (모의 로봇) ─────────
def _tool():
    tools = str(ROOT / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    spec = importlib.util.spec_from_file_location("pick_by_voice", ROOT / "tools" / "pick_by_voice.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def rig():
    cfg = load_config()
    w = MockWorld(cfg, [{"label": "red_cup", "pos": [380, 0, 0]}])
    cfg["wrist"]["grasp_dz"] = cfg["robot"]["grasp_dz"]
    cfg["mock"]["held_width_mm"] = 76
    robot, grip = make_robot(cfg, w)
    io = ScriptIO(["y"] * 5)
    p = WristPicker(cfg, robot, grip, ActionGate(cfg), io.say)
    cup = Cup("red cup", 380, 0, 90, 0, 76)
    m, gate = _tool(), TaskGate(cfg, MockLLM(cfg))
    return cfg, w, robot, p, cup, io, lambda t, cups=None, **k: m.handle(
        t, cfg, p, lambda want=None: ([cup] if cups is None else cups, [], 0.0), gate, io, **k)


def test_say_pick_then_release_never_hands_over(rig):
    cfg, w, robot, p, cup, io, say = rig
    assert say("빨간 컵 잡아 줘") == "picked" and w.held is not None
    assert say("컵 잡아") == "ignored" and w.held is not None
    xy = np.array([t[0][:2] for t in robot.trace])
    assert np.linalg.norm(xy - cfg["handover_point"][:2], axis=1).min() > 150     # 건네주기 지점 근처에도 안 간다
    assert say("내려놔") == "released" and w.held is None
    assert np.hypot(*(w.get("red_cup_0").p[:2] - [380, 0])) < 1


@pytest.mark.parametrize("text,out", [("", "ignored"), ("컵 잡지 마", "ignored"), ("가위 잡아", "ignored"),
                                      ("컵 던져", "refused"), ("놔", "ignored")])
def test_no_motion_for_other_words(rig, text, out):
    robot, say = rig[2], rig[-1]
    assert say(text) == out and robot.trace == []


def test_answer_no_means_no_motion(rig):
    robot, io, say = rig[2], rig[5], rig[-1]
    io.answers = ["n"]
    assert say("컵 잡아") == "cancelled" and robot.trace == []


def test_cup_outside_workspace_is_refused_before_motion(rig):
    robot, say = rig[2], rig[-1]
    with pytest.raises(PickError):
        say("컵 잡아", cups=[Cup("red cup", 800, 0, 90, 0, 76)])
    assert robot.trace == []


def test_touch_while_descending_stops_and_goes_up(rig, monkeypatch):
    cfg, w, robot, p, cup, io, say = rig
    monkeypatch.setattr(robot, "tool_force", lambda: np.array([0, 0, 20.0 if robot.xyz[2] < 120 and robot.target is not None
                                                               and robot.target[2] < 120 else 0, 0, 0, 0]))
    with pytest.raises(PickError, match="잡기 전에 닿아서"):
        say("컵 잡아")
    assert min(t[0][2] for t in robot.trace) > 110 and robot.current_xyz()[2] == cfg["robot"]["travel_z"] and w.held is None


def test_wrong_width_is_a_miss(rig):
    cfg, w, robot, p, cup, io, say = rig
    cfg["mock"]["held_width_mm"] = 20
    assert say("컵 잡아") == "missed" and p.held is None


def test_grasp_never_below_table_clearance():
    from leash_arm.hw.wrist import make_plan
    cfg = load_config()
    plan, _ = make_plan(cfg, Cup("cup", 380, 0, TABLE + 50, TABLE, 60), [30, 179.94, 29.8])
    assert plan.keyposes[1].xyz[2] >= TABLE + cfg["wrist"]["table_clear_mm"]


def test_color_and_depth_pair_by_nearest_time():
    from leash_arm.hw.wrist import nearest
    f = {(10, 990_000_000): "a", (11, 23_000_000): "b"}
    assert nearest(f, (11, 20_000_000)) == "b" and nearest(f, (10, 999_000_000)) == "a"
    assert nearest(f, (11, 200_000_000)) is None and nearest({}, (1, 0)) is None


def test_table_out_of_range_is_refused_not_guessed():
    """2026-12-23 실측: 진짜 테이블(1mm)이 찾는 범위(20~90) 밖이라 27.1mm라는 틀린 값이 나왔다."""
    rng = np.random.default_rng(0)
    z = np.r_[rng.normal(1, 2, 20000), rng.uniform(20, 35, 1500)]
    pts = np.c_[rng.uniform(0, 500, (z.size, 2)), z]
    with pytest.raises(PickError):
        table_height(pts, [20, 90])
    assert abs(table_height(pts, load_config()["wrist"]["table_z_range"]) - 1) < 1.5


# ───────── 과일 ─────────
def _bump(K, X, fl, shape_fn):
    """테이블 위 물체(높이 함수)를 카메라에서 본 깊이. 광선마다 위에서 아래로 처음 닿는 곳."""
    T = pose_to_T(fl) @ X
    v, u = np.mgrid[0:480, 0:848]
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((480, 848))], -1) @ T[:3, :3].T
    o, out = T[:3, 3], np.full((480, 848), np.nan)
    for z in np.arange(100, -0.1, -1.0):
        t = (z - o[2]) / d[..., 2]
        p = o + d * t[..., None]
        hit = np.isnan(out) & (shape_fn(p[..., 0], p[..., 1]) >= z)
        out[hit] = t[hit]
    return out, T


def test_fruit_words():
    w = load_config()["wrist"]
    assert find_target("오렌지 잡아", w)[1] == ["orange"] and find_target("바나나 집어 줘", w)[1] == ["banana"]


@pytest.mark.parametrize("deg", [0, 30, 90])
def test_long_fruit_is_grasped_across_its_short_side(geo, deg):
    from leash_arm.hw.grasp_plan import plan
    from leash_arm.hw.wrist import make_plan
    K, X, fl = geo
    c = (pose_to_T(fl) @ X)[:2, 3]
    a = np.radians(deg)

    def ridge(x, y):
        s, t = (x - c[0]) * np.cos(a) + (y - c[1]) * np.sin(a), -(x - c[0]) * np.sin(a) + (y - c[1]) * np.cos(a)
        return np.where((np.abs(s) < 60) & (np.abs(t) < 17), 17 + np.sqrt(np.maximum(17 ** 2 - t ** 2, 0)), 0.0)
    depth, T = _bump(K, X, fl, ridge)
    g = plan(np.nan_to_num(depth), K.ravel(), T, [200, 40, 650, 440])
    assert abs((g["angle"] - deg - 90 + 90) % 180 - 90) <= 15 and abs(g["width"] - 34) < 8
    assert np.hypot(*(g["xy"] - c)) < 15 and g["tip"] >= g["surf"] + 8
    cfg = load_config()
    f = Cup("banana", *g["xy"], g["top"], 0.0, g["width"], 0.9, g["tip"], g["angle"])
    yaw = make_plan(cfg, f, [0, 180, 0])[0].keyposes[1].abc[0]
    assert abs((yaw - g["angle"] + 90) % 180 - 90) < 0.1 and abs(yaw) <= 90          # 손가락 = 툴 x축 (offset 90)


def test_no_descent_when_person_says_direction_is_wrong(rig):
    cfg, w, robot, p, cup, io, say = rig
    p.confirm = lambda q: False
    with pytest.raises(PickError, match="내려가지 않았어요"):
        say("컵 잡아")
    assert robot.current_xyz()[2] == cfg["robot"]["travel_z"] and w.held is None


@pytest.mark.parametrize("seed", [0, 1])
def test_round_fruit_is_grasped_at_the_middle(geo, seed):
    """2026-12-23 실물: 폭만 좁게 고르다가 오렌지 가장자리(폭 21mm)를 잡으려 했다."""
    from leash_arm.hw.grasp_plan import plan
    K, X, fl = geo
    c = (pose_to_T(fl) @ X)[:2, 3]
    R = 35.0
    depth, T = _bump(K, X, fl, lambda x, y: np.where(
        np.hypot(x - c[0], y - c[1]) < R, R + np.sqrt(np.maximum(R ** 2 - (x - c[0]) ** 2 - (y - c[1]) ** 2, 0)), 0.0))
    depth = np.nan_to_num(depth) + np.random.default_rng(seed).normal(0, 1.0, depth.shape)
    g = plan(depth, K.ravel(), T, [320, 130, 530, 350])
    assert np.hypot(*(g["xy"] - c)) < 6 and g["width"] > 60


def test_log_io_keeps_messages_and_answers(monkeypatch, capsys):
    import importlib
    import pathlib
    monkeypatch.syspath_prepend(str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
    io = importlib.import_module("pick_by_voice").LogIO()
    monkeypatch.setattr("builtins.input", lambda *a: "y")
    io.say("폭 67mm")
    assert io.ask("잡을까요? (y/n)") == "y"
    assert io.lines == ["폭 67mm", "잡을까요? (y/n) → y"] and "폭 67mm" in capsys.readouterr().out


# ───────── Enter 없이 듣기 ─────────
VAD = dict(threshold=0.5, pad_s=0.3, end_silence_s=0.7, min_speech_s=0.25, max_s=8)


def _feed(pattern):
    """pattern: (말 여부, 조각 수) 목록 → 돌려받은 소리 길이(조각 수)들."""
    from leash_arm.hw.listen import CHUNK, Endpointer
    ep, out = Endpointer(lambda c: float(c[0]), VAD), []
    for p, n in pattern:
        for _ in range(n):
            a = ep.feed(np.full(CHUNK, p, np.float32))
            if a is not None:
                out.append(a.size // CHUNK)
    return out


def test_utterance_ends_after_silence_with_lead_in():
    assert _feed([(0.0, 50), (0.9, 30), (0.0, 40)]) == [9 + 30 + 22]      # 앞 0.3초 + 말 + 끝 침묵 0.7초


def test_short_pause_does_not_split_and_click_is_dropped():
    assert len(_feed([(0.9, 15), (0.0, 10), (0.9, 15), (0.0, 40)])) == 1
    assert _feed([(0.0, 20), (0.9, 3), (0.0, 60)]) == []


def test_endless_speech_is_cut():
    assert _feed([(0.9, 260)]) == [250]


def test_vad_port_agrees_with_bundled_model_on_speech():
    """합성 음성 '오렌지 잡아'. 버전이 달라 확률은 조금 다르지만 말/침묵 판단은 같아야 한다."""
    pytest.importorskip("faster_whisper")
    import pathlib
    import wave

    from faster_whisper.vad import get_vad_model

    from leash_arm.hw.listen import CHUNK, Endpointer, SileroVAD
    with wave.open(str(pathlib.Path(__file__).parent / "data" / "orange_tts.wav")) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768
    x = np.r_[np.zeros(CHUNK * 30), x, np.zeros(CHUNK * 60 - x.size % CHUNK)].astype(np.float32)
    v = SileroVAD()
    ours, ref = np.array([v(c) for c in x.reshape(-1, CHUNK)]), np.asarray(get_vad_model()(x.copy())).ravel()
    assert ((ours > 0.5) == (ref > 0.5)).mean() > 0.95 and (ours > 0.5).sum() > 10 and ours[:25].max() < 0.3
    v.reset()
    ep = Endpointer(v, VAD)
    assert sum(ep.feed(c) is not None for c in x.reshape(-1, CHUNK)) == 1


def test_hands_free_never_skips_the_key_confirmation(monkeypatch):
    import importlib
    import pathlib
    monkeypatch.syspath_prepend(str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
    assert importlib.import_module("pick_by_voice").main(["--auto", "--free"]) == 2


def test_home_word_needs_yes_and_empty_hand(rig):
    """2026-12-23: 멈춘 뒤 'home', '집'을 입력했는데 돌아갈 방법이 없었다."""
    cfg, w, robot, p, cup, io, say = rig
    io.answers = ["n"]
    assert say("집") == "cancelled" and robot.trace == []
    io.answers = ["y"] * 3
    assert say("home") == "home"
    assert say("컵 잡아") == "picked"
    n = len(robot.trace)
    assert say("홈") == "ignored" and len(robot.trace) == n and w.held is not None


def test_side_conversation_is_not_a_command(monkeypatch):
    """2026-12-23 실물: 옆 대화 뒤에 붙은 '오렌지 잡아'가 명령으로 처리됐다."""
    import importlib
    import pathlib

    from leash_arm.voice import load_voice_config
    monkeypatch.syspath_prepend(str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
    m, v = importlib.import_module("pick_by_voice"), load_voice_config()["vad"]
    assert m.is_chatter("이건 옆 사람과 하던 긴 이야기인데요 오렌지 잡아", v)
    assert not any(m.is_chatter(t, v) for t in ("오렌지 잡아 줘", "빨간 컵 좀 집어 줄래", "제자리에 내려놔 주세요", "홈으로 가"))


HOLD = dict(hold_first_s=0.8, hold_gap_s=0.2, max_s=8)


def test_hold_ends_only_after_key_repeat_stops():
    from leash_arm.hw.listen import until_release
    t, waits = [0.0], []

    def get(wait):
        waits.append(wait)
        t[0] += 0.5 if len(waits) == 1 else 0.03           # 첫 반복 0.5초, 그다음 0.03초마다
        return " " if len(waits) <= 40 else None
    until_release(get, HOLD, lambda: t[0])
    assert waits[0] == 0.8 and set(waits[1:]) == {0.2} and len(waits) == 41
    t[0], waits[:] = 0.0, [0] * 2
    until_release(lambda w: t.__setitem__(0, t[0] + 0.03) or " ", HOLD, lambda: t[0])      # 계속 눌러도 최대 길이에서 끝
    assert 8 <= t[0] < 8.1


def test_only_sound_while_space_is_held_is_kept(monkeypatch):
    """실제 터미널(pty)로: 누르기 전과 뗀 뒤의 옆 사람 말은 들어오지 않고, 터미널 설정이 되돌아온다."""
    import os
    import pty
    import sys
    import termios
    import threading
    import time as tm
    import types

    from leash_arm.hw import listen
    master, slave = pty.openpty()
    level, stop = [0.9], threading.Event()                 # 0.9 = 옆 사람 말, 0.1 = 내 말

    class Mic:
        def __init__(self, callback, **k):
            self.cb = callback

        def __enter__(self):
            self.th = threading.Thread(target=self.run)
            self.th.start()

        def run(self):
            while not stop.is_set():
                self.cb(np.full((512, 1), level[0], np.float32))
                tm.sleep(0.01)

        def __exit__(self, *e):
            stop.set()
            self.th.join()

    def press():
        tm.sleep(0.3)
        level[0] = 0.1
        tm.sleep(0.05)
        for i in range(12):
            os.write(master, b" ")
            tm.sleep(0.3 if i == 0 else 0.03)
    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(InputStream=Mic))
    before = termios.tcgetattr(slave)
    with os.fdopen(slave) as f:
        monkeypatch.setattr(sys, "stdin", f)
        th = threading.Thread(target=press)
        th.start()
        audio = listen.hold_to_talk(HOLD)
        th.join()
        assert termios.tcgetattr(f.fileno())[3] == before[3]
    os.close(master)
    assert audio.size > 512 * 10 and np.allclose(audio, 0.1)


def test_auto_asks_nothing_but_keeps_gate_and_force_stop(rig, monkeypatch):
    cfg, w, robot, p, cup, io, say = rig
    io.answers = []
    assert say("집", auto=True) == "home"
    assert say("컵 잡지 마", auto=True) == "ignored" and say("컵 던져", auto=True) == "refused"
    n = len(robot.trace)
    with pytest.raises(PickError):
        say("컵 잡아", cups=[Cup("red cup", 800, 0, 90, 0, 76)], auto=True)      # 작업 범위 밖
    assert len(robot.trace) == n
    assert say("컵 잡아", auto=True) == "picked" and say("내려놔", auto=True) == "released"
    assert io.asked == []
    monkeypatch.setattr(robot, "tool_force", lambda: np.array([0, 0, 20.0 if robot.xyz[2] < 120 and robot.target is not None
                                                               and robot.target[2] < 120 else 0, 0, 0, 0]))
    with pytest.raises(PickError, match="잡기 전에 닿아서"):
        say("컵 잡아", auto=True)
