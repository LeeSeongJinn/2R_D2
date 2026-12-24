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
    return K, np.load(ROOT.parents[1] / "bedside_perception/config/flange_to_cam.npy"), [367.0, 8.0, 423.0, 30.0, 180.0, 30.0]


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
        say("컵 잡아", cups=[Cup("red cup", 950, 0, 90, 0, 76)])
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


def test_no_descent_when_person_says_direction_is_wrong(rig):
    cfg, w, robot, p, cup, io, say = rig
    p.confirm = lambda q: False
    with pytest.raises(PickError, match="내려가지 않았어요"):
        say("컵 잡아")
    assert robot.current_xyz()[2] == cfg["robot"]["travel_z"] and w.held is None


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
    assert importlib.import_module("pick_by_voice").main(["--free"]) == 2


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
        say("컵 잡아", cups=[Cup("red cup", 950, 0, 90, 0, 76)], auto=True)      # 작업 범위 밖
    assert len(robot.trace) == n
    assert say("컵 잡아", auto=True) == "picked" and say("내려놔", auto=True) == "released"
    assert io.asked == []
    monkeypatch.setattr(robot, "tool_force", lambda: np.array([0, 0, 20.0 if robot.xyz[2] < 120 and robot.target is not None
                                                               and robot.target[2] < 120 else 0, 0, 0, 0]))
    with pytest.raises(PickError, match="잡기 전에 닿아서"):
        say("컵 잡아", auto=True)


# ───────── 실물 사진: 빨간 컵과 곽티슈 (2026-12-23, 홈 자세) ─────────
REAL_K = [[603.2089233398438, 0.0, 423.44287109375], [0.0, 602.9675903320312, 246.93531799316406], [0.0, 0.0, 1.0]]


@pytest.fixture(scope="module")
def shot():
    import pathlib

    import cv2
    d = pathlib.Path(__file__).parent / "data"
    K = np.array(REAL_K)
    T = pose_to_T([367.44, 8.09, 423.04, 63.03, -180, 63.03]) @ np.load(d.parents[3] / "bedside_perception/config/flange_to_cam.npy")
    return cv2.imread(str(d / "cup_tissue.jpg")), cv2.imread(str(d / "cup_tissue_depth.png"), -1).astype(float), K, T


def test_real_red_cup_is_found_by_colour(shot):
    from leash_arm.hw.wrist import cloud, crowded, find_red_cup
    color, depth, K, T = shot
    w = load_config()["wrist"]
    c = find_red_cup(color, depth, K, T, 1.0, w)
    assert abs(c.height - 89) < 3 and abs(c.diameter - 72) < 4
    scene = cloud(depth, K, T, step=3)
    assert not crowded(scene, c, w)
    wall = np.c_[np.full(50, c.x + 70), np.linspace(c.y - 20, c.y + 20, 50), np.full(50, 100.0)]
    assert crowded(np.r_[scene, wall], c, w)


def test_real_tissue_is_pinched_above_the_box(shot):
    from leash_arm.hw.wrist import find_tissue
    color, depth, K, T = shot
    w = load_config()["wrist"]
    t = find_tissue(depth, K, T, 1.0, w)
    assert abs(t.table_z - 118.5) < 2 and abs(t.top_z - 151.5) < 2          # 갑 윗면, 티슈 끝
    assert t.table_z + 24 < t.tip_z < t.top_z - 7                          # 갑에는 안 닿고 티슈에는 걸리는 높이
    p = np.linalg.inv(T) @ [t.x, t.y, t.top_z, 1]
    u, v = K[0, 0] * p[0] / p[2] + K[0, 2], K[1, 1] * p[1] / p[2] + K[1, 2]
    assert 200 < u < 320 and 230 < v < 380                                 # 솟은 왼쪽 모서리 근처


def test_flat_tissue_or_no_box_is_refused(shot):
    from leash_arm.hw.wrist import find_tissue
    color, depth, K, T = shot
    w = load_config()["wrist"]
    with pytest.raises(PickError, match="갑이 안 보여요"):
        find_tissue(np.where(np.arange(848) < 450, 0, depth), K, T, 1.0, w)
    v, u = np.mgrid[0:480, 0:848]
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((480, 848))], -1) @ T[:3, :3].T
    limit = (125.0 - T[2, 3]) / ray[..., 2]                                # 125mm보다 높은 것은 눌린 것으로
    with pytest.raises(PickError):
        find_tissue(np.where(depth > 0, np.maximum(depth, limit), 0), K, T, 1.0, w)


def test_tissue_pull_goes_high_and_never_returns_to_the_box(rig):
    cfg, w, robot, p, cup, io, say = rig
    t = Cup("tissue", 380, 0, 151, 118, 0, 1.0, 133, 40.0)
    assert say("티슈 뽑아 줘", cups=[t]) == "picked" or not p.sure
    zs = [x[0][2] for x in robot.trace]
    assert min(zs) >= 133 - 0.5 and abs(robot.current_xyz()[2] - cfg["wrist"]["tissue"]["lift_z"]) < 1
    n = len(robot.trace)
    assert say("내려놔") == "released" and p.held is None
    assert min(x[0][2] for x in robot.trace[n:]) > 190


def test_tissue_snag_opens_the_gripper(rig, monkeypatch):
    cfg, w, robot, p, cup, io, say = rig
    monkeypatch.setattr(robot, "tool_force", lambda: np.array([0, 0, -20.0 if p.held is not None and robot.xyz[2] > 200 else 0, 0, 0, 0]))
    with pytest.raises(PickError, match="걸려서 놓았어요"):
        say("휴지 뽑아", cups=[Cup("tissue", 380, 0, 151, 118, 0, 1.0, 133, 40.0)])
    assert p.held is None


def test_words_for_new_objects():
    w = load_config()["wrist"]
    assert find_target("휴지 줘", w)[1] == ["tissue"] and find_target("곽티슈 뽑아", w)[1] == ["tissue"]
    assert find_target("물티슈 잡아", w) is None and find_target("오렌지 잡아", w) is None


def test_start_jolt_in_the_air_is_not_contact_but_descent_limit_stays(rig, monkeypatch):
    """2026-12-23 실물: 컵 위로 출발하자마자 닿은 것 없이 8.3N이 나와 멈췄다."""
    cfg, w, robot, p, cup, io, say = rig
    down = [False]

    def force():
        t = robot.target
        jolt = 8.3 if t is not None and (t[2] >= 200 or down[0]) else 0.0
        return np.array([0, 0, jolt, 0, 0, 0])
    monkeypatch.setattr(robot, "tool_force", force)
    assert say("컵 잡아", auto=True) == "picked"
    assert say("내려놔", auto=True) == "released"
    down[0] = True                                         # 내려갈 때는 8N 그대로
    with pytest.raises(PickError, match="잡기 전에 닿아서"):
        say("컵 잡아", auto=True)


def test_real_bump_in_the_air_still_stops(rig, monkeypatch):
    cfg, w, robot, p, cup, io, say = rig
    monkeypatch.setattr(robot, "tool_force", lambda: np.array([20.0 if robot.target is not None else 0, 0, 0, 0, 0, 0]))
    with pytest.raises(PickError, match="물체 위로 가다가"):
        say("컵 잡아", auto=True)


# ───────── VLA 녹화 ─────────
def _recorder(tmp_path, delay=0.005, fail=False, stream=None):
    import time as tm

    from leash_arm.hw.record import Recorder

    def read():
        tm.sleep(delay)
        if fail:
            raise RuntimeError("카메라 빠짐")
        return np.zeros((48, 84, 3), np.uint8), np.full((48, 84), 612.4, np.float32), tm.monotonic() - 0.002
    return Recorder(tmp_path / "vla", read, 100, stream=stream, fk=lambda q: [q[0], 0, 0, 0, 180, 0],
                    info={"camera_clock": "capture"})


class FakeStream:
    """관절 1번 = 시각 x 10도/s. 그림과 로봇 값의 시각이 맞는지 값만 보고 알 수 있다."""
    def between(self, t0, t1):
        six = lambda v: [v] * 6  # noqa: E731
        return ([(t, six(10 * t)) for t in np.arange(t0 - 0.05, t1 + 0.05, 0.01)],
                [(t, dict(force=six(t), joint_torque=six(1.0), ext_torque=six(0.0))) for t in np.arange(t0 - 0.05, t1 + 0.05, 0.033)])


def test_recording_saves_synced_episode_and_label(rig, tmp_path, monkeypatch):
    import json
    import time as tm

    from leash_arm.hw.record import check_episode
    cfg, w, robot, p, cup, io, say = rig
    p.rec, p.rec_task = _recorder(tmp_path, stream=FakeStream()), "티슈 뽑아"
    spin = robot.spin_once
    monkeypatch.setattr(robot, "spin_once", lambda dt=0.0: (tm.sleep(0.003), spin(dt))[1])
    monkeypatch.setattr(p.g, "width", lambda: 1.7)
    assert say("티슈 뽑아", cups=[Cup("tissue", 380, 0, 151, 118, 0, 1.0, 133, 40.0)], auto=True) == "picked"
    d = p.rec.last
    m = json.loads((d / "meta.json").read_text())
    assert m["result"] == "success" and m["width_mm"] == 1.7 and m["task"] == cfg["wrist"]["record"]["tasks"]["tissue"] and m["said"] == "티슈 뽑아" and check_episode(d) == []
    assert m["labeled_by"] == "auto" and m["auto_check"]["lift_width"] == 1.7                 # 사람에게 묻지 않고 성공으로 저장
    sy = [json.loads(x) for x in (d / "synced.jsonl").read_text().splitlines()]
    assert len(sy) == m["frames"] == m["depth"] and {x["grip_cmd"] for x in sy} == {"open", "close"}
    assert all(abs(x["joint"][0] - 10 * x["t"]) < 1e-2 and abs(x["force"][0] - x["t"]) < 2e-3 for x in sy)   # 찍힌 순간의 값
    import cv2
    dep = cv2.imread(str(d / "depth" / "000000.png"), -1)
    assert dep.dtype == np.uint16 and (dep == 612).all()
    from leash_arm.hw.record import usable
    assert usable(p.rec.root) == [d]
    assert p.rec.mark("fail") and json.loads((d / "meta.json").read_text())["labeled_by"] == "human"


def test_tissue_lost_while_lifting_is_not_success(rig, tmp_path, monkeypatch):
    """닫을 때는 잡았지만(1.2) 올린 뒤 빈손(0.7)이면 자동으로 실패."""
    import json
    cfg, w, robot, p, cup, io, say = rig
    p.rec = _recorder(tmp_path, stream=FakeStream())
    lift = cfg["wrist"]["tissue"]["lift_z"]
    monkeypatch.setattr(p.g, "width", lambda: 0.7 if robot.current_xyz()[2] > lift - 5 else 1.2)
    assert say("티슈 뽑아", cups=[Cup("tissue", 380, 0, 151, 118, 0, 1.0, 133, 40.0)], auto=True) == "unsure"
    m = json.loads((p.rec.last / "meta.json").read_text())
    assert m["result"] == "fail" and m["auto_check"]["close_width"] == 1.2 and m["auto_check"]["lift_width"] == 0.7


def test_missing_robot_values_are_left_empty_not_invented():
    from leash_arm.hw.record import sync_rows
    six = lambda v: [v] * 6  # noqa: E731
    joints = [(t, six(t)) for t in (0.0, 0.01, 0.02, 0.50, 0.51)]              # 0.02~0.50이 빔
    forces = [(t, dict(force=six(0.0), joint_torque=six(0.0), ext_torque=six(0.0))) for t in np.arange(0, 0.6, 0.03)]
    ev = [{"t": 0.0, "name": "open_done", "width": 100.0}, {"t": 0.2, "name": "close"}, {"t": 0.4, "name": "close_done", "width": 0.0}]
    a, b, c = sync_rows([{"i": 0, "t": 0.015}, {"i": 1, "t": 0.3}, {"i": 2, "t": 0.505}], joints, forces, ev, lambda q: q)
    assert a["joint"][0] == 0.015 and a["width"] == 100.0 and a["grip_cmd"] == "open"
    assert b["joint"] is None and b["tcp"] is None and b["width"] == 50.0 and b["grip_cmd"] == "close" and c["joint"][0] == 0.505


def test_empty_grip_is_labeled_fail_and_camera_loss_does_not_stop_the_robot(rig, tmp_path, monkeypatch):
    import json

    from leash_arm.hw.record import check_episode
    cfg, w, robot, p, cup, io, say = rig
    p.rec = _recorder(tmp_path, fail=True)
    monkeypatch.setattr(p.g, "width", lambda: 0.7)
    say("티슈 뽑아", cups=[Cup("tissue", 380, 0, 151, 118, 0, 1.0, 133, 40.0)], auto=True)
    assert abs(robot.current_xyz()[2] - cfg["wrist"]["tissue"]["lift_z"]) < 1            # 끝까지 움직였다
    m = json.loads((p.rec.last / "meta.json").read_text())
    assert (m["result"] == "fail" or p.confirm is not None) and "카메라 빠짐" in m["error"] and check_episode(p.rec.last)


@pytest.mark.parametrize("when", ["closing", "descending"])
def test_no_command_after_the_robot_stops_itself(rig, monkeypatch, when):
    """2026-12-23 실물: 컵을 조이다 충돌 감지(7060)로 멈췄는데, 0.9초 뒤 들어 올리는 명령을 보냈다."""
    import types

    from leash_arm.robot import RobotError
    cfg, w, robot, p, cup, io, say = rig
    st = [1]
    monkeypatch.setattr(robot, "dr", types.SimpleNamespace(get_robot_state=lambda: st[0]), raising=False)
    sent, close, go = [], p.g.close, robot.movel_async
    monkeypatch.setattr(robot, "movel_async", lambda xyz, *a: (sent.append((st[0], xyz[2])), go(xyz, *a),
                                                               st.__setitem__(0, 5) if when == "descending" and xyz[2] < 150 else None))
    monkeypatch.setattr(p.g, "close", lambda: (close(), st.__setitem__(0, 5))[0])
    with pytest.raises(RobotError, match="스스로 멈췄습니다"):
        say("컵 잡아", auto=True)
    assert len(sent) == 2 and all(s == 1 for s, _ in sent)
    with pytest.raises(RobotError):
        p.look_pose()
    assert len(sent) == 2


def test_every_pick_starts_from_home(rig):
    cfg, w, robot, p, cup, io, say = rig
    home = np.asarray(cfg["mock"]["start_xyz"], float)
    robot.movel([500, 100, 250], [0, 180, 0], 60, 100)                      # 중간에 멈춘 자리
    assert not p.at_home()
    n = len(robot.trace)
    assert say("컵 잡아", auto=True) == "picked"
    xy = np.array([t[0] for t in robot.trace[n:]])
    i = int(np.argmin(np.linalg.norm(xy - home, axis=1)))
    assert np.linalg.norm(xy[i] - home) < 1 and xy[:i + 1, 2].min() > 190   # 물체로 내려가기 전에 홈을 거친다


def test_home_check_uses_joint_angles_on_the_real_robot(rig):
    import types
    cfg, w, robot, p, *_ = rig
    j = list(cfg["robot"]["home_j"])
    p.robot = types.SimpleNamespace(dr=types.SimpleNamespace(get_current_posj=lambda: j))
    assert p.at_home()
    j[5] += 2
    assert not p.at_home()


def test_released_press_is_not_a_snag(rig, monkeypatch, capsys):
    """2026-12-23 실물: 닫을 때 갑을 25.6N으로 눌렀고, 올라가며 그 힘이 풀리자 '걸렸다'며 티슈를 놓았다."""
    cfg, w, robot, p, cup, io, say = rig
    monkeypatch.setattr(robot, "tool_force", lambda: np.array([0, 0, 25.6 if robot.xyz[2] < 134 and p.g._w < 50 else 3.7, 0, 0, 0]))
    say("티슈 뽑아", cups=[Cup("tissue", 380, 0, 174, 117, 0, 1.0, 132, 68.0)], auto=True)
    assert p.held is not None and abs(robot.current_xyz()[2] - cfg["wrist"]["tissue"]["lift_z"]) < 1
    assert "눌렀어요" in io.text
    assert "바닥면까지" in capsys.readouterr().out          # 남은 거리 표시


def test_cut_off_box_says_so(shot):
    """2026-12-23 실물: 갑이 화면 아래에서 잘렸는데 '안 보여요'라고만 나와 7번 반복했다."""
    from leash_arm.hw.wrist import find_tissue
    color, depth, K, T = shot
    v = np.mgrid[0:480, 0:848][0]
    with pytest.raises(PickError, match="잘렸어요"):
        moved = np.where(v >= 180, np.roll(depth, 180, axis=0), 0)          # 갑을 화면 아래로 180픽셀 내린다
        find_tissue(moved, K, T, 1.0, load_config()["wrist"])


def test_shared_camera_gives_only_fresh_frames_to_everyone(tmp_path, monkeypatch):
    import threading
    import time as tm

    from leash_arm.hw import view
    monkeypatch.setattr(view, "VIEW", tmp_path / "v.jpg")

    class Cam:
        K, n, closed = np.eye(3), 0, False

        def read(self):
            tm.sleep(0.01)
            Cam.n += 1
            if Cam.n > 60:
                raise RuntimeError("빠짐")
            return np.full((8, 8, 3), Cam.n, np.uint8), np.full((8, 8), Cam.n, np.float32)

        def close(self):
            Cam.closed = True
    s = view.SharedCamera(Cam())
    got = [[], []]
    th = [threading.Thread(target=lambda g: g.extend(int(s.read()[1][0, 0]) for _ in range(10)), args=(g,)) for g in got]
    [t.start() for t in th]
    [t.join() for t in th]
    assert all(g == sorted(set(g)) and len(g) == 10 for g in got) and (tmp_path / "v.jpg").exists()
    with pytest.raises(RuntimeError, match="카메라"):
        for _ in range(100):
            s.read()
    s.close()
    assert Cam.closed


def test_tall_tissue_is_gripped_higher(shot):
    from leash_arm.hw.wrist import find_tissue
    color, depth, K, T = shot
    w = load_config()["wrist"]
    low = find_tissue(depth, K, T, 1.0, w)
    v, u = np.mgrid[0:480, 0:848]
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((480, 848))], -1) @ T[:3, :3].T
    z = ray[..., 2] * depth + T[2, 3]
    up = np.where((depth > 0) & (z > 140), depth + 30.0 / ray[..., 2], depth)          # 솟은 부분을 30mm 더 높게
    tall = find_tissue(up, K, T, 1.0, w)
    assert abs(low.tip_z - low.table_z - 25) < 0.1 and abs(tall.tip_z - tall.table_z - 35) < 0.1


def test_joint_torque_is_recorded(tmp_path):
    import json
    import time as tm
    import types
    r = _recorder(tmp_path)
    dr = types.SimpleNamespace(get_current_posx=lambda: ([1, 2, 3, 0, 180, 0], 0), get_current_posj=lambda: [0, 0, 90, 0, 90, 0],
                               get_joint_torque=lambda: [0.1, -26.2, -28.0, 4.4, -0.2, -0.3], get_external_torque=lambda: [0.0] * 6)
    r.begin(task="t")
    r.state(types.SimpleNamespace(dr=dr), [0.0] * 6)
    tm.sleep(0.05)
    r.end("fail")
    st = json.loads((r.last / "states.jsonl").read_text().splitlines()[0])
    assert st["joint_torque"][1] == -26.2 and len(st["ext_torque"]) == 6 and st["tcp"][2] == 3 and r.meta["error"] is None


def test_look_pose_points_straight_down_and_is_higher():
    j = load_config()["wrist"]["look_j"]
    a, b, c = np.radians([j[1], j[1] + j[2], j[1] + j[2] + j[4]])
    x = 411 * np.sin(a) + 368 * np.sin(b) + 334 * np.sin(c)
    z = 135 + 411 * np.cos(a) + 368 * np.cos(b) + 334 * np.cos(c)
    assert abs(np.degrees(c) - 180) < 0.05 and abs(x - 368) < 2 and abs(z - 332) < 2 and j[0] == j[3] == j[5] == 0


def test_box_outside_the_table_area_is_ignored(shot):
    import copy

    from leash_arm.hw.wrist import find_tissue
    color, depth, K, T = shot
    w = copy.deepcopy(load_config()["wrist"])
    w["tissue"]["area"] = [450, -250, 750, 350]
    with pytest.raises(PickError, match="안 보여요|잘렸어요"):
        find_tissue(depth, K, T, 1.0, w)


def test_from_home_goes_straight_above_the_object(rig, monkeypatch):
    """2026-12-23 사용자: 홈에서 인식하면 중간 자세 없이 바로 물체 위로. 돌아올 때도 바로 홈으로."""
    cfg, w, robot, p, cup, io, say = rig
    p.via, log, home = list(cfg["wrist"]["look_j"]), [], [True]
    monkeypatch.setattr(p, "at_home", lambda: home[0])
    move, go = robot.move_home, robot.movel_async
    monkeypatch.setattr(robot, "move_home", lambda vel=None, joints=None: (log.append("home"), move(vel), home.__setitem__(0, True)))
    monkeypatch.setattr(robot, "movel_async", lambda xyz, abc, *a: (log.append([round(v) for v in xyz]), go(xyz, abc, *a)))
    robot.abc = [170, -141, -100]
    assert say("컵 잡아", auto=True) == "picked"
    assert log[0] == [380, 0, cfg["wrist"]["hover_z"]] and "home" not in log
    home[0] = False
    assert say("내려놔", auto=True) == "released" and log.count("home") == 1


class FakeDr:
    """관절값 = 손끝 자세인 가짜 제어기. 48cm보다 멀면 진짜처럼 엉뚱한 답을 준다."""
    def __init__(self, dip=0.0):
        self.q, self.dip = [28.0, -90.0, 498.0, 170.0, -141.0, -100.0], dip
    posx = staticmethod(lambda *v: list(v))
    get_robot_state = staticmethod(lambda: 1)
    def get_current_posj(self): return self.q  # noqa: E704
    def get_current_posx(self): return self.q, 2  # noqa: E704
    def get_current_tool_flange_posx(self): return [self.q[0], self.q[1], self.q[2] + 213, *self.q[3:]]  # noqa: E704
    def ikin(self, p, sol, ref): return np.array(p if np.hypot(p[0], p[1]) < 480 else [9e4] * 6, float)  # noqa: E704

    def fkin(self, q, ref):
        mid = abs(q[2] - 440) < 20                                         # dip: 가는 길 중간에서 내려가는 팔
        return [q[0], q[1], q[2] - (self.dip if mid else 0), *q[3:]]


@pytest.mark.parametrize("x,y,dip,why", [(360, 60, 0, None), (460, 200, 0, "닿지"), (940, 60, 0, "금지 구역|작업 공간"), (360, 60, 200, "내려가서")])
def test_unreachable_or_unsafe_spot_is_refused_before_moving(rig, tmp_path, monkeypatch, x, y, dip, why):
    """2026-12-23 실물: 금지 구역인 것을 중간 자세로 간 뒤에야 알았다."""
    cfg, w, robot, p, cup, io, say = rig
    p.via, robot.dr, sent = list(cfg["wrist"]["look_j"]), FakeDr(dip), []
    p.rec, robot.abc = _recorder(tmp_path, stream=FakeStream()), robot.abc
    monkeypatch.setattr(robot, "move_home", lambda vel=None, joints=None: sent.append(joints))
    c = Cup("tissue", x, y, 151, 118, 0, 1.0, 143, 40.0)
    if why is None:
        p.approach(c)
        assert len(sent) == 1 and sent[0][2] == pytest.approx(cfg["wrist"]["hover_z"]) and np.hypot(sent[0][0] - x, sent[0][1] - y) < 120
        assert p.rec.dir is not None                                        # 홈에서 떠날 때부터 녹화
        p.drop_recording()
        import json
        assert json.loads((p.rec.last / "meta.json").read_text())["result"] == "error"
    else:
        with pytest.raises(PickError, match=why):
            p.approach(c)
        assert sent == [] and p.rec.dir is None


def test_not_upright_never_descends(rig, monkeypatch):
    cfg, w, robot, p, cup, io, say = rig
    p.via, n = list(cfg["wrist"]["look_j"]), len(robot.trace)
    monkeypatch.setattr(robot, "move_home", lambda vel=None, joints=None: None)
    robot.abc = [170, -141, -100]
    with pytest.raises(PickError, match="똑바로"):
        p.down_pose()
    robot.dr = FakeDr()
    with pytest.raises(PickError, match="똑바로"):
        p.approach(Cup("tissue", 360, 60, 151, 118, 0, 1.0, 143, 40.0))
    assert len(robot.trace) == n


def test_second_look_replaces_or_refuses(rig):
    import dataclasses
    cfg, w, robot, p, cup, io, say = rig
    near, far = dataclasses.replace(cup, x=cup.x + 8), dataclasses.replace(cup, x=cup.x + 90)
    assert p.closer_look(cup, [near]) is near and p.closer_look(cup, []) is cup and p.closer_look(cup, [near, far]) is cup
    with pytest.raises(PickError, match="달라요"):
        p.closer_look(cup, [far])


def test_tissue_answer_no_returns_false(rig):
    """2026-12-23: 팀 작업과 합칠 때 _pull 끝의 return False가 빠졌다."""
    import dataclasses
    cfg, w, robot, p, cup, io, say = rig
    p.confirm = lambda q: False
    kp = p.plan(cup).keyposes
    assert p._pull(dataclasses.replace(cup, name="tissue"), kp[1], kp[2], 1.0, 0.0) is False and p.held is None


def test_low_arm_rises_to_travel_height_before_going_straight_home(rig, monkeypatch):
    cfg, w, robot, p, cup, io, say = rig
    p.via, at = list(cfg["wrist"]["look_j"]), []
    robot.xyz = np.array([400.0, 0.0, 150.0])
    move = robot.move_home
    monkeypatch.setattr(robot, "move_home", lambda vel=None, joints=None: (at.append((joints, robot.xyz[2])), move(vel)))
    p.look_pose()
    assert at == [(None, pytest.approx(cfg["robot"]["travel_z"]))]


def test_enter_only_mode_picks_then_releases(rig):
    """--go: Enter만으로 뽑기 → 놓고 홈. 글자를 치면 그대로 명령이다."""
    PV = _tool()
    cfg, w, robot, p, cup, io, say = rig
    box = [Cup("tissue", 380, 0, 151, 118, 0, 1.0, 133, 40.0)]
    assert say(PV.go_key("", p.held is not None, "티슈"), cups=box, auto=True) in ("picked", "unsure") and p.held is not None
    assert say(PV.go_key("", p.held is not None, "티슈"), cups=box, auto=True) == "released" and p.held is None
    assert PV.go_key("실패", False, "티슈") == "실패" and PV.go_key("q", True, "티슈") == "q"


def test_quit_drops_tissue_and_goes_home(rig):
    """2026-12-23 사용자: q로 끝낼 때도 홈으로. 컵을 들고 있으면 움직이지 않는다."""
    cfg, w, robot, p, cup, io, say = rig
    say("티슈 뽑아", cups=[Cup("tissue", 380, 0, 151, 118, 0, 1.0, 133, 40.0)], auto=True)
    assert p.held is not None
    p.finish()
    assert p.held is None and robot.current_xyz() == pytest.approx(cfg["mock"]["start_xyz"])
    assert say("컵 잡아", auto=True) == "picked"
    at = robot.current_xyz().copy()
    with pytest.raises(PickError, match="들고 있어서"):
        p.finish()
    assert robot.current_xyz() == pytest.approx(at) and p.held is not None


def test_from_home_only_the_box_is_located(shot):
    """2026-12-23 실물: 홈에서는 티슈 높이가 21~32mm로 흔들려 잡을 수 있는 것도 거절했다 → 갑 위치만 찾고 위에서 다시 잰다."""
    from leash_arm.hw.wrist import find_tissue
    color, depth, K, T = shot
    w = load_config()["wrist"]
    flat = json_like(w, 60)                                                 # 솟음 60mm를 요구해 정밀 측정은 거절되게
    with pytest.raises(PickError, match="세워"):
        find_tissue(depth, K, T, 1.0, flat)
    c, fine = find_tissue(depth, K, T, 1.0, flat, rough=True), find_tissue(depth, K, T, 1.0, w)
    assert c.conf == 0.5 and np.hypot(c.x - fine.x, c.y - fine.y) < 80 and abs(c.table_z - fine.table_z) < 1


def json_like(w, rise):
    import copy
    w = copy.deepcopy(w)
    w["tissue"]["min_rise_mm"] = w["side"]["min_rise_mm"] = rise
    return w


def test_never_descends_on_a_rough_position(rig):
    """위에서 다시 재지 못하면 어림한 자리로 내려가지 않고 이유를 말하며 홈으로 간다."""
    cfg, w, robot, p, cup, io, say = rig
    p.via, rough = list(cfg["wrist"]["look_j"]), Cup("tissue", 380, 0, 150, 118, 0, 0.5, 143, None)
    with pytest.raises(PickError, match="25mm만"):
        p.closer_look(rough, [], ["티슈가 갑 위로 25mm만 나와 있어요"])
    fine = Cup("tissue", 440, 60, 152, 118, 0, 1.0, 143, 40.0)
    assert p.closer_look(rough, [fine]) is fine                             # 갑 가운데에서 85mm: 티슈 모서리까지는 허용
    with pytest.raises(PickError, match="달라요"):
        p.closer_look(rough, [Cup("tissue", 380, 130, 152, 118, 0, 1.0, 143, 40.0)])


def test_table_is_found_when_the_floor_fills_the_view():
    from leash_arm.hw.wrist import on_table, table_height
    w, r = load_config()["wrist"], np.random.default_rng(0)
    table = np.c_[r.uniform(160, 740, 2500), r.uniform(-240, 340, 2500), r.normal(-3, 1, 2500)]
    floor = np.c_[r.uniform(800, 2000, 7500), r.uniform(-900, 900, 7500), r.normal(-900, 5, 7500)]
    pts = np.r_[table, floor]
    with pytest.raises(PickError):
        table_height(pts, w["table_z_range"], w["table_min_ratio"])
    assert abs(table_height(on_table(pts, w), w["table_z_range"], w["table_min_ratio"]) + 3) < 1


@pytest.mark.parametrize("x,y,steps", [(414, 124, 3), (578, 80, 4), (573, 212, 4)])
def test_far_tissue_is_lifted_toward_the_robot(rig, x, y, steps):
    """2026-12-23 실물: 58cm 자리를 '닿지 않아요'로 거절했다. 똑바로 38cm까지는 못 올려도, 올리며 당기면 뽑을 수 있다."""
    from leash_arm.hw.wrist import make_plan, top_reach
    cfg, w, robot, p, cup, io, say = rig
    c = Cup("tissue", x, y, 152, 118, 0, 1.0, 143, 40.0)
    k = make_plan(cfg, c, [0, 180, 0])[0].keyposes
    assert len(k) == steps and k[-1].xyz[2] == cfg["wrist"]["tissue"]["lift_z"]
    assert all(v.xyz[2] <= top_reach(cfg, np.hypot(*v.xyz[:2])) + 1 for v in k)        # 모든 자세에 팔이 닿는다
    assert k[0].xyz[2] >= 152 + cfg["wrist"]["above_clear_mm"] and k[2].xyz[:2] == k[1].xyz[:2]   # 티슈에 안 닿게 위에서, 먼저 똑바로 위로
    assert say("티슈 뽑아", cups=[c], auto=True) in ("picked", "unsure") and robot.current_xyz() == pytest.approx(k[-1].xyz)


def test_wrist_turn_is_not_tilt():
    """제어기 계산으로 찾음 (2026-12-23): 손목만 90도 돌아 있어도 '똑바로 아래가 아니다'라고 거절할 뻔했다."""
    from leash_arm.hw.wrist import tilt_deg
    assert tilt_deg([0, 180, 90]) < 0.1 and tilt_deg([30, 180, -100]) < 0.1 and abs(tilt_deg([170, -141, -100]) - 39) < 0.5


@pytest.mark.parametrize("x,y,lo,hi", [(414, 124, 0, 0), (578, 80, 0, 0), (657, -71, 5, 15), (600, 300, 5, 20), (640, 220, 5, 20)])
def test_far_tissue_is_pinched_with_the_smallest_tilt(rig, x, y, lo, hi):
    """2026-12-23 사용자: 먼 것은 기울여서라도. 수직으로 닿으면 수직, 아니면 바깥으로 필요한 만큼만 기울인다. (657, -71)은 실물에서 거절된 자리."""
    from leash_arm.geom import zyz_to_R
    from leash_arm.hw.wrist import make_plan, tilt_deg, top_reach
    cfg, w, robot, p, cup, io, say = rig
    c = Cup("tissue", x, y, 152, 118, 0, 1.0, 143, 40.0)
    k = make_plan(cfg, c, [0, 180, 0])[0].keyposes
    t = tilt_deg(k[0].abc)
    assert lo <= round(t) <= hi
    R = zyz_to_R(k[1].abc)
    if t:
        assert R[:2, 2] @ [x, y] > 0                                       # 손끝이 바깥, 몸통은 로봇 쪽 (사람 쪽으로 넘어가지 않는다)
        assert abs(R[2, 0]) < 1e-3                                         # 두 손가락 끝(툴 x축) 높이가 같다
    for v in k:
        assert v.abc == k[0].abc and np.hypot(*v.xyz[:2]) <= np.hypot(x, y) + 1   # 움직이는 동안 기울기를 바꾸지 않고 더 바깥으로 안 간다
        assert v.xyz[2] <= top_reach(cfg, np.hypot(*v.xyz[:2]), t) + 1
    assert say("티슈 뽑아", cups=[c], auto=True) in ("picked", "unsure")


def test_tilt_never_opens_the_keep_out_zone_or_tilts_a_cup(rig):
    from leash_arm.hw.wrist import need_tilt
    cfg, w, robot, p, cup, io, say = rig
    with pytest.raises(PickError, match="금지 구역|작업 공간"):
        say("티슈 뽑아", cups=[Cup("tissue", 940, 0, 152, 118, 0, 1.0, 143, 40.0)], auto=True)
    assert robot.trace == [] and need_tilt(cfg, Cup("red cup", 660, 0, 90, 0, 76)) == 0


def test_going_up_from_a_far_spot_pulls_toward_the_robot(rig):
    from leash_arm.hw.wrist import top_reach
    cfg, w, robot, p, cup, io, say = rig
    p.via = list(cfg["wrist"]["look_j"])
    robot.movel([640, 0, 207], [0, 180, 0], 100, 100)
    p.go_up(250)
    x, y, z = robot.current_xyz()
    assert z == pytest.approx(250) and x < 640 and top_reach(cfg, x) >= 250


def _low(x, y, rise=20, box=None):
    return Cup("tissue", x, y, 118 + rise, 118, 0, 1.0, 143, 40.0, (x, y), box or (x, y))


def test_lying_gripper_matches_the_pose_the_user_showed(rig):
    """2026-12-23 19:03 사용자가 손으로 놓은 자세: 손끝 (696, 51, 147), 수평, 카메라가 위쪽."""
    from leash_arm.geom import zyz_to_R
    from leash_arm.hw.wrist import make_plan, side_grasp
    cfg, w, robot, p, cup, io, say = rig
    c = _low(696, 51, rise=40)
    k = make_plan(cfg, c, [0, 180, 0])[0].keyposes
    R, U = zyz_to_R(k[1].abc), zyz_to_R([173, -91, -95])
    assert side_grasp(cfg, c) and abs(k[1].xyz[2] - 147) < 1 and np.hypot(k[1].xyz[0] - 696, k[1].xyz[1] - 51) < 11
    assert np.degrees(np.arccos(R[:, 2] @ U[:, 2])) < 15 and R[2, 1] > 0.99 and abs(R[2, 0]) < 1e-6   # 바깥으로, 카메라 위, 두 손가락 같은 높이
    assert k[0].xyz[:2] == k[1].xyz[:2] == k[2].xyz[:2]                     # 똑바로 내려가고 똑바로 올라온다


def test_only_the_far_end_uses_the_lying_grasp_and_far_edge_is_capped(rig):
    from leash_arm.hw.wrist import make_plan, side_grasp
    cfg, w, robot, p, cup, io, say = rig
    assert not side_grasp(cfg, _low(500, 0)) and not side_grasp(cfg, _low(590, 0)) and side_grasp(cfg, _low(680, 0))   # 사용자: 맨 끝자리만
    far = make_plan(cfg, _low(700, 0, box=(650, 0)), [0, 180, 0])[0].keyposes[1]
    assert far.xyz[0] == pytest.approx(650 + cfg["wrist"]["side"]["max_out_mm"])                   # 몸통이 갑에 닿지 않게
    assert say("티슈 뽑아", cups=[_low(700, 56)], auto=True) in ("picked", "unsure")


def test_swing_never_uses_the_elbow_down_shape(rig, monkeypatch):
    """2026-12-23 제어기 계산: (600, 0)에서 팔꿈치가 테이블로 내려가는 모양이 '덜 도는' 답으로 뽑혔다."""
    from leash_arm.hw import wrist as W
    cfg, w, robot, p, cup, io, say = rig
    plan = W.side_plan(cfg, _low(600, 0))[0]
    monkeypatch.setattr(W, "reach", lambda dr, sol, xyz, abc: np.array([0, 124, -134, 0, 100, 90.0]))
    dr = FakeDr()
    with pytest.raises(W.TooFar):
        W.swing_joints(cfg, dr, plan)
