"""병 녹화 프로그램에서 사람에게 보이는 판단들 (record_pick.py, spot.py, cam.py). 로봇을 움직이지 않는다."""
import json
import math
import sys
import threading
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "act"))
import record_pick as rp  # noqa: E402
import spot as sp  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402
from cam import TopicCamera  # noqa: E402
from eyes import Seen, settings  # noqa: E402

CFG = rp.side_pick.merge(*(rp.load_config(rp.config_path(rp.ROOT, f)) for f in ("act.yaml", "side.yaml")))
AREA, THING, KEEP = CFG["side"]["area"], CFG["things"]["bottle"], settings()["eyes"]["keep_px"]


def seen(label="bottle", x=350, y=150):
    m = np.zeros((480, 848), bool)
    m[y:y + 80, x:x + 40] = True
    return Seen(label, 0.9, [x, y, x + 40, y + 80], m)


@pytest.mark.parametrize("found,why", [([], "안 보여요"), ([seen(), seen(x=450)], "2개"), ([seen(), seen("cup", 450)], "컵도 보여요"), ([seen(y=0)], "화면 끝")])
def test_does_not_start_when_the_table_is_not_ready(found, why):
    with pytest.raises(sp.NotYet, match=why):
        sp.look(found, np.zeros((480, 848)), (603, 603, 423, 247), np.eye(4), "bottle", THING, {"cup": "컵"}, KEEP, {}, CFG["record"])


def test_says_which_way_to_move_the_bottle():
    assert sp.move_hint(0.72, 0.0, AREA) == "" and "멀리 5cm" in sp.move_hint(0.39, 0.0, AREA) and "로봇 쪽으로" in sp.move_hint(0.85, 0.0, AREA)
    assert "오른쪽으로 5cm" in sp.move_hint(0.65, 0.39, AREA) and "왼쪽으로 5cm" in sp.move_hint(0.65, -0.39, AREA)


@pytest.mark.parametrize("deg", [0, 25, 70])
def test_reads_which_way_a_square_bottle_faces(deg):
    a, h, rng = math.radians(deg), THING["half"], np.random.default_rng(1)
    s = rng.uniform(-h, h, (400, 2))
    face = np.r_[np.c_[np.full(200, -h), s[:200, 0]], np.c_[s[200:, 1], np.full(200, -h)]] + rng.normal(0, 0.001, (400, 2))      # 카메라에서 보이는 두 면
    got, miss = sp.square(face @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]) + [0.6, 0.1], 2 * h, (0.604, 0.097))
    assert abs((math.degrees(got) - deg + 45) % 90 - 45) <= 3 and miss < 0.002


def shoulder(deg, n=1500, noise=0.001, seed=2):
    """네모난 어깨(윗면)의 점들 (가운데 뚜껑 자리는 빈다). 로봇 기준, 테이블 0."""
    a, h, rng = math.radians(deg), THING["half"], np.random.default_rng(seed)
    q = rng.uniform(-h, h, (n, 2))
    q = q[np.hypot(*q.T) > THING["cap_r"]]
    xy = q @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]) + [0.6, 0.1]
    return np.c_[xy + rng.normal(0, noise, xy.shape), np.full(len(xy), THING["shoulder"]) + rng.normal(0, noise, len(xy))]


@pytest.mark.parametrize("deg", [0, 20, 44, 45, 46, 80])
def test_reads_which_way_the_bottle_faces_from_its_square_shoulder(deg):
    """홈은 위에서 비스듬히 보므로 윗면(어깨)은 네 모서리가 다 보인다. 대각선(45도) 근처에서도 맞아야 한다 (2026-12-28 사용자 제안)."""
    got, miss = sp.top_square(shoulder(deg), 0.0, THING, (0.6, 0.1), CFG["record"])
    assert math.degrees(sp.turn_gap(got, math.radians(deg))) <= 1.5 and miss < 0.003


def test_shoulder_is_not_used_when_too_few_points_or_no_shoulder_is_set():
    assert sp.top_square(shoulder(30, n=60), 0.0, THING, (0.6, 0.1), CFG["record"]) is None
    assert sp.top_square(shoulder(30), 0.0, {**THING, "shoulder": None}, (0.6, 0.1), CFG["record"]) is None


@pytest.mark.parametrize("top,body,want", [(0.50, 0.52, 0.50), (0.50, None, 0.50), (None, 0.52, 0.52), (0.50, 0.95, "달라요")])
def test_uses_the_shoulder_first_and_measures_again_when_the_two_disagree(monkeypatch, top, body, want):
    f = NS(x=0.64, y=-0.01, z=0.09, height=0.19, posture="standing")
    monkeypatch.setattr(sp.objects, "locate", lambda *a: ([f], []))
    monkeypatch.setattr(sp, "top_square", lambda *a: None if top is None else (top, 0.001))
    monkeypatch.setattr(sp, "square", lambda *a: (body, 0.001) if body is not None else (None, 0.0))
    monkeypatch.setattr(sp, "_points", lambda *a: np.zeros((400, 3)) + [0.64, -0.01, 0.08])
    args = [seen()], np.zeros((480, 848)), (603, 603, 423, 247), np.eye(4), "bottle", THING, {}, KEEP, {"sizes": {"bottle": {"standing": {}}}}, {**CFG["record"], "yaw_from": "both", "size_from_depth": False}
    if isinstance(want, str):
        with pytest.raises(sp.NotYet, match=want):
            sp.look(*args)
    else:
        assert sp.look(*args).yaw == pytest.approx(want)


def test_second_look_ignores_something_else_called_a_bottle(monkeypatch):
    """2026-12-24 가까이 간 사진에서 맞은편에 앉은 사람을 0.95로 병이라고 했다."""
    old, real, person = sp.Spot(0.63, -0.17, 0.09, 0.0, 0.19), sp.Spot(0.62, -0.21, 0.09, 1.4, 0.19), sp.Spot(1.1, 0.4, 0.09, 0.0, 0.19)
    monkeypatch.setattr(sp, "look", lambda found, *a: {3: person, 350: real}[int(found[0].box[0])])
    args = np.zeros((480, 848)), (603, 603, 423, 247), np.eye(4), "bottle", THING, {}, CFG["record"], old
    assert sp.again([seen(x=3), seen("cup", 500), seen()], *args) is real
    for found, why in (([seen(x=3)], "너무 멀리"), ([seen("cup")], "안 보여요")):
        with pytest.raises(sp.NotYet, match=why):
            sp.again(found, *args)


def test_close_look_keeps_the_old_direction_when_the_body_is_hidden(monkeypatch):
    f = NS(x=0.64, y=-0.01, z=0.09, height=0.19, posture="standing")
    monkeypatch.setattr(sp.objects, "locate", lambda *a: ([f], []))
    args = [seen()], np.zeros((480, 848)), (603, 603, 423, 247), np.eye(4), "bottle", THING, {}, KEEP, {"sizes": {"bottle": {"standing": {}}}}, CFG["record"]
    assert sp.look(*args, yaw=0.3).yaw == 0.3 and sp.look(*args, yaw=0.3).x == 0.64
    with pytest.raises(sp.NotYet, match="몸통이 잘 안 보여요"):
        sp.look(*args)


@pytest.mark.parametrize("off,ok", [(0.0, True), (0.008, True), (-0.044, False), (0.03, False)])
def test_sees_whether_the_bottle_stands_between_the_fingers(off, ok):
    k, r, tip, table = (603.0, 603.0, 423.0, 247.0), rp.side_pick.facing(0.3, 0.35), np.array([0.6, 0.0, 0.1]), 0.0
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, tip - r[:, 2] * 0.2 + r[:, 1] * 0.03                       # 손끝에서 20cm 뒤, 조금 위의 카메라
    u = (np.arange(848) - k[2]) / k[0] * 0.23                                           # 손끝에서 3cm 앞에 선 폭 6cm의 면
    d = np.where(np.abs(u - off) < 0.03, 0.23, 0.0) * np.ones((480, 1))
    n, a, b = sp.ahead(d, k, t, tip, r, table, THING)
    lo, hi = CFG["record"]["between"]
    assert n > CFG["record"]["ahead_points"] and (a + b) / 2 == pytest.approx(off, abs=0.002) and (lo <= a and b <= hi) == ok
    assert sp.ahead(np.zeros((480, 848)), k, t, tip, r, table, THING)[0] == 0


def test_a_known_neighbour_does_not_push_the_bottle_out_of_the_middle():
    """옆에 재어 둔 물건이 손 앞에 같이 보이면 둘을 하나로 세어, 바로 앞에 있는 컵을 36mm 벗어났다고 했다 (2026-12-25 시뮬). 모르는 것은 그대로 걸린다."""
    k, r, tip, table = (603.0, 603.0, 423.0, 247.0), rp.side_pick.facing(0.3, 0.35), np.array([0.6, 0.0, 0.1]), 0.0
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, tip - r[:, 2] * 0.2 + r[:, 1] * 0.03
    u = (np.arange(848) - k[2]) / k[0] * 0.23
    d = np.where((np.abs(u) < 0.03) | (np.abs(u - 0.09) < 0.02), 0.23, 0.0) * np.ones((480, 1))
    at = tip + r[:, 0] * 0.09 + r[:, 2] * 0.03
    post = rp.body.Post("컵", at[0], at[1], 0.022, 0.0, 0.4, round=True)
    lo, hi = CFG["record"]["between"]
    assert sp.ahead(d, k, t, tip, r, table, THING)[2] > hi
    n, a, b = sp.ahead(d, k, t, tip, r, table, THING, [post], CFG["side"]["space"])
    assert n > CFG["record"]["ahead_points"] and lo <= a and b <= hi and (a + b) / 2 == pytest.approx(0, abs=0.003)


def test_a_hand_next_to_the_bottle_is_noticed():
    k, t, s, c = (603.0, 603.0, 423.0, 247.0), np.eye(4), sp.Spot(0.6, 0.0, 0.0925, 0.0, 0.19), CFG["record"]
    t[:3, :3], t[:3, 3] = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1.0]]), [0.6, 0.0, 1.0]     # 위에서 내려다본다
    d, mask = np.full((480, 848), 1.005), np.zeros((480, 848), bool)
    mask[230:265, 405:442] = True
    d[mask] = 0.81
    assert sp.beside(mask, d, k, t, s, THING, c) == 0
    d[230:265, 465:490] = 0.9                                                            # 병에서 7~10cm 옆, 높이 10cm
    assert sp.beside(mask, d, k, t, s, THING, c) > c["around_points"]


def test_the_home_cover_is_not_used_up_close():
    from eyes import Eyes
    got = []
    e = object.__new__(Eyes)
    e.keep, e.gray, e.size, e.low, e.label = [[0, 0], [100, 0], [100, 480], [0, 480]], 114, 640, {"bottle": 0.7}, ["bottle"]
    e.model = NS(predict=lambda im, **kw: got.append(im) or [NS(masks=None)])
    img = np.zeros((480, 848, 3), np.uint8)
    e.find(img), e.find(img, whole=True)
    assert got[0][0, 500, 0] == 114 and got[1][0, 500, 0] == 0


def test_shaky_measurements_are_refused_and_angles_average_over_a_quarter_turn():
    s = [sp.Spot(0.65, 0.0, 0.09, math.radians(d), 0.19) for d in (89, 1, 0)]
    assert min(sp.steady(s, 0.004).yaw, math.pi / 2 - sp.steady(s, 0.004).yaw) < math.radians(1)
    with pytest.raises(sp.NotYet, match="자리가 달라요"):
        sp.steady([*s, sp.Spot(0.66, 0.0, 0.09, 0.0, 0.19)], 0.004)


def test_recording_needs_one_good_test_run_first(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "LOG", tmp_path / "log.jsonl")
    assert not rp.tested("bottle")
    rp.LOG.write_text("".join(json.dumps(r) + "\n" for r in ({"thing": "bottle", "mode": "test", "ok": False}, {"thing": "cup", "mode": "test", "ok": True})))
    assert not rp.tested("bottle") and rp.tested("cup")


def test_saved_pose_turns_back_into_the_same_direction():
    q = np.array([40.0, 38, 98, -73, 86, 226])
    x, y, z, a, b, c = rp.tcp_of(q, CFG["limits"]["links"])
    p, r = joint_path.frame(np.radians(q), CFG["limits"]["links"])
    turn = lambda t, k: np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]]) if k == "z" else np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])  # noqa: E731
    assert np.allclose([x, y, z], p * 1000) and np.allclose(turn(math.radians(a), "z") @ turn(math.radians(b), "y") @ turn(math.radians(c), "z"), r)


def test_camera_gives_color_and_depth_taken_at_the_same_moment():
    cam = object.__new__(TopicCamera)
    cam.lock, cam.last, cam.d, cam.parts, cam.both, cam.given = threading.Lock(), (None, 0.0), (None, 0.0), {}, None, 0.0
    cam.new = threading.Condition(cam.lock)
    import time
    now = time.time()
    head = lambda i: NS(stamp=NS(sec=int(now), nanosec=int((now % 1) * 5e8) + i * 33_000_000))  # noqa: E731
    png = lambda a: cv2.imencode(".png", a)[1].tobytes()  # noqa: E731
    color = lambda i: cam._color(NS(header=head(i), format="bgr8; png compressed bgr8", data=png(np.full((1, 2, 3), i, np.uint8))))  # noqa: E731
    depth = lambda i: cam._depth(NS(header=head(i), format="16UC1; compressedDepth png", data=bytes(12) + png(np.array([[i, i]], np.uint16))))  # noqa: E731
    color(1), color(2), depth(1)
    img, mm, _ = cam.read(0.1)
    assert img[0, 0, 0] == 1 and mm[0, 0] == 1
    with pytest.raises(RuntimeError):                     # 같은 짝을 두 번 주지 않는다
        cam.read(0.05)
    depth(2)
    assert cam.read(0.1)[0][0, 0, 0] == 2                 # 먼저 온 사진을 잃지 않는다


def tall_bottle(monkeypatch, height=0.205):
    """depth로 잰 높이가 height인 병. locate가 받은 설정도 돌려준다."""
    k, t = (603.0, 603.0, 423.0, 247.0), np.eye(4)
    got = {}

    def locate(found, depth, K, T, pcfg):
        got["standing"] = pcfg["sizes"]["bottle"]["standing"]
        h = pcfg["sizes"]["bottle"]["standing"].get("true_height") or height
        return [NS(x=0.0, y=0.6, z=h / 2, height=h, posture="standing")], []
    monkeypatch.setattr(sp.objects, "locate", locate)
    pcfg = {"sizes": {"bottle": {"standing": {}}}}
    return [seen()], np.zeros((480, 848)), k, t, "bottle", THING, {}, KEEP, pcfg, got


def test_height_comes_from_depth_not_the_ruler(monkeypatch):
    *args, got = tall_bottle(monkeypatch)
    s = sp.look(*args, {**CFG["record"], "size_from_depth": True}, yaw=0.3)
    assert "true_height" not in got["standing"] and s.top == pytest.approx(0.205) and s.z == pytest.approx(0.1025)
    assert sp.sized(THING, s)["height"] == pytest.approx(0.205) and THING["height"] == 0.195


def test_ruler_height_is_used_when_measuring_is_off(monkeypatch):
    *args, got = tall_bottle(monkeypatch)
    s = sp.look(*args, {**CFG["record"], "size_from_depth": False}, yaw=0.3)
    assert got["standing"]["true_height"] == THING["height"] and s.top == pytest.approx(THING["height"])


def test_second_look_keeps_the_height_measured_at_home(monkeypatch):
    seen_c = []
    old = sp.Spot(0.63, -0.17, 0.1025, 0.0, 0.205)
    monkeypatch.setattr(sp, "look", lambda *a: seen_c.append(a[9]) or old)
    sp.again([seen()], np.zeros((480, 848)), (603, 603, 423, 247), np.eye(4), "bottle", THING, {}, {**CFG["record"], "size_from_depth": True}, old)
    assert seen_c[0]["size_from_depth"] is False


def _go_station(monkeypatch, measured):
    """--go로 도는 Station. 무엇이든 물으면 실패한다."""
    from types import SimpleNamespace
    monkeypatch.setattr(rp, "wait", lambda text, *_: pytest.fail("물었다: " + text))
    st = object.__new__(rp.Station)
    done, opened = [], []
    st.go, st.mode, st.thing, st.spots, st.c = True, "test", {"name": "컵"}, [], {"target": 1}
    st.cfg = {"gripper": {"open_min": 0.05}}
    st.arm = SimpleNamespace(width=lambda: 0.0, open_gripper=lambda: opened.append(1))

    def measure():
        if isinstance(measured, Exception):
            raise measured
        return measured
    st.measure, st.once = measure, lambda spot, plan: done.append(1) or ""
    return st, done, opened


def test_go_picks_once_without_asking(monkeypatch):
    from types import SimpleNamespace
    st, done, opened = _go_station(monkeypatch, (SimpleNamespace(x=0.5, y=0.0, z=0.04, table=0.0), None))
    assert st.loop() == 0 and done == [1] and opened == [1]


def test_go_does_not_start_or_retry_when_the_cup_is_not_ready(monkeypatch, capsys, tmp_path):
    st, done, _ = _go_station(monkeypatch, rp.sp.NotYet("컵이 안 보여요"))
    st.key = "cup"
    monkeypatch.setattr(rp, "LOG", tmp_path / "pick_trials.jsonl")
    assert st.loop() == 1 and done == [] and capsys.readouterr().out.count("컵이 안 보여요") == 1
    note = json.loads((tmp_path / "pick_after.jsonl").read_text(encoding="utf-8"))         # 화면을 못 봐도 이유를 알 수 있게 (2026-12-26 14:45)
    assert (note["thing"], note["step"], note["ok"], note["reason"]) == ("cup", "출발", False, "컵이 안 보여요")
