"""⚠ 이 프로그램은 로봇과 그리퍼를 움직인다 (--check 제외). 사람이 비상정지 버튼 옆에서 직접 실행한다.

  python tools/act/real_trial.py --check       로봇을 움직이지 않는다: 연결, 갑 찾기, 모델의 첫 답과 검사까지
  python tools/act/real_trial.py --stop-test   홈에서 옆으로 돌다가 멈추기. 속도를 바꾸면 모델을 쓰기 전에 먼저 한다
  python tools/act/real_trial.py               모델로 티슈 한 번 뽑기. 구간마다 Enter를 눌러야 움직인다
  python tools/act/real_trial.py --auto        구간마다 묻지 않고 이어서 간다 (위의 것이 된 뒤에)
  python tools/act/real_trial.py --go          한 번도 묻지 않는다: 알리고 몇 초 뒤 홈 → 뽑기 → 홈. 이 명령을 치는 것이
                                               "비상정지 옆에 있고, 근처에 아무도 없고, 티슈 갑만 있다"는 확인이다. 검사와 한계는 그대로
  python tools/act/real_trial.py --open        팔은 그대로 두고 그리퍼만 연다 (--go가 쥐고 온 티슈를 받을 때. 로봇 서버는 열려 있어야 일을 받는다)

  python tools/act/real_trial.py --model-only  마지막 맞추기도 모델에 맡긴다 (비교용. 옆을 집을 수 있다)
  모델은 늘 SmolVLA다 (모델 서버 8790). --smolvla는 예전 명령을 그대로 쓰라고 받기만 한다
  --slow    를 붙이면 절반 속도로 간다. 처음 해 보는 모델은 이것부터
기본은 갑 위까지 모델이 가고, 집기는 깊이로 잰 티슈에 맞춘다.

시험 전용이다: 사람 감시가 없으므로 테이블 근처에 아무도 없을 때만 쓴다 (사용자 결정, 2026-12-24).
움직이는 동안 멈추기: 비상정지, Ctrl+C, 카메라 창에서 스페이스나 글자 키 (Enter는 무시).
"""
import argparse
import contextlib
import json
import signal
import sys
import threading
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("tools/act", "tools/probe", "ros2_ws/src/bedside_core", "ros2_ws/src/bedside_robot", "ros2_ws/src/bedside_vla"):
    sys.path.insert(0, str(ROOT / p))
from act_look import FRESH_S, open_camera, open_detector  # noqa: E402
from cam import topic_camera  # noqa: E402
from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402
from bedside_robot import real_arm, side_pick, tissue  # noqa: E402
from bedside_robot.act_arm import ActArm  # noqa: E402
from bedside_robot.act_run import ActRun, plan, rise  # noqa: E402
from bedside_robot.rg2 import Rg2  # noqa: E402
from bedside_vla.client import PolicyClient, pick_model  # noqa: E402

LOG = ROOT / "logs/act_trials.jsonl"


class Camera:
    """계속 읽어 가장 새 사진과 찍힌 시각을 들고 있는다."""

    def __init__(self):
        self.pipe, self.last, self.frames, self.run, self.lock = open_camera(), (None, 0.0), None, True, threading.Lock()
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self) -> None:
        while self.run:
            try:
                fs = self.pipe.wait_for_frames(1000)
                f = fs.get_color_frame()
            except RuntimeError:
                continue                       # 새 사진이 없으면 옛 시각이 남고, 쓰는 쪽이 멈춘다
            if f.get_frame_timestamp_domain().name not in ("global_time", "system_time"):
                continue                       # 찍힌 시각을 모르는 사진은 쓰지 않는다
            img, t = np.asanyarray(f.get_data()).copy(), time.monotonic() - (time.time() - f.get_timestamp() / 1000.0)
            fs.keep()
            with self.lock:
                self.last, self.frames = (img, t), fs

    def depth(self) -> tuple:
        """가장 새 깊이 그림(m, 컬러 사진에 맞춤)과 (fx, fy, cx, cy)."""
        import pyrealsense2 as rs
        with self.lock:
            fs, t = self.frames, self.last[1]
        if fs is None or time.monotonic() - t > FRESH_S:
            raise RuntimeError("카메라 사진이 오지 않아요")
        d = rs.align(rs.stream.color).process(fs).get_depth_frame()
        i = d.profile.as_video_stream_profile().get_intrinsics()
        return np.asanyarray(d.get_data()) * float(d.get_units()), (i.fx, i.fy, i.ppx, i.ppy)

    def __call__(self) -> tuple:
        with self.lock:
            return self.last

    def close(self) -> None:
        self.run = False
        self.th.join(2.0)
        self.pipe.stop()


class Watch:
    """멈출 이유: Ctrl+C, 창에서 누른 키. 부를 때마다 카메라 창을 새로 그린다."""

    def __init__(self, cam):
        self.cam, self.why, self.text = cam, "", ""
        self.window = True                    # 카메라 창("ACT trial")을 띄운다. False면 창도, 창에서 누르는 멈춤도 없다 (tools/integrated)
        self.ear = lambda: ""                 # 말로 멈추라고 했는지 (tools/integrated --voice)

    def __enter__(self):
        self.old = {s: signal.signal(s, lambda *_: setattr(self, "why", "사람이 멈춤")) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        return self

    def __exit__(self, *_):
        for s, h in self.old.items():
            signal.signal(s, h)

    def key(self, k: int) -> None:
        """창에서 누른 키. Enter는 터미널에 누르려던 것이 창으로 들어온 것이라 무시한다 (2026-12-24 실물에서 이것으로 보이는 멈춤 3번).
        Shift·한영 같은 보조 키(225~238)도 무시한다. 나머지는 모두 멈춘다."""
        if k != -1 and (k & 0xFF) not in (10, 13, 141, *range(225, 239)):
            self.why = self.why or f"사람이 카메라 창에서 키를 누름 (키 번호 {k & 0xFF})"

    def __call__(self) -> str:
        import cv2
        img = self.cam()[0]
        if not self.window:
            time.sleep(0.001)                 # 창이 있을 때 waitKey가 쉬던 만큼
        elif img is not None:
            img = img.copy()
            cv2.putText(img, "SPACE = STOP   " + self.text, (12, 28), 0, 0.7, (0, 0, 0), 4)
            cv2.putText(img, "SPACE = STOP   " + self.text, (12, 28), 0, 0.7, (0, 255, 255), 2)
            cv2.imshow("ACT trial", img)
            self.key(cv2.waitKey(1))
        self.why = self.why or self.ear()
        return self.why


def see_box(cam, det, gate: dict) -> list:
    """이어서 gate.frames장에서 모두 갑이 보이면 확신 정도들, 아니면 빈 목록."""
    out, used = [], 0.0
    end = time.monotonic() + 5.0
    while len(out) < gate["frames"]:
        img, t = cam()
        if time.monotonic() > end:
            return []
        if img is None or t <= used or time.monotonic() - t > 0.5:
            time.sleep(0.02)
            continue
        used = t
        c = [d.conf for d in det.predict(img, gate["conf"])[0] if d.label == gate["label"]]
        if not c:
            return []
        out.append(max(c))
    return out


def measure_box(depth_m, k, q, hand, tcp: float, cfg: dict, near=None):
    """깊이 그림에서 갑 윗면을 찾아 네 모서리(4x2 m)와 짧은 변 길이. 갑 같은 것이 없으면 None. k: (fx, fy, cx, cy)
    near: 홈에서 잰 갑 가운데 (x, y). 있으면 그 둘레의 조각을 합쳐 잰다 (선 휴지가 윗면을 둘로 가른다)"""
    import cv2
    g, low = cfg["gate"], cfg["limits"]["low"]
    p, r = joint_path.frame(q, cfg["limits"]["links"])
    v, u = np.mgrid[0:depth_m.shape[0]:4, 0:depth_m.shape[1]:4]
    z = depth_m[::4, ::4]
    pts = np.stack([(u - k[2]) / k[0] * z, (v - k[3]) / k[1] * z, z], -1) @ (r @ hand[:3, :3]).T + p - r[:, 2] * tcp + r @ hand[:3, 3] / 1000
    ok = (z > 0.1) & (pts[..., 2] > g["top"][0]) & (pts[..., 2] < g["top"][1])
    for i in (0, 1):
        ok &= (pts[..., i] > low["min"][i]) & (pts[..., i] < low["max"][i])
    n, lab, stat, _ = cv2.connectedComponentsWithStats(ok.astype(np.uint8), connectivity=8)
    if n < 2:
        return None
    top = lab == 1 + int(np.argmax(stat[1:, 4]))
    if near is not None:
        parts = [i for i in range(1, n) if stat[i, 4] >= 20 and np.hypot(*(np.median(pts[lab == i][:, :2], 0) - near)) < tissue.NEAR]
        if not parts:
            return None
        top = np.isin(lab, parts)
    rect = cv2.minAreaRect((pts[top][:, :2] * 1000).astype(np.float32))
    a, b = min(rect[1]) / 1000, max(rect[1]) / 1000
    return (cv2.boxPoints(rect) / 1000, a) if g["size_min"] <= a and b <= g["size_max"] else None


def outside(corners, short: float, cfg: dict):
    """(x, y)가 갑 윤곽 밖으로 몇 m 나갔는지 (안이면 0). 갑이 화면에 잘렸으면 안 보이는 만큼 빼 준다."""
    import cv2
    c, hidden = (np.asarray(corners) * 1000).astype(np.float32), max(0.0, cfg["gate"]["size"] - short)
    return lambda xy: max(0.0, -cv2.pointPolygonTest(c, (float(xy[0]) * 1000, float(xy[1]) * 1000), True) / 1000 - hidden)


def box_finder(cam, cfg: dict):
    """관절 → 갑을 재서 만든 outside 함수. 로봇이 서 있을 때만 부른다. 1초 안에 못 재면 None."""
    vis = ROOT / "vision/config"
    hand = np.load((vis.parent / load_config(vis / "config.yaml")["capture"]["hand_eye_file"]).resolve())
    tcp = load_config(config_path(ROOT, "real.yaml"))["arm"]["tcp_length"]

    def find(q):
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            got = measure_box(*cam.depth(), q, hand, tcp, cfg, find.near)
            if got:
                find.center = got[0].mean(0)
                return outside(*got, cfg)
            time.sleep(0.05)
        if find.near is not None:                          # 휴지가 가려 크기를 못 재면, 홈에서 잰 가운데에서 갑 반 폭의 원 안만 갑으로 본다 (네모보다 좁다)
            return lambda xy, mid=np.array(find.near): max(0.0, float(np.hypot(*(np.asarray(xy[:2], float) - mid))) - cfg["gate"]["size"] / 2)
        return None
    find.near = None                                       # 홈에서 잰 갑 가운데. 휴지 녹화가 적어 준다 (record_tissue.py)
    find.center = None                                     # 마지막으로 잰 갑 가운데 (x, y). 홈에서 잰 것은 ActRun이 갑을 놓쳤을 때 쓴다
    return find


def aimer(cam, cfg: dict):
    """관절 → 깊이로 잰 집을 자리 (tissue.Grasp). 로봇이 서 있을 때만 부른다."""
    vis = ROOT / "vision/config"
    hand = np.load((vis.parent / load_config(vis / "config.yaml")["capture"]["hand_eye_file"]).resolve())
    tcp = load_config(config_path(ROOT, "real.yaml"))["arm"]["tcp_length"]

    def aim(q):
        ds, used, end = [], 0.0, time.monotonic() + 2.0
        while len(ds) < cfg["aim"]["frames"]:
            if time.monotonic() > end:
                raise tissue.NoTissue("깊이 사진이 오지 않아요")
            t = cam()[1]
            if t > used:
                used = t
                d, k = cam.depth()
                ds.append(np.where(d > 0, d, np.nan))
            time.sleep(0.01)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # 다섯 장 모두 못 잰 점
            d = np.nan_to_num(np.nanmedian(ds, 0))
        p, r = joint_path.frame(q, cfg["limits"]["links"])
        aim.points = tissue.points(d, k, p - r[:, 2] * tcp + r @ hand[:3, 3] / 1000, r @ hand[:3, :3])      # 다른 집을 자리를 찾을 때 쓴다 (tools/integrated)
        return tissue.find(aim.points, cfg["tissue"], aim.near)
    aim.points, aim.near = None, None                           # near: 홈에서 잰 갑 가운데 (x, y). 휴지 녹화가 적어 준다 (record_tissue.py)
    return aim


def tipper(cam, cfg: dict):
    """(관절, 갑 가운데) → 깊이 사진 한 장으로 잰 휴지 끝 (tissue.tip). 로봇이 서 있을 때만 부른다."""
    vis = ROOT / "vision/config"
    hand = np.load((vis.parent / load_config(vis / "config.yaml")["capture"]["hand_eye_file"]).resolve())
    tcp = load_config(config_path(ROOT, "real.yaml"))["arm"]["tcp_length"]
    return lambda q, mid: tissue.tip(*cam.depth(), q, hand, tcp, cfg, mid)


def pick_speed(speed: dict, slow: bool) -> dict:
    """slow면 가는 속도만 줄인다. 멈추는 한계(tip_max)는 그대로다."""
    return {**speed, **speed["slow"]} if slow else speed


def ask(text: str) -> bool:
    """움직이는 동안 미리 눌린 키는 버린다. 버리지 않으면 그 Enter가 다음 움직임의 '예'가 된다 (2026-12-29 실물: 미리 친 글자가 답으로 들어감)."""
    if sys.stdin.isatty():
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    return input(text + " (Enter = 예, q = 아니오) ").strip() == ""


def go(arm, cfg: dict, points, watch) -> str:
    """검사한 길을 느리게 간다 (홈으로, 정지 시험). ActRun의 이동과 감시를 그대로 쓴다. 문제면 이유."""
    now = arm.joints()
    why = joint_path.check(now, points, cfg["limits"])
    if why:
        return why
    run = ActRun(cfg, arm, None, None, watch)
    run.end, run.force0 = time.monotonic() + cfg["loop"]["max_s"], np.asarray(arm.force(), float)
    try:
        run._move(now, points)
    except Exception as e:
        arm.stop()
        return str(e)
    return ""


def home_paths(now, cfg: dict):
    """홈까지 가는 길 [올라가기, 홈으로]. 손끝이 낮으면 먼저 올라간다. 갈 수 없으면 이유(글)."""
    out = rise(now, cfg)
    if out is None:
        return "여기서는 위로 올라갈 수 없어요"
    now = out[-1][-1] if out else now
    out.append(list(joint_path.split(now, [cfg["start_joints"]], cfg["limits"]["first_jump"] * 0.9)[1:]))
    return out


def at_home(arm, cfg: dict) -> bool:
    return np.abs(arm.joints() - cfg["start_joints"]).max() <= cfg["loop"]["start_tol"]


def go_home(arm, cfg: dict, watch) -> str:
    """홈으로 간다. 출발 전에 길 전체를 검사한다. 문제면 이유, 도착하면 ""."""
    now = arm.joints()
    paths = home_paths(now, cfg)
    if isinstance(paths, str):
        return paths
    for p in paths:
        why = joint_path.check(now, p, cfg["limits"])
        if not why and "side" in cfg:                    # 그리퍼 모양을 아는 물건이면 튀어나온 카메라와 그리퍼가 벽(금지 구역)에 닿는지도
            why = side_pick.guard(now, p, cfg)
        if why:
            return why
        now = p[-1]
    with watch:
        watch.why = ""
        for p in paths:
            why = go(arm, cfg, p, watch)
            if why:
                return why
    return "" if at_home(arm, cfg) else "홈에 도착하지 못했어요"


def start_at_home(arm, cfg: dict, watch, sure: bool = False) -> bool:
    """홈이 아니면 사람에게 묻고 홈으로 간다. sure: 이미 확인을 받았다 (--go)."""
    if at_home(arm, cfg):
        return True
    p = joint_path.pose(arm.joints(), cfg["limits"]["links"])[0] * 1000
    if not sure:
        print(f"홈 자세가 아닙니다 (손끝 {p[0]:.0f}, {p[1]:.0f}, {p[2]:.0f}mm)")
    if not sure and not ask("비상정지 옆에 있고 테이블 근처에 아무도 없습니까? 홈으로 갑니다"):
        return False
    why = go_home(arm, cfg, watch)
    print("홈에 왔습니다" if not why else f"홈으로 가지 못함: {why}. 로봇은 그 자리에 있습니다. 더 움직이지 말고 알려 주세요")
    return not why


def stop_test(arm, cfg: dict, watch) -> int:
    home = np.array(cfg["start_joints"])
    if not start_at_home(arm, cfg, watch):
        return 1
    pts = [home + np.radians([d, 0, 0, 0, 0, 0]) for d in (7, 14, 21)]
    print("홈에서 1번 관절만 왼쪽으로 21도(손끝 약 3.5cm)를 가다가, 7도쯤에서 스스로 정지합니다")
    if not ask("비상정지 옆에 있고 테이블 근처에 아무도 없습니까?"):
        return 0
    why = joint_path.check(home, pts, cfg["limits"])
    if why:
        print("검사가 막음:", why)
        return 1
    seconds = joint_path.duration(home, pts, cfg["limits"], cfg["speed"])
    with watch:
        t0 = time.monotonic()
        try:
            arm.start_path(pts, seconds)
            while np.abs(arm.joints() - home).max() < np.radians(7) and time.monotonic() - t0 < seconds + 1 and not watch():
                time.sleep(0.02)
            q1, t1 = arm.joints(), time.monotonic()
            running = arm.moving()
        finally:
            arm.stop()                         # 중간에 무엇이 잘못돼도 정지를 보낸다
        q2, t2 = arm.joints(), time.monotonic()
        time.sleep(1.0)
        q3 = arm.joints()
    tip = lambda q: joint_path.pose(q, cfg["limits"]["links"])[0] * 1000  # noqa: E731
    left = abs(np.degrees(pts[-1][0] - q3[0]))
    ok = running and left > 1 and np.abs(q3 - q2).max() < 0.0005
    print(f"정지를 보낼 때 {'움직이는 중' if running else '이미 서 있었음'}, 간 거리 {np.linalg.norm(tip(q1) - tip(home)):.1f}mm, 정지까지 {t2 - t1:.2f}초, "
          f"더 간 거리 {np.linalg.norm(tip(q2) - tip(q1)):.1f}mm, 멈춘 뒤 1초 동안 {np.linalg.norm(tip(q3) - tip(q2)):.2f}mm, 남은 각도 {left:.1f}도")
    print("결과: 정지 됨" if ok else "결과: 정지 확인 안 됨. 모델을 쓰지 마세요")
    if ok and ask("홈으로 돌아갈까요?"):
        print(go_home(arm, cfg, watch) or "홈")
    return 0 if ok else 1


def trial(arm, cfg: dict, cam, det, policy, watch, auto: bool, model_only: bool = False, go_on: bool = False) -> int:
    auto = auto or go_on
    if go_on:
        print(f"⚠ {cfg['go_wait_s']}초 뒤 팔이 움직입니다 (그만두기: Ctrl+C). 비상정지 옆에 서고, 팔 근처를 비우고, 책상에는 티슈 갑만", flush=True)
        time.sleep(cfg["go_wait_s"])
    if not start_at_home(arm, cfg, watch, go_on):
        return 1
    if arm.width() < cfg["gripper"]["open_min"]:
        if not go_on and not ask("그리퍼가 닫혀 있습니다. 벌어질 자리에 손이 없습니까? 열까요?"):
            return 0
        arm.open_gripper()
    if not go_on and not ask("비상정지 옆에 있고, 테이블 근처에 아무도 없고, 테이블에 티슈 갑만 있습니까?"):
        return 0
    seen = see_box(cam, det, cfg["gate"])
    if not seen:
        print("카메라에서 티슈 갑을 찾지 못해 움직이지 않습니다")
        return 1
    print("티슈 갑을 찾았습니다" + ("" if go_on else " (확신 " + ", ".join(f"{c:.2f}" for c in seen) + ")"))
    if not auto:
        cfg["loop"]["max_s"] = 1800            # 사람이 Enter를 누르기까지 기다리는 시간도 들어간다
    before = (lambda text: "") if auto else (lambda text: "" if ask("다음: " + text) else "사람이 그만둠")
    with watch:
        r = ActRun(cfg, arm, cam, policy, watch, (lambda s: None) if go_on else (lambda s: print("  " + s, flush=True)), before, box_finder(cam, cfg), None if model_only else aimer(cam, cfg)).run()
    if go_on:
        print("끝까지 감. 휴지가 잡혔는지 눈으로 보세요" if r.ok else "멈춤: " + r.reason)
    else:
        print(("끝까지 감 (티슈가 실제로 뽑혔는지는 눈으로 보세요): 닫은 폭 " + " → ".join(f"{w * 1000:.1f}" for w in r.widths) + "mm" if r.ok else "멈춤: " + r.reason) + f"\n  (참고: {r.segments}구간, 힘은 최대 {r.peak_n:.1f}N으로 한계 {cfg['force']['total']:.0f}N)"
              + (f", 닫은 자리 ({', '.join(f'{v * 1000:.0f}' for v in r.closed_at)})mm" if r.closed_at else ""))
    LOG.parent.mkdir(exist_ok=True)
    said = "" if go_on else input("눈으로 본 결과를 적어 주세요 (예: 성공 / 옆으로 3cm 빗나감 / 갑이 딸려 옴): ").strip()
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "model": f"{cfg['model']['name']} v{cfg['model']['version']}", "ok": r.ok,
                            "reason": r.reason, "closed_at": r.closed_at, "segments": r.segments, "peak_n": r.peak_n, "auto": auto, "person": said, "widths": r.widths, "aim": r.aim, "model_only": model_only, "trace": r.trace}, ensure_ascii=False) + "\n")
    if not r.ok:
        print("로봇은 그 자리에 서 있습니다" if go_on else "로봇은 그 자리에 서 있습니다. 상태를 알려 주세요. 원인을 보기 전에는 다시 움직이지 마세요")
        return 1
    if go_on:                                  # 티슈를 쥔 채 홈으로. 다음에 켤 때 홈에서 그리퍼를 연다
        why = go_home(arm, cfg, watch)
        print(f"홈으로 가지 못함: {why}. 로봇은 그 자리에 있습니다" if why else "홈에 왔습니다. 그리퍼는 닫은 채입니다")
        return 1 if why else 0
    if ask("그리퍼를 열어 티슈를 놓을까요?"):
        arm.open_gripper()
    if ask("홈으로 갈까요?"):
        print(go_home(arm, cfg, watch) or "홈")
    return 0


def open_only(arm, cfg: dict) -> int:
    """홈에서 그리퍼만 연다. 다른 자리에서는 무엇을 쥐고 어디에 떨어뜨릴지 모르므로 열지 않는다."""
    if not at_home(arm, cfg):
        print("홈이 아니라서 열지 않습니다")
        return 1
    arm.open_gripper()
    print("그리퍼를 열었습니다")
    return 0


def connect(cfg: dict, real: dict) -> ActArm:
    """로봇과 그리퍼에 연결한다. 움직이지 않는다. 로봇 설정이나 상태가 맞지 않으면 예외."""
    import rclpy
    from dsr_msgs2.srv import MoveStop
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)      # Ctrl+C 때 정지 명령을 보낼 수 있게
    node = rclpy.create_node("act_trial")
    client = node.create_client(MoveStop, f"/{real['arm']['id']}/dsr_controller2/motion/move_stop")
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    dr = real_arm.connect(real["arm"])
    real_arm.check_startup(real["arm"], dr, client, node.count_services)
    arm = ActArm(real_arm.RealArm(real["arm"], dr, client, MoveStop.Request), Rg2(real["gripper"]), cfg["speed"])
    arm.listen(node)
    arm.ready()
    return arm


def warn_zones() -> None:
    """벽·기기 자리를 적지 않았으면 알린다. 카메라는 바로 아래 책상만 보므로 로봇은 벽을 스스로 알 수 없다."""
    if load_config(config_path(ROOT, "common.yaml"))["forbidden_boxes"] is None:
        print("⚠ 벽·기기·침대 자리(common.yaml forbidden_boxes)가 비어 있어 로봇이 벽을 모릅니다. 팔이 지나는 넓이: python tools/act/sweep.py. 그 안에 벽이 없는지 먼저 보세요")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--check", "--stop-test", "--auto", "--go", "--open", "--model-only", "--smolvla", "--slow"):
        ap.add_argument(k, action="store_true")
    a = ap.parse_args()
    from fetch_server import zones
    cfg, real = zones(load_config(config_path(ROOT, "act.yaml")), "real"), load_config(config_path(ROOT, "real.yaml"))
    say = (lambda text: None) if (a.go or a.open) and not a.check else print      # --go는 티슈 뽑기에 필요한 말만 한다 (2026-12-26 사용자 요청)
    if say is print:
        warn_zones()
    cfg["model"] = pick_model(cfg)
    cfg["speed"] = pick_speed(cfg["speed"], a.slow)
    say(f"모델 {cfg['model']['name']} v{cfg['model']['version']}, 속도 {cfg['speed']['tip'] * 1000:.0f}mm/s")
    policy = None if a.stop_test or a.open else PolicyClient(cfg["model"])
    with contextlib.redirect_stdout(sys.stdout if say is print else sys.stderr):      # 두산 라이브러리가 찍는 이름들
        arm = connect(cfg, real)
    if a.open:                                                 # 카메라 없이도 연다 (실물 2026-12-29: 카메라가 안 잡혀 그리퍼를 못 열었다)
        return open_only(arm, cfg)
    with contextlib.redirect_stdout(sys.stdout if say is print else sys.stderr):
        cam = topic_camera() or Camera()
    say("카메라: " + ("토픽으로 받음 (다른 PC와 같이 봄)" if not isinstance(cam, Camera) else "직접 엶"))
    try:
        say(f"연결됨: 홈과 차이 {np.degrees(np.abs(arm.joints() - cfg['start_joints']).max()):.1f}도, 그리퍼 {arm.width() * 1000:.0f}mm, 힘 {np.round(arm.force(), 1).tolist()}N")
        if a.stop_test:
            return stop_test(arm, cfg, Watch(cam))
        det = open_detector()
        if not a.check:
            return trial(arm, cfg, cam, det, policy, Watch(cam), a.auto, a.model_only, a.go)
        seen = see_box(cam, det, cfg["gate"])
        print("티슈 갑:", ", ".join(f"{c:.2f}" for c in seen) if seen else "못 찾음 → 출발하지 않음")
        img, t = cam()
        now = arm.joints()
        find = box_finder(cam, cfg)
        print("깊이로 잰 갑 가운데:", np.round(find.center * 1000).tolist() if find(now) else "없음")
        path, grip = policy.ask(img, now, arm.width())
        pts, _ = plan(path, grip, now, False, cfg)
        why = joint_path.check(now, pts, cfg["limits"])
        print(f"사진 {time.monotonic() - t:.2f}초 전, 첫 구간 {joint_path.duration(now, pts, cfg['limits'], cfg['speed']):.1f}초, 검사: {why or '통과'}")
        t = time.monotonic()
        for _ in range(30):
            arm.force(), arm.moving(), arm.joints()
        print(f"힘·이동·관절 한 번 읽기 {(time.monotonic() - t) / 30 * 1000:.1f}ms")
        return 0
    finally:
        cam.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        if "--go" in sys.argv or "--open" in sys.argv:
            print(f"멈춤: {e}", flush=True)      # tissue.sh는 stderr를 파일로 돌리므로 이유 한 줄은 화면에 남긴다
        raise
