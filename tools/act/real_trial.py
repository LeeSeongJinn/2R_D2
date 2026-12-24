"""⚠ 이 프로그램은 로봇과 그리퍼를 움직인다 (--check 제외). 사람이 비상정지 버튼 옆에서 직접 실행한다.

  python tools/act/real_trial.py --check       로봇을 움직이지 않는다: 연결, 갑 찾기, 모델의 첫 답과 검사까지
  python tools/act/real_trial.py --stop-test   홈에서 옆으로 느리게 돌다가 멈추기. 모델을 쓰기 전에 먼저 한다
  python tools/act/real_trial.py               모델로 티슈 한 번 뽑기. 구간마다 Enter를 눌러야 움직인다
  python tools/act/real_trial.py --auto        구간마다 묻지 않고 이어서 간다 (위의 것이 된 뒤에)

시험 전용이다: 사람 감시가 없으므로 테이블 근처에 아무도 없을 때만 쓴다 (사용자 결정, 2026-12-24).
움직이는 동안 멈추기: 비상정지, Ctrl+C, 카메라 창에서 아무 키.
"""
import argparse
import json
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("tools/probe", "ros2_ws/src/bedside_core", "ros2_ws/src/bedside_robot", "ros2_ws/src/bedside_vla"):
    sys.path.insert(0, str(ROOT / p))
from act_look import open_camera, open_detector  # noqa: E402
from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402
from bedside_robot import real_arm  # noqa: E402
from bedside_robot.act_arm import ActArm  # noqa: E402
from bedside_robot.act_run import ActRun, choose  # noqa: E402
from bedside_robot.rg2 import Rg2  # noqa: E402
from bedside_vla.client import PolicyClient  # noqa: E402

LOG = ROOT / "logs/act_trials.jsonl"


class Camera:
    """계속 읽어 가장 새 사진과 찍힌 시각을 들고 있는다."""

    def __init__(self):
        self.pipe, self.last, self.run, self.lock = open_camera(), (None, 0.0), True, threading.Lock()
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self) -> None:
        while self.run:
            try:
                f = self.pipe.wait_for_frames(1000).get_color_frame()
            except RuntimeError:
                continue                       # 새 사진이 없으면 옛 시각이 남고, 쓰는 쪽이 멈춘다
            if f.get_frame_timestamp_domain().name not in ("global_time", "system_time"):
                continue                       # 찍힌 시각을 모르는 사진은 쓰지 않는다
            img, t = np.asanyarray(f.get_data()).copy(), time.monotonic() - (time.time() - f.get_timestamp() / 1000.0)
            with self.lock:
                self.last = (img, t)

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

    def __enter__(self):
        self.old = {s: signal.signal(s, lambda *_: setattr(self, "why", "사람이 멈춤")) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        return self

    def __exit__(self, *_):
        for s, h in self.old.items():
            signal.signal(s, h)

    def __call__(self) -> str:
        import cv2
        img = self.cam()[0]
        if img is not None:
            img = img.copy()
            cv2.putText(img, "any key = STOP   " + self.text, (12, 28), 0, 0.7, (0, 0, 0), 4)
            cv2.putText(img, "any key = STOP   " + self.text, (12, 28), 0, 0.7, (0, 255, 255), 2)
            cv2.imshow("ACT trial", img)
            if cv2.waitKey(1) != -1:
                self.why = self.why or "창에서 멈춤"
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


def ask(text: str) -> bool:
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


def home_points(now, cfg: dict) -> list:
    """홈까지 곧게 가는 점들 (검사의 한 걸음 한계 안으로 나눈다)."""
    return list(joint_path.split(now, [cfg["start_joints"]], cfg["limits"]["first_jump"] * 0.9)[1:])


def stop_test(arm, cfg: dict, watch) -> int:
    home = np.array(cfg["start_joints"])
    if np.abs(arm.joints() - home).max() > cfg["loop"]["start_tol"]:
        print("홈 자세가 아닙니다. 움직이지 않습니다")
        return 1
    pts = [home + np.radians([d, 0, 0, 0, 0, 0]) for d in (4, 8, 12)]
    print("홈에서 1번 관절만 왼쪽으로 12도(손끝 약 2cm)를 가다가, 1.5초 뒤 스스로 정지합니다")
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
            while time.monotonic() - t0 < 1.5 and not watch():
                time.sleep(0.02)
            q1, t1 = arm.joints(), time.monotonic()
            running = arm.moving()
        finally:
            arm.stop()                         # 중간에 무엇이 잘못돼도 정지를 보낸다
        q2, t2 = arm.joints(), time.monotonic()
        time.sleep(1.0)
        q3 = arm.joints()
    tip = lambda q: joint_path.pose(q, cfg["limits"]["links"])[0] * 1000  # noqa: E731
    left = np.degrees(pts[-1][0] - q3[0])
    ok = running and left > 1 and np.abs(q3 - q2).max() < 0.0005
    print(f"정지를 보낼 때 {'움직이는 중' if running else '이미 서 있었음'}, 간 거리 {np.linalg.norm(tip(q1) - tip(home)):.1f}mm, 정지까지 {t2 - t1:.2f}초, "
          f"더 간 거리 {np.linalg.norm(tip(q2) - tip(q1)):.1f}mm, 멈춘 뒤 1초 동안 {np.linalg.norm(tip(q3) - tip(q2)):.2f}mm, 남은 각도 {left:.1f}도")
    print("결과: 정지 됨" if ok else "결과: 정지 확인 안 됨. 모델을 쓰지 마세요")
    if ok and ask("홈으로 돌아갈까요?"):
        with watch:
            watch.why = ""
            why = go(arm, cfg, home_points(arm.joints(), cfg), watch)
        print(why or "홈")
    return 0 if ok else 1


def trial(arm, cfg: dict, cam, det, policy, watch, auto: bool) -> int:
    if arm.width() < cfg["gripper"]["open_min"]:
        if not ask("그리퍼가 닫혀 있습니다. 벌어질 자리에 손이 없습니까? 열까요?"):
            return 0
        arm.open_gripper()
    if np.abs(arm.joints() - cfg["start_joints"]).max() > cfg["loop"]["start_tol"]:
        print("홈 자세가 아닙니다. 움직이지 않습니다")
        return 1
    if not ask("비상정지 옆에 있고, 테이블 근처에 아무도 없고, 테이블에 티슈 갑만 있습니까?"):
        return 0
    seen = see_box(cam, det, cfg["gate"])
    if not seen:
        print("카메라에서 티슈 갑을 찾지 못해 움직이지 않습니다")
        return 1
    print("티슈 갑을 찾았습니다 (확신 " + ", ".join(f"{c:.2f}" for c in seen) + ")")
    if not auto:
        cfg["loop"]["max_s"] = 1800            # 사람이 Enter를 누르기까지 기다리는 시간도 들어간다
    before = (lambda text: "") if auto else (lambda text: "" if ask("다음: " + text) else "사람이 그만둠")
    with watch:
        r = ActRun(cfg, arm, cam, policy, watch, lambda s: print("  " + s, flush=True), before).run()
    print(("성공: " if r.ok else "멈춤: ") + r.reason + f" / {r.segments}구간, 가장 큰 힘 변화 {r.peak_n:.1f}N"
          + (f", 닫은 자리 ({', '.join(f'{v * 1000:.0f}' for v in r.closed_at)})mm" if r.closed_at else ""))
    LOG.parent.mkdir(exist_ok=True)
    said = input("눈으로 본 결과를 적어 주세요 (예: 성공 / 옆으로 3cm 빗나감 / 갑이 딸려 옴): ").strip()
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "model": f"{cfg['model']['name']} v{cfg['model']['version']}", "ok": r.ok,
                            "reason": r.reason, "closed_at": r.closed_at, "segments": r.segments, "peak_n": r.peak_n, "auto": auto, "person": said}, ensure_ascii=False) + "\n")
    if not r.ok:
        print("로봇은 그 자리에 서 있습니다. 상태를 알려 주세요. 원인을 보기 전에는 다시 움직이지 마세요")
        return 1
    if ask("그리퍼를 열어 티슈를 놓을까요?"):
        arm.open_gripper()
    if ask("홈으로 갈까요?"):
        with watch:
            why = go(arm, cfg, home_points(arm.joints(), cfg), watch)
        print(why or "홈")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--check", "--stop-test", "--auto"):
        ap.add_argument(k, action="store_true")
    a = ap.parse_args()
    cfg, real = load_config(config_path(ROOT, "act.yaml")), load_config(config_path(ROOT, "real.yaml"))
    import rclpy
    from dsr_msgs2.srv import MoveStop
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.signals import SignalHandlerOptions
    policy = None if a.stop_test else PolicyClient(cfg["model"])
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)      # Ctrl+C 때 정지 명령을 보낼 수 있게
    node = rclpy.create_node("act_trial")
    client = node.create_client(MoveStop, f"/{real['arm']['id']}/dsr_controller2/motion/move_stop")
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    dr = real_arm.connect(real["arm"])
    real_arm.check_startup(real["arm"], dr, client, node.count_services)
    arm = ActArm(real_arm.RealArm(real["arm"], dr, client, MoveStop.Request), Rg2(real["gripper"]), cfg["speed"])
    arm.ready()
    cam = Camera()
    try:
        print(f"연결됨: 홈과 차이 {np.degrees(np.abs(arm.joints() - cfg['start_joints']).max()):.1f}도, 그리퍼 {arm.width() * 1000:.0f}mm, 힘 {np.round(arm.force(), 1).tolist()}N")
        if a.stop_test:
            return stop_test(arm, cfg, Watch(cam))
        det = open_detector()
        if not a.check:
            return trial(arm, cfg, cam, det, policy, Watch(cam), a.auto)
        seen = see_box(cam, det, cfg["gate"])
        print("티슈 갑:", ", ".join(f"{c:.2f}" for c in seen) if seen else "못 찾음 → 출발하지 않음")
        img, t = cam()
        now = arm.joints()
        path, grip = policy.ask(img, now, arm.width())
        pts, _ = choose(path, grip, now, False, cfg["loop"])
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
    sys.exit(main())
