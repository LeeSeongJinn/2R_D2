"""이 스크립트는 로봇을 움직이지 않는다. 카메라·관절값·그리퍼 폭을 읽어 모델이 가려는 곳과 안전 검사 결과를 보여 주기만 한다.

  (모델 서버와 로봇 브링업을 켠 뒤)  python tools/probe/act_look.py
  python tools/probe/act_look.py --show     찾은 물체를 표시한 카메라 창도 띄운다 (창에서 q로 끝)
  python tools/probe/act_look.py --home     로봇 없이: 로봇이 홈 자세라고 치고 카메라와 모델만 확인
  --smolvla 를 붙이면 SmolVLA로 본다 (모델 서버도 SmolVLA로 켜 둔다)
사진은 저장하지 않는다. 끝내기: Ctrl+C
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("bedside_core", "bedside_robot", "bedside_vla"):
    sys.path.insert(0, str(ROOT / "ros2_ws/src" / p))
sys.path.insert(0, str(ROOT / "tools/act"))
from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402
from bedside_robot.act_run import plan  # noqa: E402
from bedside_vla.client import PolicyClient, pick_model  # noqa: E402

SIZE, WARMUP = (848, 480, 30), 15        # 녹화 때와 같은 크기와 장수
FRESH_S = 0.5


class Joints:
    """드라이버가 내보내는 관절값을 받기만 한다."""

    def __init__(self, ns: str):
        import rclpy
        from sensor_msgs.msg import JointState
        self.rclpy, self.q, self.t = rclpy, None, 0.0
        rclpy.init()
        self.node = rclpy.create_node("act_look")
        self.node.create_subscription(JointState, f"/{ns}/joint_states", self._got, 10)

    def _got(self, m) -> None:
        p = dict(zip(m.name, m.position))
        self.q, self.t = np.array([p[f"joint_{i}"] for i in range(1, 7)]), time.monotonic()

    def read(self):
        end = time.monotonic() + 3.0
        self.t = 0.0
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
            if time.monotonic() - self.t < FRESH_S:
                return self.q
        raise SystemExit("관절값이 오지 않습니다. 브링업이 켜져 있는지, 이 터미널에서 robot_env.sh를 읽었는지 확인하세요")


def open_camera():
    import pyrealsense2 as rs
    pipe, conf = rs.pipeline(), rs.config()
    conf.enable_stream(rs.stream.color, SIZE[0], SIZE[1], rs.format.bgr8, SIZE[2])
    conf.enable_stream(rs.stream.depth, SIZE[0], SIZE[1], rs.format.z16, SIZE[2])      # 안 쓰지만 녹화 때와 같게 켠다
    pipe.start(conf)
    for _ in range(WARMUP):
        pipe.wait_for_frames()
    return pipe


def open_any():
    """카메라 토픽이 켜져 있으면 그것을, 아니면 카메라를 직접 연다."""
    from cam import topic_camera
    return topic_camera() or open_camera()


def shut(pipe) -> None:
    pipe.stop() if hasattr(pipe, "stop") else pipe.close()


def newest(pipe) -> np.ndarray:
    if callable(pipe):                       # 토픽: 늘 가장 새 사진을 들고 있다
        img, t = pipe()
        if time.monotonic() - t > 2.0:
            raise SystemExit("카메라 토픽이 끊겼습니다. camera_topic.sh가 켜져 있는지 확인하세요")
        return img.copy()
    f = pipe.wait_for_frames()
    while True:                              # 쌓인 것은 버리고 가장 새 사진
        g = pipe.poll_for_frames()
        if not g:
            return np.asanyarray(f.get_color_frame().get_data()).copy()
        f = g


def open_detector():
    """팀에서 고른 검출기 (vision/README 2단계): YOLOE-11m-seg, 설명형 프롬프트, 기준값 0.1."""
    import torch
    torch.set_num_threads(4)
    sys.path.insert(0, str(ROOT))
    from vision.detection.open_vocab import Detector
    ev = load_config(ROOT / "vision/config/config.yaml")["detect_eval"]
    spec = next(m for m in ev["models"] if m["name"] == "yoloe-11m-seg")
    return Detector(spec, ev["prompts"]["desc"], ev["image_size"])


def describe(now, path, grip, width: float, cfg: dict) -> str:
    c = cfg["limits"]
    mm = lambda q: "{:.0f}, {:.0f}, {:.0f}".format(*(joint_path.pose(q, c["links"])[0] * 1000))  # noqa: E731
    points, shut = plan(path, grip, now, width < 0.05, cfg)
    why = joint_path.check(now, points, c) if points else ""
    close = np.flatnonzero(grip < 0.5)
    return (f"손끝 {mm(now)} → 1.5초 분량 뒤 {mm(points[-1]) if points else '그대로'} → 5초 분량 뒤 {mm(path[-1])}"
            + (f" | {close[0] / 10 + 0.1:.1f}초 뒤 닫기 ({mm(path[close[0]])})" if len(close) else " | 아직 닫지 않음")
            + (" | 이번에 닫음" if shut else "") + f" | 검사: {'통과' if not why else '막음 - ' + why}")


def show(img, tips: list, stop: str, found: list) -> bool:
    """카메라 창. q를 누르면 False. 창 글꼴에 한글이 없어 영어로 쓴다."""
    import cv2
    img = img.copy()
    for d in found:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        color = {"tissue_box": (0, 200, 0), "cup": (0, 0, 255)}.get(d.label, (255, 140, 0))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"{d.label} {d.conf:.2f}", (x1, max(y1 - 7, 14)), 0, 0.6, color, 2)
    for k, (name, p) in enumerate(tips):
        cv2.putText(img, f"{name}: x {p[0]:.0f}  y {p[1]:.0f}  z {p[2]:.0f} mm", (12, 28 + 26 * k), 0, 0.65, (0, 0, 0), 4)
        cv2.putText(img, f"{name}: x {p[0]:.0f}  y {p[1]:.0f}  z {p[2]:.0f} mm", (12, 28 + 26 * k), 0, 0.65, (255, 255, 255), 1)
    cv2.putText(img, "check: STOP" if stop else "check: OK", (12, 28 + 26 * len(tips)), 0, 0.65, (0, 0, 255) if stop else (0, 160, 0), 2)
    cv2.imshow("ACT look (robot does not move)", img)
    return cv2.waitKey(1) & 0xFF != ord("q")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", action="store_true")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--smolvla", action="store_true")
    ap.add_argument("--count", type=int, default=0, help="이만큼만 보고 끝낸다")
    a = ap.parse_args()
    cfg, real = load_config(config_path(ROOT, "act.yaml")), load_config(config_path(ROOT, "real.yaml"))
    cfg["model"] = pick_model(cfg, a.smolvla)
    policy = PolicyClient(cfg["model"], cfg["limits"]["links"])
    if a.home:
        read = lambda: (np.array(cfg["start_joints"]), 0.1)  # noqa: E731
        print("로봇을 읽지 않습니다. 홈 자세라고 치고 봅니다")
    else:
        from bedside_robot.rg2 import Rg2
        joints, g = Joints(real["arm"]["id"]), Rg2(real["gripper"])       # Rg2는 폭 읽기만 쓴다
        read = lambda: (joints.read(), g.width())  # noqa: E731
        off = np.degrees(np.abs(read()[0] - cfg["start_joints"]).max())
        print(f"홈 자세와 차이 {off:.1f}도" + ("" if off <= 1 else " (홈이 아닙니다)"))
    det = open_detector() if a.show else None
    pipe, n = open_any(), 0
    try:
        while not a.count or n < a.count:
            now, width = read()
            path, grip = policy.ask(newest(pipe), now, width)
            n += 1
            tip = lambda q: joint_path.pose(q, cfg["limits"]["links"])[0] * 1000  # noqa: E731
            points = plan(path, grip, now, width < 0.05, cfg)[0]
            stop = joint_path.check(now, points, cfg["limits"]) if points else ""
            print(f"{n}: 폭 {width * 1000:.0f} | " + describe(now, path, grip, width, cfg), flush=True)
            end = time.monotonic() + 1.0
            while time.monotonic() < end:
                if not a.show:
                    time.sleep(0.1)
                    continue
                img = newest(pipe)
                found = det.predict(img, 0.1)[0]
                if not show(img, [("now", tip(now)), ("model +5s", tip(path[-1]))], stop, found):
                    return 0
            if a.show:
                print("   찾은 물체: " + (", ".join(f"{d.label} {d.conf:.2f} 화면 ({(d.box[0] + d.box[2]) / 2:.0f}, {(d.box[1] + d.box[3]) / 2:.0f})" for d in found) or "없음"), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        shut(pipe)
    return 0


if __name__ == "__main__":
    sys.exit(main())
