"""사람 감시. 고정 카메라에서 머리·몸·손을 찾아 로봇 기준 자리를 human_state로 보낸다. 로봇에 명령하지 않는다.

  python -m bedside_gaze.human_node --ros-args -p camera:=2          번호, 이름 일부("C270"), 주소(http://<카메라 PC>:8770/desk.mjpg)

- robot 노드는 이 신호가 끊기거나 valid=false면 멈춘다. 아무도 안 보이는 것도 감시 실패다 (환자는 늘 있다)
- 영상이 멈추거나, 카메라가 움직였거나(책상 마커), 사람이 보이는데 자리를 못 재면 valid=false
- 영상은 저장하지 않는다
- 못 보는 것: 이불이나 로봇 팔에 가린 손. 물리 비상정지를 대신하지 않는다
"""
from __future__ import annotations

import os
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node

from bedside_core.config import config_path, load_config
from bedside_interfaces.msg import Heartbeat, HumanState

from . import people

MODELS = {"pose": "pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
          "hand": "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"}
PARTS = ("heads", "bodies", "hands")


class Eyes:
    """그림(BGR) → ([(몸 안의 자리 33x3, 화면 자리 33x2, 보이는 정도 33)], [(21x3, 21x2)])."""

    def __init__(self, folder: Path, most: int):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        folder.mkdir(parents=True, exist_ok=True)
        self.mp, self.ts, at = mp, 0, {}
        for name, url in MODELS.items():
            at[name] = folder / url.rsplit("/", 1)[1]
            if not at[name].is_file():
                part = at[name].with_suffix(".part")
                urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/" + url, part)
                part.replace(at[name])
        base, video = (lambda n: BaseOptions(model_asset_path=str(at[n]))), vision.RunningMode.VIDEO
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=base("pose"), running_mode=video, num_poses=most))
        self.hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=base("hand"), running_mode=video, num_hands=2 * most))

    def __call__(self, bgr) -> tuple:
        h, w = bgr.shape[:2]
        self.ts = max(int(time.monotonic() * 1000), self.ts + 1)
        im = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=bgr[:, :, ::-1].copy())
        p, d = self.pose.detect_for_video(im, self.ts), self.hand.detect_for_video(im, self.ts)
        px = lambda ls: [[q.x * w, q.y * h] for q in ls]  # noqa: E731
        m = lambda ls: [[q.x, q.y, q.z] for q in ls]  # noqa: E731
        return ([(m(b), px(a), [q.visibility for q in a]) for a, b in zip(p.pose_landmarks, p.pose_world_landmarks)],
                [(m(b), px(a)) for a, b in zip(d.hand_landmarks, d.hand_world_landmarks)])

    def close(self) -> None:
        self.pose.close()
        self.hand.close()


def markers(bgr) -> dict:
    """책상 마커 번호 → 한가운데의 화면 자리."""
    import cv2
    found, ids, _ = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters()).detectMarkers(bgr)
    return {} if ids is None else {int(i): c[0].mean(0) for i, c in zip(ids.ravel(), found)}


class HumanNode(Node):
    def __init__(self, cfg: dict, lens: people.Lens, eyes, find=markers):
        """eyes: 그림 → (사람들, 손들) (Eyes와 같은 모양). find: 그림 → 책상 마커."""
        super().__init__("human")
        self.c, self.frame, self.lens, self.eyes, self.find = cfg["human"], cfg["frames"]["base"], lens, eyes, find
        self.frozen, self.saw, self.checked, self.moved, self.why = people.Frozen(self.c["frozen_s"]), -np.inf, -np.inf, "", ""
        self.pub, self.beat = self.create_publisher(HumanState, "human_state", 10), self.create_publisher(Heartbeat, "heartbeat", 10)

    def take(self, bgr, t: float) -> None:
        """그림 한 장. t: 받은 시각 (monotonic)."""
        if self.frozen(bgr, t):
            return self.fail("카메라 영상이 멈췄어요")
        self.beat_now()
        if (bgr.shape[1], bgr.shape[0]) != self.lens.size:
            return self.fail(f"영상 크기가 잴 때와 달라요 ({bgr.shape[1]}x{bgr.shape[0]}, 잴 때 {self.lens.size[0]}x{self.lens.size[1]})")
        if t - self.checked >= self.c["recheck_s"]:
            self.checked = t
            self._still(bgr)
        if self.moved:
            return self.fail(self.moved)
        bodies, hands = self.eyes(bgr)
        if not bodies:                                   # 손만 보이는 것으로는 환자를 보고 있다고 할 수 없다
            if t - self.saw > self.c["miss_s"]:
                self.fail("사람이 보이지 않아요")
            return
        parts = [people.body(*b, self.lens, self.c) for b in bodies]
        more = [people.hand(*h, self.lens, self.c) for h in hands]
        if None in parts or None in more:
            if t - self.saw > self.c["miss_s"]:
                self.fail("사람이 보이지만 자리를 잴 수 없어요")
            return
        self.saw = t
        m = HumanState(valid=True)
        for name in PARTS:
            pts = [q for p in parts for q in p[name]] + ([q for h in more for q in h] if name == "hands" else [])
            setattr(m, name, [Point(x=float(q[0]), y=float(q[1]), z=float(q[2])) for q in pts])
        self._send(m, time.monotonic() - t)
        self._tell("")

    def _still(self, bgr) -> None:
        now = self.find(bgr)
        both = [i for i in self.lens.markers if i in now]
        if len(both) < 2:                                # 가려졌으면 알 수 없다. 앞의 판단을 그대로 둔다
            return
        off = float(np.median([np.linalg.norm(now[i] - self.lens.markers[i]) for i in both]))
        self.moved = f"카메라가 움직였어요 ({off:.0f}px). 다시 재 주세요 (tools/probe/fixed_camera.py)" if off > self.c["moved_px"] else ""

    def beat_now(self) -> None:
        m = Heartbeat(source="gaze")
        m.header.stamp = self.get_clock().now().to_msg()
        self.beat.publish(m)

    def fail(self, why: str) -> None:
        self._send(HumanState(valid=False), 0.0)
        self._tell(why)

    def _send(self, m, took: float) -> None:
        at = self.get_clock().now() - rclpy.duration.Duration(seconds=took + self.c["lag_s"])
        m.header.stamp, m.header.frame_id = at.to_msg(), self.frame
        self.pub.publish(m)

    def _tell(self, why: str) -> None:
        if why != self.why:
            self.why = why
            if why:                                      # rclpy는 한 줄에서 warn과 info를 바꿔 부르면 예외를 낸다
                self.get_logger().warn(why)
            else:
                self.get_logger().info("사람을 보고 있어요")


class Camera:
    """다른 스레드가 계속 읽고 가장 새 그림만 준다. 끊기면 다시 연다."""

    def __init__(self, source, size, open_=None):
        import cv2
        self.source, self.size, self.open = source, size, open_ or cv2.VideoCapture
        self.got, self.closed, self.cond = None, False, threading.Condition()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        import cv2
        while not self.closed:
            cap = self.open(self.source)
            if not isinstance(self.source, str):
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            while not self.closed:
                ok, img = cap.read()
                if not ok:
                    break
                with self.cond:
                    self.got = (img, time.monotonic())
                    self.cond.notify()
            cap.release()
            if not self.closed:
                time.sleep(1.0)

    def read(self, timeout: float):
        """(그림, 받은 시각). 새 그림이 없으면 None."""
        with self.cond:
            self.cond.wait_for(lambda: self.got is not None, timeout)
            got, self.got = self.got, None
        return got

    def close(self) -> None:
        self.closed = True


def source(name: str):
    """번호, 주소, 또는 카메라 이름 일부. cam_stream.py의 토큰은 GAZE_CAM_TOKEN."""
    if name.isdigit():
        return int(name)
    if name.startswith(("http://", "https://")):
        token = os.environ.get("GAZE_CAM_TOKEN", "")
        return name + (("&" if "?" in name else "?") + "token=" + token if token else "")
    for d in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda p: int(p.name[5:])):
        if name.lower() in (d / "name").read_text().lower() and (d / "index").read_text().strip() == "0":
            return int(d.name[5:])
    raise SystemExit(f"카메라를 찾지 못했어요: {name}")


def main() -> None:
    rclpy.init()
    boot = rclpy.create_node("human_params")
    root = Path(boot.declare_parameter("root", ".").value)
    name = str(boot.declare_parameter("camera", "", rclpy.node.ParameterDescriptor(dynamic_typing=True)).value)
    boot.destroy_node()
    cfg = load_config(config_path(root, "common.yaml"))
    lens = people.load(root / cfg["human"]["file"])
    if lens is None:
        raise SystemExit("고정 카메라의 자리를 아직 재지 않았어요. 먼저: python tools/probe/fixed_camera.py")
    if not name:
        raise SystemExit("고정 카메라를 정해 주세요: --ros-args -p camera:=번호")
    node = HumanNode(cfg, lens, Eyes(Path(cfg["human"]["models"]).expanduser(), cfg["human"]["most"]))
    cam = Camera(source(name), lens.size)
    try:
        while rclpy.ok():
            got = cam.read(cfg["human"]["frozen_s"])
            if got is None:
                node.fail("카메라 영상이 오지 않아요")
            else:
                node.take(*got)
            rclpy.spin_once(node, timeout_sec=0)
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()
        node.eyes.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
