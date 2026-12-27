"""이 스크립트는 로봇을 움직이지 않는다. 손목 D435로 사람의 입이 어디 있는지 재서 보여 주기만 한다 (먹여주기).

  python tools/probe/mouth_look.py             로봇 없이: 카메라에서 입까지의 거리. 자로 잰 값과 비교한다
  python tools/probe/mouth_look.py --robot     로봇 드라이버가 켜져 있을 때: 로봇 기준 입 위치 (관절값 토픽만 받는다)
  --show    카메라 창에 입과 눈 자리를 그린다 (창에서 q로 끝)
venvs/human/bin/python으로 실행한다. 카메라 토픽이 켜져 있으면 그것을 받고, 아니면 USB 카메라를 직접 연다.
얼굴 사진은 저장하지 않는다. 끝내기: Ctrl+C
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("ros2_ws/src/bedside_core", "ros2_ws/src/bedside_perception", "tools/act", "tools/probe", ""):
    sys.path.insert(0, str(ROOT / p))
from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402
from bedside_perception import mouth  # noqa: E402

STILL = 0.001        # 사진을 받는 동안 관절이 이보다 돌면 움직이는 중 [rad]


def open_camera():
    """(닫는 함수, 한 장 받는 함수). 한 장: (컬러 BGR, 깊이 m, K)."""
    from cam import topic_camera
    c = topic_camera()
    if c is not None:
        def topic():
            img, mm, _ = c.read()
            fx, fy, cx, cy = c.k
            return img, mm * 0.001, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        return c.close, topic
    from vision.capture.sources import RealSenseSource
    s = RealSenseSource(load_config(ROOT / "vision/config/config.yaml")["capture"]["realsense"])
    k = s.camera()

    def usb():
        img, raw = s.read()
        return img, raw * k["depth_scale_m"], k["K"]
    return s.close, usb


def shooter(grab, faces, c: dict, joints=None, camera_at=None, draw=lambda img, px, got: None):
    """mouth.find에 줄 shot. joints가 없으면 카메라 기준으로 잰다."""
    def shot():
        before = joints() if joints else None
        img, depth, K = grab()
        T = np.eye(4)
        px, got = [], None
        try:
            if joints:
                now = joints()
                if np.abs(now - before).max() > STILL:
                    raise mouth.NotSeen("팔이 움직이는 중이라 재지 않아요")
                T = camera_at(now)
            px = faces(img)
            got = mouth.measure(px, depth, K, T, c)
            return got
        finally:
            draw(img, px, got)
    return shot


def window(img, px, got) -> None:
    """창 글꼴에 한글이 없어 영어로 쓴다."""
    img, color = img.copy(), (0, 200, 0) if got else (0, 0, 255)
    for f in px:
        for i in (*mouth.OUTER, *mouth.EYES, mouth.CHIN):
            cv2.circle(img, tuple(int(v) for v in f[i]), 2, color, -1)
    text = "no mouth" if got is None else "x {:.0f}  y {:.0f}  z {:.0f} mm".format(*(got.point * 1000))
    cv2.putText(img, text, (12, 28), 0, 0.7, color, 2)
    cv2.imshow("mouth (robot does not move)", img)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        raise KeyboardInterrupt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", action="store_true")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--count", type=int, default=0, help="이만큼만 재고 끝낸다")
    a = ap.parse_args()
    c = load_config(config_path(ROOT, "perception.yaml"))["mouth"]
    folder = Path(load_config(config_path(ROOT, "common.yaml"))["human"]["models"]).expanduser()
    joints = camera_at = None
    if a.robot:
        from act_look import Joints
        real, links = load_config(config_path(ROOT, "real.yaml"))["arm"], load_config(config_path(ROOT, "act.yaml"))["limits"]["links"]
        hand = np.load(config_path(ROOT, "perception.yaml").parent / "flange_to_cam.npy")
        joints = Joints(real["id"]).read
        camera_at = lambda q: joint_path.camera(q, links, hand, real["tcp_length"])  # noqa: E731
    try:
        close, grab = open_camera()
    except RuntimeError as e:                    # SourceError도 RuntimeError
        raise SystemExit(f"카메라를 열지 못했습니다: {e}") from e
    faces = mouth.Faces(folder)
    shot, n = shooter(grab, faces, c, joints, camera_at, window if a.show else lambda *_: None), 0
    print("로봇 기준 입 위치 (앞 x, 왼쪽 y, 위 z)" if a.robot else "카메라 기준 입 위치. 로봇 기준은 --robot", flush=True)
    try:
        while not a.count or n < a.count:
            n, start = n + 1, time.monotonic()
            try:
                m = mouth.find(shot, c)
            except mouth.NotSeen as e:
                print(f"{n}: 못 잼 - {e}", flush=True)
                continue
            x, y, z = m.point * 100
            print(f"{n}: x {x:.1f}  y {y:.1f}  z {z:.1f} cm" + ("" if a.robot else f" | 카메라에서 입까지 {np.linalg.norm(m.point) * 100:.1f}cm")
                  + f" | 눈꼬리 사이 {m.eyes * 100:.1f}cm | {time.monotonic() - start:.1f}초", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        close()
        faces.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
