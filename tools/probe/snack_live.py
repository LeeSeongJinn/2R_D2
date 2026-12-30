"""이 스크립트는 로봇을 움직이지 않는다. 손목 카메라로 과자를 실시간으로 찾아 창에 보여 준다. 사진은 저장하지 않는다.

  tools/robot/arm_run.sh tools/probe/snack_live.py                 q로 끝
  --model 폴더      다른 모델 (기본: vision/models/snack-rfdetr_test, 과자만 배운 시험용)
  --conf 0.5        이보다 확신이 낮으면 그리지 않는다
  --seconds 20      창 없이 이만큼 돌리고 숫자만 보여 준다
창: 노란 윤곽과 확신, 로봇 기준 자리(cm, 앞 x, 왼쪽 y), 초당 찾는 횟수. 초록 네모는 로봇이 집을 수 있는 구역(feeding.yaml plate.area).
그림은 카메라 속도로 바뀌고, 윤곽은 마지막으로 찾은 것이다 (팔이나 접시를 움직이면 조금 늦게 따라온다).
"""
import argparse
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("tools/act", "tools/probe", "ros2_ws/src/bedside_core", "ros2_ws/src/bedside_robot", "ros2_ws/src/bedside_perception"):
    sys.path.insert(0, str(ROOT / p))
from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402
from bedside_perception.locate import cloud  # noqa: E402

OLD_S = 0.7              # 이보다 오래된 결과는 그리지 않는다


def spot(mask, mm, K, T):
    """윤곽 안의 깊이로 잰 과자 가운데 (x, y) [m]. 깊이가 모자라면 None."""
    p = cloud(np.where(mask, mm, 0) * 0.001, K, T)
    p = p[(p[:, 2] > 0.01) & (p[:, 2] < 0.09)] if len(p) else p
    return None if len(p) < 30 else np.median(p[:, :2], axis=0)


class Finder:
    """따로 도는 스레드에서 가장 새 사진으로 계속 찾는다."""

    def __init__(self, cam, eyes, view, home):
        self.cam, self.eyes, self.view, self.home, self.run = cam, eyes, view, home, True
        self.got, self.times, self.why = None, deque(maxlen=30), ""      # got: (찍힌 시각, 찾은 것들, 자리들)
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self) -> None:
        seen = 0.0
        while self.run:
            try:
                img, mm, t = self.cam.peek()
                if t <= seen:
                    time.sleep(0.003)
                    continue
                seen, q = t, self.view.joints()
                found = [s for s in self.eyes.find(img, whole=q is None or not self.home(q)) if s.label == "snack"]
                K, T = self.view.eye(q)
                self.got = t, found, [None if T is None else spot(s.mask, mm, K, T) for s in found]
                self.times.append(time.monotonic())
                self.why = ""
            except Exception as e:
                self.why = str(e)
                time.sleep(0.1)

    def rate(self) -> float:
        t = list(self.times)
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 else 0.0


class View:
    def __init__(self, cam, joints, hand, tcp, links):
        self.cam, self.read, self.hand, self.tcp, self.links, self.last = cam, joints, hand, tcp, links, None
        threading.Thread(target=self._listen, daemon=True).start()      # 관절값은 이 스레드만 읽는다 (두 곳에서 읽으면 'Executor is already spinning')

    def _listen(self) -> None:
        while True:
            try:
                self.last = np.asarray(self.read(), float), time.monotonic()
            except (Exception, SystemExit):                  # 드라이버가 꺼져 있으면 자리 없이 찾기만 한다
                self.last = None
                time.sleep(0.5)

    def joints(self):
        last = self.last
        return last[0] if last and time.monotonic() - last[1] < 0.5 else None

    def eye(self, q) -> tuple:
        fx, fy, cx, cy = self.cam.k
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), None if q is None else joint_path.camera(q, self.links, self.hand, self.tcp)


def paint(img, got, conf: float, K, T, area, rate: float):
    import cv2
    out = img.copy()
    if T is not None:
        (x0, y0), (x1, y1) = area["min"], area["max"]
        p = (np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]], float) - T[:3, 3]) @ T[:3, :3]
        if (p[:, 2] > 0.05).all():
            cv2.polylines(out, [((p @ K.T)[:, :2] / p[:, 2:]).astype(np.int32)], True, (0, 200, 0), 1)
    t, found, at = got or (0.0, [], [])
    n = 0
    if time.monotonic() - t < OLD_S:
        for s, a in zip(found, at):
            if s.conf < conf:
                continue
            n += 1
            cv2.drawContours(out, cv2.findContours(s.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 255, 255), 2)
            text = f"snack {s.conf:.2f}" + ("" if a is None else f"  x {a[0] * 100:.1f} y {a[1] * 100:.1f} cm")
            at_px = (max(4, int(s.box[0]) - 20), max(50, int(s.box[1]) - 10))
            cv2.putText(out, text, at_px, 0, 0.6, (0, 0, 0), 4)
            cv2.putText(out, text, at_px, 0, 0.6, (0, 255, 255), 2)
    head = f"{'found ' + str(n) if n else 'not found'}   {rate:.0f}/s   robot does not move, q = quit"
    cv2.putText(out, head, (12, 26), 0, 0.6, (0, 0, 0), 4)
    cv2.putText(out, head, (12, 26), 0, 0.6, (0, 255, 0) if n == 1 else (0, 0, 255), 2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="vision/models/snack-rfdetr_test")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--seconds", type=float, default=0)
    a = ap.parse_args()
    import eyes
    from act_look import Joints
    from bedside_robot.feeding import path as feed
    from cam import topic_camera
    if not (ROOT / a.model / "info.json").exists():
        raise SystemExit(f"모델이 없어요: {a.model}")
    cam = topic_camera()
    if cam is None:
        raise SystemExit("카메라 토픽이 꺼져 있어요. 다른 터미널에서 CAM_FPS=30 tools/robot/camera_topic.sh를 켜 주세요")
    c, real = feed.settings(ROOT), load_config(config_path(ROOT, "real.yaml"))["arm"]
    hand, home = np.load(config_path(ROOT, "perception.yaml").parent / "flange_to_cam.npy"), np.asarray(c["start_joints"], float)
    print("모델을 켜는 중 ...", flush=True)
    net = eyes.Detr({**eyes.settings()["eyes"], "rfdetr": a.model, "rfdetr_conf": min(a.conf, 0.3)})
    view = View(cam, Joints(real["id"]).read, hand, real["tcp_length"], c["limits"]["links"])
    f = Finder(cam, net, view, lambda q: np.abs(q - home).max() < 0.02)
    end, log, last = time.monotonic() + a.seconds if a.seconds else np.inf, [], None
    try:
        while time.monotonic() < end:
            if a.seconds:
                if f.got and f.got[0] != last:
                    last = f.got[0]
                    log.append([(round(s.conf, 2), None if p is None else (p * 100).round(1).tolist()) for s, p in zip(*f.got[1:])])
                time.sleep(0.01)
                continue
            import cv2
            try:
                img = cam.peek()[0]
                K, T = view.eye(view.joints())
                cv2.imshow("snack live", paint(img, f.got, a.conf, K, T, c["plate"]["area"], f.rate()))
            except RuntimeError as e:
                print(e, flush=True)
            if cv2.waitKey(15) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    if a.seconds:
        print(f"사진 {len(log)}장, 초당 {f.rate():.1f}번, 과자를 하나 찾은 것 {sum(len([x for x in r if x[0] >= a.conf]) == 1 for r in log)}장. 마지막: {log[-1:]} {f.why}")
    f.run = False
    f.th.join(2.0)
    net.close()
    cam.close()
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)                                           # 통신 스레드가 남아 끝날 때 Aborted가 나는 것을 막는다
