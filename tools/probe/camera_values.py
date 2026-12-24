"""리얼센스 창: 컬러와 깊이를 보여 주고, 마우스로 가리킨 곳의 거리와 좌표를 잰다. 이 스크립트는 로봇을 움직이지 않는다. 영상은 저장하지 않는다.
  ~/leash_venv/bin/python tools/probe/camera_values.py        창에서 q를 누르거나 X로 닫으면 끝난다
  ~/leash_venv/bin/python tools/probe/camera_values.py --share          같은 유선망(192.168.1.x)의 다른 PC에서도 보고 값을 받는다 (camera_share.py)
좌표는 카메라 기준이다 (X 오른쪽, Y 아래, Z 앞, mm). 카메라는 한 프로그램만 쓸 수 있으니 로봇 시험 전에 닫는다.
"""
import argparse
import signal
import sys
import time
from pathlib import Path

import cv2
import numpy as np

W, H, FAR = 848, 480, 1.5         # 깊이 색은 0~1.5m
NAME = "RealSense (q: close)"


def measure(depth, k, at, r: int = 3):
    """가리킨 곳 둘레 (2r+1)칸 중 잰 값들의 가운데로 카메라 기준 좌표(mm). 잰 값이 없으면 None. k: fx, fy, cx, cy"""
    x, y = at
    d = depth[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1]
    d = d[d > 0]
    if not d.size:
        return None
    z = float(np.median(d))
    return np.array([(x - k[2]) / k[0] * z, (y - k[3]) / k[1] * z, z]) * 1000


def heatmap(depth):
    heat = cv2.applyColorMap(255 - cv2.convertScaleAbs(np.clip(depth / FAR, 0, 1), alpha=255), cv2.COLORMAP_JET)
    heat[depth <= 0] = 0
    return heat


def draw(color, depth, heat, k, at, fps):
    p = measure(depth, k, at)
    out = [color.copy(), heat.copy()]
    for im in out:
        cv2.drawMarker(im, at, (255, 255, 255), cv2.MARKER_CROSS, 24, 2)
    bar = np.zeros((56, W * 2, 3), np.uint8)
    left = "distance: no value here" if p is None else f"distance {np.linalg.norm(p):.0f} mm   X {p[0]:+.0f}  Y {p[1]:+.0f}  Z {p[2]:.0f} mm"
    cv2.putText(bar, left, (14, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(bar, f"{fps:.0f} fps   depth {np.mean(depth > 0) * 100:.0f}%", (W * 2 - 330, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2, cv2.LINE_AA)
    return np.vstack([np.hstack(out), bar]), p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--share", nargs="?", const="", help="다른 PC에 보낸다. 주소를 안 주면 유선망 주소")
    ap.add_argument("--port", type=int, default=8771)
    a = ap.parse_args()
    import pyrealsense2 as rs
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    pipe, conf = rs.pipeline(), rs.config()
    conf.enable_stream(rs.stream.color, W, H, rs.format.bgr8, 30)
    conf.enable_stream(rs.stream.depth, W, H, rs.format.z16, 30)
    prof = pipe.start(conf)
    at = [W // 2, H // 2]
    try:
        scale = prof.get_device().first_depth_sensor().get_depth_scale()
        i = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        k, align = (i.fx, i.fy, i.ppx, i.ppy), rs.align(rs.stream.color)
        latest = None
        if a.share is not None:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from camera_share import Latest, share, token, wired
            latest, host = Latest(k), a.share or wired()
            share(latest, host, a.port, token(), measure)
            print(f"다른 PC로 보내는 중: http://{host}:{a.port}/?token=<.env의 CAM_TOKEN>  영상은 저장하지 않습니다", flush=True)
        cv2.namedWindow(NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
        cv2.resizeWindow(NAME, W * 2 * 3 // 4, (H + 56) * 3 // 4)
        cv2.setMouseCallback(NAME, lambda e, x, y, *_: at.__setitem__(slice(None), [min(x % W, W - 1), min(y, H - 1)]))
        n, t0, fps, said = 0, time.monotonic(), 0.0, 0.0
        while True:
            f = align.process(pipe.wait_for_frames(5000))
            color, depth = np.asanyarray(f.get_color_frame().get_data()), np.asanyarray(f.get_depth_frame().get_data()) * scale
            n += 1
            now = time.monotonic()
            if now - t0 >= 1:
                n, t0, fps = 0, now, n / (now - t0)
            heat = heatmap(depth)
            if latest:
                latest.put(color, depth, heat)
            im, p = draw(color, depth, heat, k, tuple(at), fps)
            cv2.imshow(NAME, im)
            if now - said >= 1:
                said = now
                print(f"{time.strftime('%H:%M:%S')} 화면 ({at[0]}, {at[1]}): " + ("값 없음" if p is None else f"거리 {np.linalg.norm(p):.0f}mm, X {p[0]:+.0f} Y {p[1]:+.0f} Z {p[2]:.0f}") + f", {fps:.0f}fps, 깊이 {np.mean(depth > 0) * 100:.0f}%", flush=True)
            if cv2.waitKey(1) & 0xFF == ord("q") or cv2.getWindowProperty(NAME, cv2.WND_PROP_VISIBLE) < 1:
                return 0
    finally:
        pipe.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
