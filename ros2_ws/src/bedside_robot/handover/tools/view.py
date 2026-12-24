"""카메라 창. 이 스크립트는 로봇을 움직이지 않는다. pick_by_voice.py가 켜져 있는 동안의 영상을 보여 준다.
  python tools/view.py --live # 잡기 프로그램 없이 카메라만. 잡기 프로그램을 켜면 저절로 닫힌다
  python tools/view.py        # 창에서 q를 누르면 창만 닫힌다
초록 네모 안에 물체 전체가 들어와야 한다. 홈 자세가 아닐 때는 네모가 뜻이 없다."""
import os
import signal
import sys
import time

import cv2
import numpy as np
import _common  # noqa: F401  (leash_arm을 찾게 한다)

from leash_arm.hw.view import LIVE, VIEW, SharedCamera


def live() -> int:
    from leash_arm.config import load_config
    from leash_arm.hw.wrist import open_camera
    cfg = load_config()
    cfg["camera"].update(width=cfg["wrist"]["width"], height=cfg["wrist"]["height"])
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    cam = SharedCamera(open_camera(cfg))
    LIVE.write_text(str(os.getpid()))
    try:
        return main()
    finally:
        cam.close()
        LIVE.unlink(missing_ok=True)


def main() -> int:
    name, born, last = "leash camera", time.time(), 0.0
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(name, 848, 480)
    while True:
        try:
            m = VIEW.stat().st_mtime
            if m != last:
                last = m
                im = cv2.imdecode(np.frombuffer(VIEW.read_bytes(), np.uint8), 1)
                if im is not None:
                    h, w = im.shape[:2]
                    cv2.rectangle(im, (12, 12), (w - 13, h - 13), (0, 220, 0), 2)
                    cv2.putText(im, "keep the WHOLE box inside", (20, 38), 0, 0.7, (0, 0, 0), 4)
                    cv2.putText(im, "keep the WHOLE box inside", (20, 38), 0, 0.7, (0, 255, 0), 2)
                    cv2.imshow(name, im)
        except FileNotFoundError:
            pass
        if time.time() - max(last, born) > 20:             # 잡기 프로그램이 꺼짐
            return 0
        if cv2.waitKey(50) & 255 == ord("q") or cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
            return 0


if __name__ == "__main__":
    sys.exit(live() if "--live" in sys.argv else main())
