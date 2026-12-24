"""카메라 점검: FPS, 중앙 깊이, 유효 깊이 비율. --show면 화면 창 (q로 닫기), s로 프레임 저장.
  python tools/check_camera.py [--dry-run] [--show]
"""
import sys

from _common import load, parser

from leash_arm.hw.checks import SyntheticCamera, check_camera
from leash_arm.hw.io import ConsoleIO


def main(argv=None, io=None) -> int:
    ap = parser(__doc__)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args(argv)
    cfg = load(a)
    io = io or ConsoleIO()
    if a.dry_run:
        cam = SyntheticCamera(cfg)
        t = {"now": 0.0}

        def clock():
            t["now"] += 1.0 / cfg["camera"]["fps"]
            return t["now"]
        rep = check_camera(cfg, cam, io, clock=clock)
    else:
        from leash_arm.perception import RealSenseCamera
        cam = RealSenseCamera(cfg)
        show = None
        if a.show:
            import cv2
            import numpy as np

            def show(color, depth):
                vis = cv2.applyColorMap(cv2.convertScaleAbs(depth, alpha=255.0 / 1500), cv2.COLORMAP_JET)
                cv2.imshow("color | depth", np.hstack([color, vis]))
                k = cv2.waitKey(1) & 0xFF
                if k == ord("s"):
                    cv2.imwrite("frame_color.png", color)
                    np.save("frame_depth.npy", depth)
                    print("frame_color.png, frame_depth.npy 저장")
        rep = check_camera(cfg, cam, io, show=show)
        cam.close()
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
