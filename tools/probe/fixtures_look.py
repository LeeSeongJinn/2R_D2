"""이 스크립트는 로봇을 움직이지 않는다. 책상에 늘 있는 멀티탭과 고정대가 기록한 자리에 있는지 손목 카메라의 깊이로 본다. 사진은 저장하지 않는다.

  tools/robot/arm_run.sh tools/probe/fixtures_look.py      (팔이 홈에 있고, 드라이버와 카메라 토픽이 켜져 있을 때)

책상에서 솟은 덩어리마다 가운데, 크기, 방향, 높이를 적고, 기록한 자리(top.yaml adapter plug, tools/integrated/config.yaml fixtures)와 비교할 수 있게 보여 준다.
"""
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools/probe")]
import integrated  # noqa: E402,F401  (tools/act를 찾게)
import record_pick as rp  # noqa: E402
import spot as sp  # noqa: E402
from bedside_core.safety import body  # noqa: E402
from integrated.table import fixtures  # noqa: E402
from act_look import Joints  # noqa: E402

CELL, RISE, MOST = 0.004, 0.020, 0.40          # 바둑판 한 칸, 책상에서 이보다 높은 것만, 이보다 높은 점은 안 본다 (m)


def lumps(p: np.ndarray, table: float) -> list:
    """점들 (N, 3) → 솟은 덩어리 [(x, y, 긴 쪽 절반, 짧은 쪽 절반, 긴 쪽 각도, 윗면 높이, 점 수)], 큰 것부터."""
    p = p[(p[:, 2] > table + RISE) & (p[:, 2] < table + MOST) & (p[:, 0] > 0.15) & (p[:, 0] < 0.80) & (np.abs(p[:, 1]) < 0.45)]
    ij = np.round((p[:, :2] - [0.15, -0.45]) / CELL).astype(int)
    grid = np.zeros((170, 230), np.uint8)
    grid[ij[:, 0], ij[:, 1]] = 1
    n, lab = cv2.connectedComponents(cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
    out = []
    for i in range(1, n):
        q = p[lab[ij[:, 0], ij[:, 1]] == i]
        if len(q) < 150:
            continue
        (x, y), (w, h), turn = cv2.minAreaRect((q[:, :2] * 1000).astype(np.float32))
        w, h, turn = (w, h, turn) if w >= h else (h, w, turn + 90)
        out.append((x / 1000, y / 1000, w / 2000, h / 2000, math.radians((turn + 90) % 180 - 90), float(np.percentile(q[:, 2], 98)), len(q)))
    return sorted(out, key=lambda o: -o[6])


def main() -> int:
    real, act = (rp.load_config(rp.config_path(ROOT, f)) for f in ("real.yaml", "act.yaml"))
    q, cam = Joints(real["arm"]["id"]).read(), rp.rt.topic_camera()
    try:
        if np.abs(q - act["start_joints"]).max() > act["loop"]["start_tol"]:
            print("⚠ 홈 자세가 아닙니다. 멀리서나 비스듬히 재면 틀릴 수 있습니다")
        vis = ROOT / "vision/config"
        hand = np.load((vis.parent / rp.load_config(vis / "config.yaml")["capture"]["hand_eye_file"]).resolve())
        deep, last = [], 0.0
        while len(deep) < 15:
            _, mm, t = cam.read()
            if t > last:
                deep, last = [*deep, mm], t
            else:
                rp.time.sleep(0.01)
        d, k = sp.middle(deep) * 0.001, cam.depth()[1]
        p = sp._points(d, d > 0, k, sp.camera_pose(q, act["limits"]["links"], hand, real["arm"]["tcp_length"]))
    finally:
        cam.close()
    near = p[(p[:, 0] > 0.3) & (p[:, 0] < 0.6) & (np.abs(p[:, 1]) < 0.25) & (np.abs(p[:, 2]) < 0.03)]
    table = float(np.median(near[:, 2]))
    print(f"책상 높이 {table * 1000:.1f}mm")
    for x, y, a, b, yaw, top, n in lumps(p, table):
        print(f"  앞 {x * 1000:4.0f} 왼쪽 {y * 1000:4.0f}mm  크기 {a * 2000:3.0f} x {b * 2000:3.0f}mm  긴 쪽 {math.degrees(yaw):4.0f}도  윗면 {top * 1000:4.0f}mm  점 {n}")
    g = rp.load_config(rp.config_path(ROOT, "top.yaml"))["things"]["adapter"]["plug"]
    print("기록:", *(f"{k} {g[k]}" for k in ("strip", "holder", "socket")), sep="\n  ")
    print("통합 프로그램이 아는 것 (config.yaml fixtures):")
    up = p[(p[:, 2] > table + 0.03) & (p[:, 2] < table + 0.12)]            # 옆의 손으로 셀 만한 높이
    for o in fixtures():
        far = body.distance(up, o)
        for other in fixtures():
            if other != o:
                far = np.where(body.distance(up, other) <= 0.015, np.inf, far)          # 서로 옆에 있다. 다른 하나의 점은 세지 않는다
        print(f"  {o.name}: 그 자리에서 솟은 점 {int((far <= 0.015).sum())}개, 둘레 1.5~4cm에 남는 점 {int(((far > 0.015) & (far < 0.04)).sum())}개 (150개를 넘으면 자리가 어긋났거나 옆에 다른 것이 있다)")
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
