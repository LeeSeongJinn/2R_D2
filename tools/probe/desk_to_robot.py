"""이 스크립트는 로봇을 움직이지 않는다. 시선용 책상 점에 붙인 ArUco 마커를 손목 카메라로 보고, 책상 좌표를 로봇 좌표로 바꾸는 값을 잰다.

  python tools/probe/desk_to_robot.py --print logs/gaze/markers.png    마커 9장 그림. 100%로 인쇄해 흰 테두리를 남기고 자른다
  (로봇 드라이버와 카메라 토픽을 켠 뒤)
  python tools/probe/desk_to_robot.py                                  마커 번호 = 책상 점 번호(1~9). 마커 한가운데를 점에 맞춰 납작하게 붙인다
  python tools/probe/desk_to_robot.py --grid 45 45                     1번과 3번, 1번과 7번 사이 거리(cm). gaze_real.py --setup과 같은 값
마커가 한 화면에 4개보다 적게 보이면 펜던트로 팔을 옮겨 가며 여러 자세에서 찍는다. 사진은 저장하지 않는다.
결과: logs/gaze/desk_to_robot.json (gaze 노드가 읽는다). 책상이나 로봇을 옮기면 다시 잰다.
"""
import argparse
import json
import struct
import sys
import zlib
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("bedside_core", "bedside_robot", "bedside_vla"):
    sys.path.insert(0, str(ROOT / "ros2_ws/src" / p))
sys.path[:0] = [str(ROOT / "tools/act"), str(ROOT / "tools/probe")]
from bedside_core import desk  # noqa: E402
from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402

OUT, DICT = ROOT / "logs/gaze/desk_to_robot.json", cv2.aruco.DICT_4X4_50
DPI, MARKER_MM = 300, 50


def points(grid) -> dict:
    """점 번호 → 책상 좌표 (m). gaze_real.py Table과 같은 순서."""
    w, d = (g / 100 for g in grid)
    return {i + 1: (x, y, 0.0) for i, (x, y) in enumerate((x, y) for y in (d, d / 2, 0) for x in (0, w / 2, w))}


def sheet() -> np.ndarray:
    """A4 한 장에 마커 9개."""
    px = lambda mm: round(mm / 25.4 * DPI)  # noqa: E731
    page, side = np.full((px(297), px(210)), 255, np.uint8), px(MARKER_MM)
    for i in range(9):
        x, y = px(12 + 66 * (i % 3)), px(20 + 85 * (i // 3))
        page[y:y + side, x:x + side] = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(DICT), i + 1, side)
        cv2.putText(page, str(i + 1), (x + side // 2 - 20, y + side + px(9)), cv2.FONT_HERSHEY_SIMPLEX, 2, 120, 4)
    return page


def png(img) -> bytes:
    """인쇄 크기(DPI)를 적은 PNG."""
    data, per_m = cv2.imencode(".png", img)[1].tobytes(), round(DPI / 0.0254)
    body = b"pHYs" + struct.pack(">IIB", per_m, per_m, 1)
    return data[:33] + struct.pack(">I", 9) + body + struct.pack(">I", zlib.crc32(body)) + data[33:]


def see(bgr, depth_m, k, camera) -> dict:
    """마커 번호 → 한가운데의 로봇 좌표 (m). 마커 안의 깊이에 평면을 맞춰 한가운데 깊이를 구한다."""
    par = cv2.aruco.DetectorParameters()
    par.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT), par).detectMarkers(bgr)
    out, (fx, fy, cx, cy) = {}, k
    for c, i in zip(corners, [] if ids is None else ids.ravel()):
        c = c[0].astype(np.float64)
        a = np.cross(np.r_[c[0], 1], np.r_[c[2], 1])           # 대각선이 만나는 점이 한가운데 (비스듬히 보면 네 모서리 평균과 다르다)
        m = np.cross(a, np.cross(np.r_[c[1], 1], np.r_[c[3], 1]))
        u, v = m[:2] / m[2]
        mask = cv2.fillConvexPoly(np.zeros(depth_m.shape, np.uint8), np.round(c).astype(np.int32), 1)
        y, x = np.nonzero(mask & (depth_m > 0))
        if len(x) < 50 or int(i) not in range(1, 10):
            continue
        z = depth_m[y, x]
        use = np.abs(z - np.median(z)) < 0.05
        A = np.c_[x[use] - u, y[use] - v, np.ones(use.sum())]
        inv = np.linalg.lstsq(A, 1 / z[use], rcond=None)[0]    # 평면은 1/깊이가 화면에서 곧다
        d = 1 / inv[2]
        out[int(i)] = (camera @ [(u - cx) / fx * d, (v - cy) / fy * d, d, 1.0])[:3]
    return out


def solve(seen: dict, grid, max_err: float, least: int = 4) -> tuple:
    """seen: 번호 → 잰 자리들. (변환, {번호: 어긋남 m}). 쓸 수 없으면 ValueError."""
    if len(seen) < least:
        raise ValueError(f"마커가 {least}개 이상 보여야 합니다 (지금 {sorted(seen)})")
    at, ids = points(grid), sorted(seen)
    t, err = desk.fit([at[i] for i in ids], [np.median(seen[i], axis=0) for i in ids])
    if err.max() > max_err:
        raise ValueError("마커 자리가 점 간격과 맞지 않습니다 (붙인 자리, 번호, --grid 확인): "
                         + ", ".join(f"{i}번 {e * 1000:.0f}mm" for i, e in zip(ids, err)))
    if t[2, 2] < 0.99:
        raise ValueError("책상이 로봇 바닥과 나란하지 않게 나왔습니다. 깊이나 마커를 확인하세요")
    return t, dict(zip(ids, err.tolist()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--print", metavar="PNG", dest="sheet")
    ap.add_argument("--grid", type=float, nargs=2, default=[45, 45])
    a = ap.parse_args()
    if a.sheet:
        Path(a.sheet).parent.mkdir(parents=True, exist_ok=True)
        Path(a.sheet).write_bytes(png(sheet()))
        print(f"{a.sheet}: 인쇄한 뒤 검은 네모 한 변이 {MARKER_MM}mm인지 자로 재 보세요 (달라도 되지만 9개가 같아야 합니다)")
        return 0
    from act_look import Joints
    from cam import topic_camera
    links = load_config(config_path(ROOT, "act.yaml"))["limits"]["links"]
    arm = load_config(config_path(ROOT, "real.yaml"))["arm"]
    max_err = load_config(config_path(ROOT, "common.yaml"))["gaze_ray"]["desk_max_err"]
    hand = np.load(config_path(ROOT, "perception.yaml").parent / "flange_to_cam.npy")
    cam = topic_camera()
    if cam is None:
        raise SystemExit("카메라 토픽이 없습니다. 다른 터미널에서 먼저: tools/robot/camera_topic.sh")
    joints, seen = Joints(arm["id"]), {}
    try:
        while True:
            if input("팔이 멈춰 있으면 Enter (다 찍었으면 q): ").strip() == "q":
                break
            before = joints.read()
            shots = [cam.read() for _ in range(10)]
            q = joints.read()
            if np.abs(q - before).max() > 0.001:
                print("찍는 동안 팔이 움직였습니다. 다시 찍어 주세요")
                continue
            got = see(shots[-1][0], np.median([np.where(s[1] > 0, s[1], np.nan) for s in shots[-5:]], axis=0) / 1000.0, cam.depth()[1],
                      joint_path.camera(q, links, hand, arm["tcp_length"]))
            for i, p in got.items():
                seen.setdefault(i, []).append(p)
            print(f"이번에 보인 마커 {sorted(got)}, 지금까지 {sorted(seen)}")
    finally:
        cam.close()
    try:
        t, err = solve(seen, a.grid, max_err)
    except ValueError as e:
        print(f"저장하지 않았습니다: {e}")
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"desk_to_robot": t.tolist(), "grid_cm": a.grid, "error_mm": {i: round(e * 1000, 1) for i, e in err.items()},
                               "at": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {OUT}\n마커마다 어긋남(mm): " + ", ".join(f"{i}번 {e * 1000:.1f}" for i, e in err.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
