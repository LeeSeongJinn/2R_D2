"""이 스크립트는 로봇을 움직이지 않는다. 손목 D435의 깊이로 접시와 그 위에 세운 과자를 찾아 보여 주기만 한다 (먹여주기, bedside_perception/snack.py).

  python tools/probe/snack_look.py --robot          로봇 드라이버가 켜져 있을 때 (관절값 토픽만 받는다). 팔은 사람이 펜던트로 홈에 둔다
  python tools/probe/snack_look.py --robot --show   카메라 창에 과자를 둘 수 있는 구역(초록)과 찾은 자리를 그린다 (창에서 q로 끝)
  --save DIR   깊이 그림(.npy)과 그때의 카메라 자세를 저장한다 (과자 찾기 기준값을 맞출 때. 사람 얼굴이 안 찍히게 접시만 보이도록 둔다)
venvs/human/bin/python으로 실행한다. 카메라 토픽이 켜져 있으면 그것을 받고, 아니면 USB 카메라를 직접 연다.
로봇 기준 과자 자리가 필요해서 --robot 없이는 카메라 기준으로 찾을 수 없다. 끝내기: Ctrl+C
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("ros2_ws/src/bedside_core", "ros2_ws/src/bedside_perception", "ros2_ws/src/bedside_robot", "tools/act", "tools/probe", ""):
    sys.path.insert(0, str(ROOT / p))
from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402
from bedside_perception import snack  # noqa: E402
from mouth_look import open_camera  # noqa: E402

STILL = 0.001        # 사진을 받는 동안 관절이 이보다 돌면 움직이는 중 [rad]


def draw_area(img, K, T, area, table, base=None) -> None:
    """과자 가운데를 둘 수 있는 구역(feeding.yaml plate.area)을 테이블 면에 초록으로. base: 찾은 과자의 바닥 자리 (흰 십자). 이 점이 초록 안이어야 한다."""
    (x0, y0), (x1, y1) = area["min"], area["max"]
    def px(points):
        p = (np.array([[x, y, table] for x, y in points]) - T[:3, 3]) @ T[:3, :3]
        return ((p @ K.T)[:, :2] / p[:, 2:3]).round().astype(np.int32) if (p[:, 2] > 0.05).all() else None
    box = px([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    if box is None:
        return
    fill = img.copy()
    cv2.fillPoly(fill, [box], (0, 200, 0))
    cv2.addWeighted(fill, 0.25, img, 0.75, 0, img)
    cv2.polylines(img, [box], True, (0, 255, 0), 2)
    for (x, y), at in zip([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], box):
        cv2.putText(img, f"{x * 100:.0f},{y * 100:.0f}", (int(at[0]) + 4, int(at[1]) - 4), 0, 0.45, (0, 255, 0), 1)
    at = None if base is None else px([base])
    if at is not None:
        cv2.drawMarker(img, (int(at[0][0]), int(at[0][1])), (255, 255, 255), cv2.MARKER_CROSS, 16, 2)


def window(img, K, T, plate, got, area=None, table=0.0) -> None:
    """창 글꼴에 한글이 없어 영어로 쓴다."""
    img, color = img.copy(), (0, 200, 0) if isinstance(got, snack.Snack) else (0, 0, 255)
    if area is not None:
        draw_area(img, K, T, area, table, (got.x, got.y) if isinstance(got, snack.Snack) else None)
    rim = None if plate is None else (snack._rim(plate, 48) - T[:3, 3]) @ T[:3, :3]
    if rim is not None and (rim[:, 2] > 0).all():
        uv = (rim @ K.T)[:, :2] / rim[:, 2:3]
        cv2.polylines(img, [uv.astype(np.int32)], True, (200, 200, 0), 1)
    if isinstance(got, snack.Snack):
        p = (np.array([got.x, got.y, got.top]) - T[:3, 3]) @ T[:3, :3]
        u, v = (K @ (p / p[2]))[:2]
        cv2.circle(img, (int(u), int(v)), 5, color, -1)
        text = f"x {got.x * 1000:.0f} y {got.y * 1000:.0f} mm  yaw {got.yaw:.0f}  top {got.top * 1000:.0f} mm  {got.long * 1000:.0f}x{got.short * 1000:.0f} mm"
    else:
        text = "not found"
    cv2.putText(img, text, (12, 28), 0, 0.6, color, 2)
    cv2.imshow("snack (robot does not move)", img)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        raise KeyboardInterrupt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", action="store_true")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--save", type=Path, help="깊이 그림과 카메라 자세를 저장할 폴더")
    ap.add_argument("--count", type=int, default=0, help="이만큼만 찾고 끝낸다")
    a = ap.parse_args()
    if not a.robot:
        raise SystemExit("로봇 기준 자리가 필요해요. 로봇 드라이버를 켜고 --robot으로 실행해 주세요 (팔은 움직이지 않아요)")
    from act_look import Joints
    from bedside_robot.feeding import path as feed
    c = load_config(config_path(ROOT, "perception.yaml"))["snack"]
    fc = feed.settings(ROOT)
    plate, sn = fc["plate"], fc["snack"]
    real, links = load_config(config_path(ROOT, "real.yaml"))["arm"], fc["limits"]["links"]
    hand = np.load(config_path(ROOT, "perception.yaml").parent / "flange_to_cam.npy")
    joints = Joints(real["id"]).read
    try:
        close, grab = open_camera()
    except RuntimeError as e:                    # SourceError도 RuntimeError
        raise SystemExit(f"카메라를 열지 못했습니다: {e}") from e
    if a.save:
        a.save.mkdir(parents=True, exist_ok=True)
    home = np.asarray(fc["start_joints"])

    def shot():
        before = joints()
        img, depth, K = grab()
        now = joints()
        got = None
        try:
            if np.abs(now - before).max() > STILL:
                raise snack.NotSeen("팔이 움직이는 중이라 찾지 않아요")
            T = joint_path.camera(now, links, hand, real["tcp_length"])
            if a.save:
                stamp = time.strftime("%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
                np.savez_compressed(a.save / f"snack_{stamp}.npz", depth=depth.astype(np.float32), K=K, T=T, joints=now)
            got = snack.look(depth, K, T, plate, sn, c)
            return got
        except snack.NotSeen as e:
            got = e
            raise
        finally:
            if a.show:
                seen = isinstance(got, snack.Snack)
                window(img, K, T if "T" in locals() else np.eye(4), got.plate.as_dict() if seen else None, got,
                       plate["area"] if "T" in locals() else None, got.plate.table if seen else plate["top"] - plate["height"])

    print(f"접시 찾는 구역 {plate['area']}, 반지름 {plate['radius'] * 100:.0f}cm, 높이 {plate['height'] * 100:.1f}cm, 과자 길이 {sn['length'] * 100:.1f}cm (feeding.yaml)", flush=True)
    n = 0
    try:
        while not a.count or n < a.count:
            n, start = n + 1, time.monotonic()
            if np.abs(joints() - home).max() > fc["loop"]["start_tol"]:
                print(f"{n}: 팔이 홈 자세가 아니에요. 먹여주기는 홈에서 찾아요 (찾기는 해 봐요)", flush=True)
            try:
                s = snack.find(shot, c)
            except snack.NotSeen as e:
                print(f"{n}: 못 찾음 - {e}", flush=True)
                continue
            d = np.hypot(s.x - s.plate.x, s.y - s.plate.y)
            print(f"{n}: 접시 x {s.plate.x * 100:.1f} y {s.plate.y * 100:.1f} 반지름 {s.plate.radius * 100:.1f} 윗면 {s.plate.top * 100:.1f}cm (테이블 {s.plate.table * 100:.1f}) | 과자 x {s.x * 100:.1f}  y {s.y * 100:.1f} cm | 방향 {s.yaw:.0f}도 | 꼭대기 {s.top * 100:.1f}cm | {s.long * 100:.1f}×{s.short * 100:.1f}cm"
                  f" | 접시 가운데에서 {d * 100:.1f}cm{' (멀어서 거부됨)' if d > sn['near'] else ''} | {time.monotonic() - start:.1f}초", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
