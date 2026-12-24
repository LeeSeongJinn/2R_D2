"""이 스크립트는 로봇을 움직이지 않는다. 사람 감시용 고정 카메라의 렌즈와, 로봇에서 본 카메라 자리를 잰다.

  1) python tools/probe/desk_to_robot.py --print logs/gaze/markers.png     마커 그림. 두 장을 100%로 인쇄한다
  2) 한 장은 자르지 말고 판에 평평하게 붙인다. 다른 한 장은 잘라 책상 점에 붙이고 desk_to_robot.py로 책상 자리를 잰다
  3) python tools/probe/fixed_camera.py --camera 2 --lens      안 자른 장을 카메라 앞에서 기울이고 옮겨 가며 비춘다 (화면 구석까지)
  4) python tools/probe/fixed_camera.py --camera 2             책상 마커가 보이게 두고 카메라 자리를 잰다. 팔과 사람은 마커를 가리지 않게
--camera: 번호, 이름 일부("C270"), 주소(http://<카메라 PC>:8770/desk.mjpg)
결과: logs/gaze/fixed_camera.json (bedside_gaze/human_node.py가 읽는다). 사진은 저장하지 않는다.
책상 마커는 계속 붙여 둔다: 감시 중에 카메라가 움직였는지 이것으로 안다. 카메라를 건드리면 4번부터 다시 잰다.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("ros2_ws/src/bedside_core", "ros2_ws/src/bedside_gaze", "tools/probe", "tools/act"):
    sys.path.insert(0, str(ROOT / p))
from bedside_core import desk  # noqa: E402
from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_gaze import people  # noqa: E402
from desk_to_robot import DICT, MARKER_MM, points  # noqa: E402

VIEWS, LENS_ERR = 15, 1.0      # 렌즈: 이만큼의 장면, 다시 그렸을 때의 어긋남(px) 한계
DESK_ERR = 0.010               # 자리: 책상 위에서 마커가 이보다 어긋나면 저장하지 않는다 (m)


def detect(img) -> dict:
    """마커 번호 → 네 모서리 (4, 2). 왼쪽 위부터 시계 방향."""
    par = cv2.aruco.DetectorParameters()
    par.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT), par).detectMarkers(img)
    return {} if ids is None else {int(i): c[0].astype(np.float64) for i, c in zip(ids.ravel(), corners) if 1 <= i <= 9}


def center(c) -> np.ndarray:
    """대각선이 만나는 점 (비스듬히 봐도 마커의 한가운데)."""
    line = lambda a, b: np.cross(np.r_[a, 1], np.r_[b, 1])  # noqa: E731
    m = np.cross(line(c[0], c[2]), line(c[1], c[3]))
    return m[:2] / m[2]


def on_sheet(i: int) -> np.ndarray:
    """인쇄한 장에서 마커 i의 네 모서리 (m). desk_to_robot.sheet와 같은 배치."""
    x, y, s = 12 + 66 * ((i - 1) % 3), 20 + 85 * ((i - 1) // 3), MARKER_MM
    return np.array([[x, y, 0], [x + s, y, 0], [x + s, y + s, 0], [x, y + s, 0]], float) / 1000


def lens(views: list, size) -> tuple:
    """views: 장면마다 {번호: 모서리}. (k, dist, 어긋남 px). 쓸 수 없으면 ValueError."""
    if len(views) < 8:
        raise ValueError(f"장면이 모자랍니다 ({len(views)})")
    obj = [np.concatenate([on_sheet(i) for i in v]).astype(np.float32) for v in views]
    img = [np.concatenate(list(v.values())).astype(np.float32) for v in views]
    err, k, dist, rv, _ = cv2.calibrateCamera(obj, img, size, None, None, flags=cv2.CALIB_FIX_K3)
    tilt = np.degrees([np.arccos(min(1.0, abs(cv2.Rodrigues(r)[0][2, 2]))) for r in rv])
    if (tilt > 15).sum() < 4:
        raise ValueError("종이를 더 기울여 가며 비춰 주세요 (기울인 장면이 모자랍니다)")
    if err > LENS_ERR:
        raise ValueError(f"렌즈 값이 맞지 않습니다 (어긋남 {err:.2f}px). 종이가 휘지 않았는지 보고 다시 재세요")
    return k, dist.ravel(), float(err)


def place(seen: dict, grid, desk_to_robot, k, dist) -> tuple:
    """seen: 번호 → 화면에서의 한가운데. (카메라 → 로봇 4x4, {번호: 책상 위에서 어긋난 거리 m}). 쓸 수 없으면 ValueError."""
    if len(seen) < 5:
        raise ValueError(f"책상 마커가 5개 이상 보여야 합니다 (지금 {sorted(seen)})")
    ids, at = sorted(seen), points(grid)
    obj = np.array([desk_to_robot[:3, :3] @ at[i] + desk_to_robot[:3, 3] for i in ids])
    flat, img = np.array([at[i] for i in ids]), np.array([seen[i] for i in ids], float)
    _, rv, tv, _ = cv2.solvePnPGeneric(flat, img, k, dist, flags=cv2.SOLVEPNP_IPPE)      # 책상 좌표(z=0)에서 푼다
    best = None
    for a, b in zip(rv, tv):
        a, b = cv2.solvePnPRefineLM(flat, img, k, dist, a, b)
        c = np.eye(4)
        c[:3, :3] = cv2.Rodrigues(a)[0].T
        c[:3, 3] = -c[:3, :3] @ b.ravel()
        off = np.linalg.norm(cv2.projectPoints(flat, a, b, k, dist)[0][:, 0] - img, axis=1).max()
        if c[2, 3] > 0.1 and (best is None or off < best[0]):                           # 카메라는 책상 위에 있다
            best = off, desk_to_robot @ c
    if best is None:
        raise ValueError("카메라가 책상 아래에 있는 것으로 나옵니다. 마커 번호와 붙인 자리를 확인하세요")
    t = best[1]
    d = np.c_[cv2.undistortPoints(img[:, None], k, dist)[:, 0], np.ones(len(ids))] @ t[:3, :3].T
    err = {}
    for i, v, o in zip(ids, d, obj):
        p = desk.hit(t[:3, 3], v, o[2])
        err[i] = float(np.linalg.norm(p - o)) if p else np.inf
    if max(err.values()) > DESK_ERR:
        raise ValueError("마커 자리와 맞지 않습니다 (렌즈, 붙인 자리, 카메라 각도 확인): " + ", ".join(f"{i}번 {e * 1000:.0f}mm" for i, e in err.items()))
    return t, err


def main() -> int:
    from bedside_gaze.human_node import source
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--lens", action="store_true", help="렌즈부터 잰다")
    ap.add_argument("--size", type=int, nargs=2, default=[1280, 720])
    a = ap.parse_args()
    out = config_path(ROOT, "common.yaml")
    out = ROOT / load_config(out)["human"]["file"]
    old = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
    cap = cv2.VideoCapture(source(a.camera))
    if not str(a.camera).startswith("http"):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.size[1])
    ok, img = cap.read()
    if not ok:
        raise SystemExit("카메라 영상을 받지 못했습니다")
    size = (img.shape[1], img.shape[0])
    try:
        if a.lens:
            views, last = [], None
            print(f"영상 {size[0]}x{size[1]}. 종이를 비추세요. 자세가 바뀔 때마다 저절로 한 장씩 씁니다")
            while len(views) < VIEWS:
                ok, img = cap.read()
                v = detect(img) if ok else {}
                here = center(v[5]) if 5 in v else None
                shape = None if len(v) < 6 or here is None else np.r_[here, np.linalg.norm(v[5][0] - v[5][1]) * 4, np.linalg.norm(v[5][1] - v[5][2]) * 4]
                if shape is not None and (last is None or np.linalg.norm(shape - last) > 80):
                    views.append(v)
                    last = shape
                    print(f"{len(views)}/{VIEWS}")
                    time.sleep(0.7)
            k, dist, err = lens(views, size)
            new = {"k": k.tolist(), "dist": dist.tolist(), "size": size, "lens_px": round(err, 2)}
            print(f"렌즈: 어긋남 {err:.2f}px, 초점 {k[0, 0]:.0f}px")
            input("이제 책상 마커가 다 보이게 카메라를 고정하고 Enter: ")
        else:
            if "k" not in old:
                raise SystemExit("렌즈를 아직 재지 않았습니다. --lens를 붙여 먼저 재세요")
            if tuple(old["size"]) != size:
                raise SystemExit(f"렌즈를 잰 영상 크기({old['size']})와 지금({size})이 다릅니다")
            new = {n: old[n] for n in ("k", "dist", "size", "lens_px")}
        where = ROOT / "logs/gaze/desk_to_robot.json"
        t = desk.load(where)
        if t is None:
            raise SystemExit("책상 자리를 먼저 재세요: python tools/probe/desk_to_robot.py")
        grid, seen = json.loads(where.read_text(encoding="utf-8"))["grid_cm"], {}
        for _ in range(5):                                                     # 밀린 그림을 버린다
            cap.read()
        for _ in range(20):
            ok, img = cap.read()
            for i, c in (detect(img) if ok else {}).items():
                seen.setdefault(i, []).append(center(c))
        seen = {i: np.median(v, axis=0) for i, v in seen.items() if len(v) >= 10}
        c, err = place(seen, grid, t, np.array(new["k"]), np.array(new["dist"]))
    except ValueError as e:
        print(f"저장하지 않았습니다: {e}")
        return 1
    finally:
        cap.release()
    new.update(camera_to_robot=c.tolist(), markers={i: np.round(v, 2).tolist() for i, v in seen.items()},
               error_mm={i: round(e * 1000, 1) for i, e in err.items()}, at=datetime.now().isoformat(timespec="seconds"))
    people.Lens(new)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(new, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {out}\n카메라 자리 (로봇 기준 m): {np.round(c[:3, 3], 3).tolist()}. 줄자로 재어 비슷한지 확인하세요\n마커마다 어긋남(mm): "
          + ", ".join(f"{i}번 {e * 1000:.1f}" for i, e in err.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
