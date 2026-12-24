"""이 스크립트는 로봇을 움직이지 않는다. 손목 D435i의 RGB-D 장면과 로봇 자세를 읽어 저장한다.

로봇 PC, 팀 환경에서 (vision/.venv 아님 — ROS와 pyrealsense2가 필요):
  source ros2_ws/src/bedside_robot/handover/tools/robot_env.sh
  python vision/tools/probe/capture.py --list
  python vision/tools/probe/capture.py --scene cup_single            # 미리보기: Space/S 저장, Q/Esc 종료
  python vision/tools/probe/capture.py --verify vision/datasets/raw/20261224/cup_single/01

로봇 자세는 드라이버의 읽기 함수로만 얻는다 (--pose dsr). 드라이버가 없으면 --pose none 또는
--posx "x,y,z,a,b,c"(펜던트의 플랜지 값). 로봇은 펜던트나 팀 도구로 사람이 미리 옮겨 둔다.
"""
import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from vision.settings import ROOT, load_config  # noqa: E402
from vision.dataset.scene_io import depth_view, load_capture, progress, scene_specs, table_z  # noqa: E402


def show_progress(root, session, specs):
    rows = progress(root, session, specs)
    print(f"세션 {session}  ({root / session})")
    for sid, have, want, desc in rows:
        mark = "✅" if have >= want else "  "
        print(f" {mark} {sid:<18} {have:>2}/{want:<2} {desc}")
    print(f"    합계 {sum(min(h, w) for _, h, w, _ in rows)}/{sum(w for *_, w, _ in rows)}")


def verify(path: Path) -> int:
    """저장한 장면을 다시 읽어 점군을 만들어 본다."""
    c = load_capture(path)
    cam, q = c.meta["camera"], c.meta["quality"]
    print(f"{path}\n  출처 {cam['source']}, {cam['width']}x{cam['height']}, depth_scale {cam['depth_scale_m']} m")
    print(f"  K fx {c.K[0, 0]:.1f} fy {c.K[1, 1]:.1f} cx {c.K[0, 2]:.1f} cy {c.K[1, 2]:.1f}")
    print(f"  프레임 {q['frames']}, 유효 깊이 {q['valid_depth']:.0%}, 물체 {[o['name'] for o in c.meta['objects']]}")
    p = c.points(step=4)
    if len(p) == 0:
        print("  ❌ 깊이 점이 없음")
        return 1
    print(f"  카메라 좌표 z (mm) 5/50/95%: {np.percentile(p[:, 2], [5, 50, 95]).round(1).tolist()}")
    if c.T_base_cam() is None:
        print("  베이스 좌표 없음 (자세나 hand-eye 없음)")
    else:
        b = c.points(step=4, frame="base")
        print(f"  베이스 좌표 z (mm) 5/50/95%: {np.percentile(b[:, 2], [5, 50, 95]).round(1).tolist()}"
              "  (옆 책상이나 바닥이 보이면 5%는 테이블이 아님)")
        t = load_config()["capture"]["table"]
        z = table_z(b, t["area"])
        if z is None:
            print("  ❌ 작업 구역에 점이 거의 없음 (촬영 자세 확인)")
            return 1
        ok = abs(z - t["expect_z_mm"]) <= t["tol_mm"]
        print(f"  {'✅' if ok else '❌'} 작업 구역 테이블 높이 {z:.1f}mm (기준 {t['expect_z_mm']} ± {t['tol_mm']})"
              + ("" if ok else ". 멈추고 원인부터 찾는다"))
        if not ok:
            return 1
    for w in c.meta.get("warnings", []):
        print(f"  ⚠ {w}")
    return 0


def main() -> int:
    cap = load_config()["capture"]
    specs = scene_specs(cap)
    ap = argparse.ArgumentParser(description="RGB-D 장면 수집 (로봇을 움직이지 않음)")
    ap.add_argument("--scene", choices=list(specs))
    ap.add_argument("--list", action="store_true", help="세션 진행 상황")
    ap.add_argument("--verify", type=Path, help="저장한 장면 폴더 다시 읽기")
    ap.add_argument("--session", default=date.today().strftime("%Y%m%d"))
    ap.add_argument("--source", default=cap["source"], choices=["auto", "ros", "realsense"])
    ap.add_argument("--pose", default="dsr", choices=["dsr", "none"])
    ap.add_argument("--posx", help='--pose none일 때 손으로 적는 플랜지 자세 "x,y,z,a,b,c"')
    ap.add_argument("--note", default="", help="이 장면 메모 (조명, 배치 등)")
    ap.add_argument("--no-preview", action="store_true", help="창 없이 한 장 찍고 끝")
    a = ap.parse_args()
    root = ROOT / cap["root"]

    if a.verify:
        return verify(a.verify)
    if a.list or not a.scene:
        show_progress(root, a.session, specs)
        return 0

    from vision.capture.shoot import ShotError, hand_eye, take_shot
    from vision.capture.sources import DsrPose, SourceError, open_source, parse_posx

    manual = parse_posx(a.posx)
    if manual is not None and a.pose == "dsr":
        ap.error("--posx는 --pose none과 같이 쓴다")
    he = hand_eye((ROOT / cap["hand_eye_file"]).resolve())
    try:
        src, notes = open_source(cap, a.source)
    except SourceError as e:
        print(f"❌ 카메라: {e}")
        return 1
    for n in notes:
        print(f"ℹ {n}")
    pose = None
    try:
        if a.pose == "dsr":
            try:
                pose = DsrPose()
                print(f"로봇 플랜지 자세: {pose.read()['flange_posx']}")
            except (SourceError, ImportError) as e:
                print(f"❌ 로봇 자세를 읽을 수 없음: {e}\n   드라이버를 켜거나 --pose none [--posx ...]으로 실행")
                return 1
        spec = specs[a.scene]
        print(f"카메라 {src.kind}, 장면 {spec['id']} ({spec.get('desc', '')}), 물체 {[o['name'] for o in spec['objects']]}")

        def shoot():
            try:
                out, warns = take_shot(src, cap, spec, root, a.session, pose=pose, manual_posx=manual,
                                       he=he, note=a.note)
            except ShotError as e:
                print(f"❌ {e}")
                return
            print(f"✅ 저장: {out}")
            for w in warns:
                print(f"  ⚠ {w}")
            have = len([d for d in out.parent.iterdir() if (d / "meta.json").is_file()])
            print(f"  {spec['id']} {have}/{spec['shots']}")

        if a.no_preview:
            shoot()
            return 0
        import cv2
        print("Space/S: 저장, Q/Esc: 종료")
        while True:
            color, depth = src.read()
            scale = src.camera()["depth_scale_m"] * 1000.0
            view = np.hstack([color, depth_view(depth.astype(np.float32) * scale)])
            cv2.putText(view, f"{spec['id']}  [Space] save  [Q] quit", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("vision capture", view)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k in (ord(" "), ord("s")):
                shoot()
        cv2.destroyAllWindows()
        return 0
    finally:
        src.close()
        if pose is not None:
            pose.close()


if __name__ == "__main__":
    sys.exit(main())
