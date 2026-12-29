"""이 스크립트는 로봇을 움직이지 않는다. 학습용 사진을 자동으로 연속 저장한다.

물건을 옮기고 손을 빼면 저장하고 삑 소리를 낸다. 같은 배치는 다시 찍지 않는다.
  source ros2_ws/src/bedside_robot/handover/tools/robot_env.sh                                       # 로봇 PC, 저장소 루트에서
  python vision/tools/probe/capture_auto.py --list
  python vision/tools/probe/capture_auto.py --scene train_bottle_lying
  python vision/tools/probe/capture_auto.py --scene train_bottle_lying --val   # 검증용. 다른 시간에 찍는다

카메라가 다른 PC에 꽂혀 있을 때 (유선망, 압축 영상):
  source tools/robot/camera_env.sh
  vision/.venv/bin/python vision/tools/probe/capture_auto.py --scene train_mix --source net

키: Space 시작/일시정지, F 같은 배치라도 한 장 더 (빈 책상), U 마지막 한 장 지우기, Q/Esc 종료
"""
import argparse
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from vision.dataset.scene_io import progress, scene_specs, shot_dirs
from vision.settings import ROOT, load_config

COLORS = {"paused": (200, 200, 200), "moving": (0, 165, 255), "settling": (0, 255, 255), "same": (255, 200, 0),
          "saved": (0, 255, 0), "disturbed": (0, 0, 255)}


def auto_specs(cap: dict, val: bool) -> dict:
    scenes = [{**s, "shots": s["val_shots"] if val else s["shots"]} for s in cap["auto"]["scenes"]]
    return scene_specs({**cap, "scenes": scenes})


def main() -> int:
    cap = load_config()["capture"]
    ap = argparse.ArgumentParser(description="학습 사진 자동 연속 촬영 (로봇을 움직이지 않음)")
    ap.add_argument("--scene", choices=[s["id"] for s in cap["auto"]["scenes"]])
    ap.add_argument("--val", action="store_true", help="검증용 세션에 저장")
    ap.add_argument("--list", action="store_true", help="진행 상황")
    ap.add_argument("--session", help="기본: 오늘 날짜_train 또는 _val")
    ap.add_argument("--count", type=int, help="이 장면의 목표 장 수 (기본은 config)")
    ap.add_argument("--source", default=cap["source"], choices=["auto", "ros", "net", "realsense"],
                    help="net: 다른 PC가 유선망으로 보내는 카메라")
    ap.add_argument("--pose", choices=["dsr", "view", "none"],
                    help="view: 관절 값 토픽으로 촬영 자세인지 확인. 기본은 dsr, --source net이면 view")
    ap.add_argument("--posx", help='--pose none일 때 펜던트의 플랜지 자세 "x,y,z,a,b,c"')
    ap.add_argument("--note", default="", help="메모 (조명 등)")
    a = ap.parse_args()
    a.pose = a.pose or ("view" if a.source == "net" else "dsr")
    if a.source == "net" and a.pose == "dsr":
        ap.error("카메라만 받는 PC에서는 두산 서비스를 부르지 않는다 (--pose view 또는 none)")
    root = ROOT / cap["root"]
    specs = auto_specs(cap, a.val)
    session = a.session or f"{date.today():%Y%m%d}_{'val' if a.val else 'train'}"

    if a.list or not a.scene:
        print(f"세션 {session}")
        rows = progress(root, session, specs)
        for sid, have, want, desc in rows:
            print(f" {'✅' if have >= want else '  '} {sid:<24} {have:>3}/{want:<3} {desc}")
        print(f"    합계 {sum(min(h, w) for _, h, w, _ in rows)}/{sum(w for *_, w, _ in rows)}")
        return 0

    import cv2
    from vision.capture.auto import AutoSession, MaskedSource
    from vision.capture.shoot import ShotError, hand_eye
    from vision.capture.sources import DsrPose, SourceError, ViewPose, open_source, parse_posx

    if a.posx and a.pose != "none":
        ap.error("--posx는 --pose none과 같이 쓴다")
    manual = parse_posx(a.posx)
    spec = specs[a.scene]
    want = a.count or int(spec["shots"])
    he = hand_eye((ROOT / cap["hand_eye_file"]).resolve())
    if a.source == "net":
        print(f"네트워크 카메라를 기다리는 중 (최대 {cap['net']['wait_s']:.0f}초)", flush=True)
    try:
        src, notes = open_source(cap, a.source)
    except SourceError as e:
        print(f"❌ 카메라: {e}")
        return 1
    for n in notes:
        print(f"ℹ {n}")
    pose = None
    try:
        h, w = src.read()[0].shape[:2]
        if [w, h] != list(cap["auto"]["size"]):
            raise SourceError(f"영상이 {w}x{h}입니다. 학습 사진은 {cap['auto']['size'][0]}x{cap['auto']['size'][1]}입니다. 카메라가 꽂힌 PC에서 tools/robot/camera_topic.sh로 다시 켜 주세요")
        if a.pose == "dsr":
            pose = DsrPose()
            print(f"로봇 플랜지 자세: {pose.read()['flange_posx']}")
        elif a.pose == "view":
            pose = ViewPose(cap["view"], int(cap["net"]["domain"]))
            print(f"촬영 자세 확인: 관절 {pose.read()['joints_deg']}")
        s = AutoSession(MaskedSource(src, cap["auto"]["keep_px"]), cap, spec, root, session,
                        pose=pose, manual_posx=manual, he=he, note=a.note)
        have = len(shot_dirs(root, session, spec["id"]))
        print(f"{session}/{spec['id']} {have}/{want}: {spec['desc']}\nSpace 시작/일시정지, F 한 장 더, U 지우기, Q 종료")
        while have < want:
            try:
                state, out, warns = s.tick(time.monotonic())
            except ShotError as e:
                print(f"❌ {e}")
                s.trigger.reset()
                continue
            if out:
                have += 1
                print(f"\a✅ {have}/{want} {out}")
                for w in warns:
                    print(f"  ⚠ {w}")
            elif state == "disturbed":
                print("↩ 찍는 사이 움직여서 버림")
            view = s.src.color.copy()
            col = COLORS[state]
            cv2.polylines(view, [np.asarray(cap["auto"]["watch_px"], np.int32)], True, col, 2)
            cv2.putText(view, f"{state.upper()} {have}/{want}  diff {s.trigger.diff:.2%}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
            cv2.putText(view, "[Space] start/pause  [F] force  [U] undo  [Q] quit", (10, 465),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow("auto capture", view)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord(" "):
                s.toggle()
            if k == ord("f"):
                s.trigger.force()
            if k == ord("u"):
                gone = s.undo()
                have -= gone is not None
                print(f"🗑 지움: {gone}" if gone else "이번 실행에서 저장한 사진이 없음")
        cv2.destroyAllWindows()
        print(f"끝: {spec['id']} {have}/{want}")
        return 0
    except (SourceError, ImportError, RuntimeError) as e:
        print(f"❌ 멈춤: {e}\n   로봇 자세를 못 읽는 경우 드라이버를 켜거나 --pose none [--posx ...]으로 실행")
        return 1
    finally:
        src.close()
        if pose is not None:
            pose.close()


if __name__ == "__main__":
    sys.exit(main())
