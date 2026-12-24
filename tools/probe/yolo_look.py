"""이 스크립트는 로봇을 움직이지 않는다. 병·컵·티슈 갑·충전기를 찾는지 창으로 보여 준다. 팀 RF-DETR을 쓴다.

  ~/leash_venv/bin/python tools/probe/yolo_look.py --photos    저장해 둔 사진으로 (카메라, 로봇 필요 없음). 아무 키나 누르면 다음, q면 끝
  ~/leash_venv/bin/python tools/probe/yolo_look.py             지금 카메라로 (리얼센스만 꽂으면 됨). q면 끝
  --model team 을 붙이면 팀 YOLO로 본다 (비교용)
로봇이 홈 자세일 때의 화면에 맞춰져 있다. 사진은 저장하지 않는다.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/act"), str(ROOT / "tools/probe")]
from eyes import draw, open_eyes, settings  # noqa: E402


def text(found: list, names: dict) -> str:
    return ", ".join(f"{names.get(s.label, s.label)} {s.conf:.2f}" for s in found) or "없음"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", action="store_true")
    ap.add_argument("--model", choices=["rfdetr", "team", "spare"], default="")
    ap.add_argument("--no-window", action="store_true", help="글자로만 보여 준다")
    a = ap.parse_args()
    import cv2
    c = settings()
    files = sorted((ROOT / "vision/datasets/raw").glob("2026*/*/*/color.png")) if a.photos else []
    if a.photos and not files:
        raise SystemExit("저장된 사진이 없습니다 (vision/datasets/raw)")
    print("모델을 켜는 중 ...", flush=True)
    eyes = open_eyes(c["eyes"], a.model)
    print(f"{eyes.name}. 찾을 수 있는 것: {', '.join(c['names'][k] for k in eyes.knows)}")
    title = "object look (robot does not move, q = quit)"
    if files:
        for i, f in enumerate(files):
            img = cv2.imread(str(f))
            found = eyes.find(img)
            print(f"{i + 1}/{len(files)} {f.parent.parent.name}/{f.parent.name}: {text(found, c['names'])}", flush=True)
            if not a.no_window:
                cv2.imshow(title, draw(img, found))
                if cv2.waitKey(0) & 0xFF == ord("q"):
                    break
        return 0
    from act_look import newest, open_any, shut
    try:
        pipe = open_any()
    except RuntimeError as e:
        raise SystemExit(f"카메라를 열지 못했습니다: {e}\n리얼센스가 꽂혀 있는지, 다른 프로그램(realsense, 웹)이 쓰고 있지 않은지 확인하세요\n카메라 토픽(camera_topic.sh)을 켜 두었다면 이 터미널에서 먼저: source ros2_ws/src/bedside_robot/handover/tools/robot_env.sh")
    told = 0.0
    try:
        while True:
            img = newest(pipe)
            t = time.monotonic()
            found = eyes.find(img)
            if t - told > 1.0:
                told = t
                print(f"{text(found, c['names'])}  ({(time.monotonic() - t) * 1000:.0f}ms)", flush=True)
            if not a.no_window:
                cv2.imshow(title, draw(img, found))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    return 0
    except KeyboardInterrupt:
        return 0
    finally:
        shut(pipe)


if __name__ == "__main__":
    sys.exit(main())
