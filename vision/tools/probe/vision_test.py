"""이 스크립트는 로봇을 움직이지 않는다."""

import argparse
import os
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from vision.settings import ROOT, load_config
from vision.detection.detector import analyze, load_model
from vision.preview import draw, save


def main():
    cfg = load_config()["vision_probe"]
    parser = argparse.ArgumentParser(description="물통 2D 후보 또는 컵 마스크 확인")
    parser.add_argument("--target", choices=cfg["classes"], default="bottle")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--image", type=Path, help="입력 사진")
    group.add_argument("--camera", type=int, help="웹캠 번호. S 저장, Q 종료")
    parser.add_argument("--out", type=Path, help="지정하지 않으면 results/대상")
    parser.add_argument("--conf", type=float, default=cfg["confidence"])
    parser.add_argument(
        "--fast", action="store_true", help="회전 재탐색 없이 한 번만 추론"
    )
    args = parser.parse_args()
    if not 0 < args.conf < 1:
        parser.error("--conf must be between 0 and 1")
    if args.out is None:
        args.out = ROOT / cfg["output"] / args.target
    if args.target != "bottle" and args.camera is None and not args.image:
        parser.error("컵 테스트에는 --image 사진경로 또는 --camera 번호를 지정하세요.")
    model = load_model(cfg)

    def observe(image):
        data, mask = analyze(
            model, image, cfg, args.target, conf=args.conf, retry=not args.fast
        )
        return data, mask, draw(image, data, mask, cfg["preview"])

    if args.camera is None:
        path = args.image or ROOT / cfg["sample"]
        image = cv2.imread(str(path))
        if image is None:
            parser.error(f"사진을 열 수 없습니다. {path}")
        save(args.out, *observe(image))
        return

    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        parser.error("웹캠 미리보기는 데스크톱 터미널에서 실행하세요.")
    cap = cv2.VideoCapture(args.camera)
    title = "Vision | S save | Q quit"
    try:
        if not cap.isOpened():
            parser.error("카메라 번호와 장치 권한을 확인하세요.")
        while True:
            ok, image = cap.read()
            if not ok:
                parser.error("카메라 영상을 읽을 수 없습니다.")
            data, mask, view = observe(image)
            cv2.imshow(title, view)
            key = cv2.waitKey(1) & 255
            if (
                key in (27, ord("q"), ord("Q"))
                or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
            ):
                break
            if key in (ord("s"), ord("S")):
                save(args.out, data, mask, view)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
