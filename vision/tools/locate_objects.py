"""저장한 사진에서 물건의 3D 위치를 잰다. 로봇과 카메라에 연결하지 않는다.

  cd vision
  P="env -u PYTHONPATH ../venvs/detect/bin/python"
  $P tools/locate_objects.py --session 20261224_val --model models/objects-rfdetr_v1     # 검출부터 위치까지
  env -u PYTHONPATH .venv/bin/python tools/locate_objects.py --session 20261224_val      # 검출 대신 고친 라벨로 (모델 불필요)

계산은 ros2_ws/src/bedside_perception의 objects.py, 기준값은 그 config/perception.yaml. 여기는 돌리고 그리기만 한다.
결과: runs/locate/<세션>_<모델 또는 labels>/ (사진에 다시 그린 윤곽, result.json). 좌표는 로봇 베이스 기준 m
"""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "ros2_ws/src/bedside_perception"), str(REPO / "vision/tools")]
from bedside_perception import objects as O
from bedside_perception.locate import NotGraspable

from vision.capture.auto import FILL, poly_mask
from vision.dataset import export as X
from vision.dataset.prelabel import CLASSES
from vision.dataset.scene_io import iter_captures
from vision.settings import ROOT, load_config

COLORS = {"cup": (0, 255, 255), "bottle": (0, 0, 255), "tissue_box": (0, 200, 0), "charger": (255, 0, 255)}


def detector(model: Path, device: str):
    from train_detect import predictor
    info = json.loads((model / "info.json").read_text(encoding="utf-8"))
    run, ds = predictor(info["kind"], model / info["weights"], info, device), info["dataset"]

    def dets(cap):
        img = cap.color.copy()
        img[poly_mask(img.shape, ds["keep_px"]) == 0] = FILL        # 학습 때와 같게 가린다
        return [(ds["classes"][c], s, m) for c, s, m in run(img)]
    return dets


def from_labels(folder: Path):
    def dets(cap):
        f = folder / f"{cap.path.parent.name}_{cap.path.name}.json"
        if not f.exists():
            return None
        return [(CLASSES[c], 1.0, m) for c, m in X.masks(X.instances(X.read(f), CLASSES), cap.depth_raw.shape)]
    return dets


def draw(img, found, K, T):
    for f in found:
        top, low = (np.int32(np.round(p)) for p in O.outline(f, K, T))
        cv2.polylines(img, [low], True, COLORS[f.label], 1, cv2.LINE_AA)
        cv2.polylines(img, [top], True, COLORS[f.label], 2, cv2.LINE_AA)
        x, y = top.min(0)
        cv2.putText(img, f"{f.x * 1000:.0f},{f.y * 1000:.0f}  {f.length * 1000:.0f}x{f.width * 1000:.0f}x{f.height * 1000:.0f}",
                    (int(x), int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLORS[f.label], 1, cv2.LINE_AA)
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--model", type=Path, help="MLflow에서 받은 모델 폴더. 없으면 고친 라벨을 쓴다")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    conf = load_config()
    cfg = yaml.safe_load((REPO / "ros2_ws/src/bedside_perception/config/perception.yaml").read_text(encoding="utf-8"))["objects"]
    dets = detector(a.model, a.device) if a.model else from_labels(ROOT / conf["label"]["output"] / a.session)
    out = ROOT / "runs/locate" / f"{a.session}_{a.model.name if a.model else 'labels'}"
    out.mkdir(parents=True, exist_ok=True)
    result = {}
    for cap in iter_captures(ROOT / conf["capture"]["root"], a.session):
        name = f"{cap.path.parent.name}_{cap.path.name}"
        ds = dets(cap)
        if ds is None:
            continue                    # 라벨에서 뺀 사진
        T = cap.T_base_cam()
        T[:3, 3] /= 1000
        try:
            found, skipped = O.locate(ds, cap.depth_mm / 1000, cap.K, T, cfg)
        except NotGraspable as why:
            found, skipped = [], [("table", 1.0, str(why))]
        result[name] = {"found": [asdict(f) for f in found], "skipped": skipped}
        cv2.imwrite(str(out / f"{name}.jpg"), draw(cap.color.copy(), found, cap.K, T))
        for label, s, why in skipped:
            print(f"{name}: {label} {s:.2f} 못 잼 - {why}")
    if not result:
        print("사진이 없음")
        return 1
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    n = [f["label"] for r in result.values() for f in r["found"]]
    print(f"사진 {len(result)}장, 잰 물건 " + ", ".join(f"{k} {n.count(k)}" for k in CLASSES)
          + f", 못 잼 {sum(len(r['skipped']) for r in result.values())}\n그림: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
