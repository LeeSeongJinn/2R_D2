"""이 스크립트는 로봇을 움직이지 않는다."""

import csv
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from vision.settings import ROOT, load_config
from vision.detection.detector import analyze, load_model
from vision.preview import draw


def run():
    cfg = load_config()["vision_probe"]
    model = load_model(cfg)
    image = cv2.imread(str(ROOT / cfg["sample"]))
    h, w = image.shape[:2]
    out = ROOT / cfg["output"] / "rotation"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    reference = None
    for a in cfg["check"]["angles_ccw"]:
        rot = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), a, 1.0)
        frame = cv2.warpAffine(image, rot, (w, h), borderMode=cv2.BORDER_REPLICATE)
        data, mask = analyze(model, frame, cfg)
        ok = data["status"] == "candidate_2d"
        if a == 0 and ok:
            reference = data["body_axis_deg"]
        err = (
            abs((data["body_axis_deg"] - reference + a + 90) % 180 - 90)
            if ok and reference is not None
            else None
        )
        row = dict(
            input_ccw_deg=a,
            direct_detection=data["attempts"] == 1 and data["count"] == 1,
            status=data["status"],
            attempts=data["attempts"],
            confidence=data.get("confidence"),
            body_deg=data.get("body_axis_deg"),
            close_deg=data.get("closing_axis_deg"),
            consistency_error_deg=round(err, 3) if err is not None else None,
            inference_ms=data["inference_ms"],
        )
        rows.append(row)
        print(row)
        cv2.imwrite(str(out / f"{a:03d}.jpg"), draw(frame, data, mask, cfg["preview"]))
    with (out / "scores.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if not all(
        r["consistency_error_deg"] is not None
        and r["consistency_error_deg"] < cfg["check"]["tolerance_deg"]
        for r in rows
    ):
        raise SystemExit("Check failed. Inspect results/rotation.")


if __name__ == "__main__":
    run()
