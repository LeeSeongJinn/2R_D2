"""이 스크립트는 로봇을 움직이지 않는다. 저장한 RGB-D 장면으로 사전학습 검출기를 비교한다.

  cd vision && unset PYTHONPATH && source .venv/bin/activate
  python tools/probe/compare_detectors.py                  # 모든 모델 × 프롬프트
  python tools/probe/compare_detectors.py --runs yoloe-11m-seg/plain
  python tools/probe/compare_detectors.py --from-cache     # 추론 없이 저장한 검출로 지표만 다시

결과: results/detect_eval/<세션>/  detections/<run>.json, metrics.csv, summary.md, sheets/<run>.jpg
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from vision.settings import ROOT, load_config  # noqa: E402
from vision.dataset.scene_io import iter_captures, table_z  # noqa: E402
from vision.eval.detect_eval import best_conf, in_area, inner_box_mask, locate, summarize  # noqa: E402

COLORS = {"cup": (40, 40, 230), "bottle": (230, 200, 40), "tissue_box": (200, 60, 220)}
CLASSES = ["cup", "bottle", "tissue_box"]


def run_list(ev: dict) -> list:
    out = []
    for m in ev["models"]:
        if m["kind"] == "coco":
            out.append((m["name"], m, None, None))
        else:
            out += [(f"{m['name']}/{p}", m, p, ev["prompts"][p]) for p in ev["prompts"]]
    return out


def scenes(cfg: dict) -> list:
    cap, ev = cfg["capture"], cfg["detect_eval"]
    out = []
    for c in iter_captures(ROOT / cap["root"], ev["session"]):
        T = c.T_base_cam()
        if T is None:
            raise SystemExit(f"{c.path}: 자세나 hand-eye가 없어 작업 구역을 판정할 수 없음")
        z = table_z(c.points(step=4, frame="base"), cap["table"]["area"])
        out.append({"cap": c, "T": T, "table": z, "depth": c.depth_mm,
                    "truth": sorted({o["name"] for o in c.meta["objects"]}),
                    "id": f"{c.meta['scene']}/{c.meta['shot']}"})
    if not out:
        raise SystemExit(f"{ROOT / cap['root'] / ev['session']}에 장면이 없음")
    return out


def tile(sc: dict, dets: list, masks: list, conf: float) -> np.ndarray:
    img = sc["cap"].color.copy()
    for d, m in zip(dets, masks, strict=True):
        if d["conf"] < conf:
            continue
        col = COLORS[d["label"]] if d["inside"] else (150, 150, 150)
        if m is not None and d["inside"]:
            img[m > 0] = (0.55 * img[m > 0] + 0.45 * np.array(col)).astype(np.uint8)
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        cv2.putText(img, f"{d['label'][:6]} {d['conf']:.2f}", (x1, max(y1 - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    cv2.putText(img, f"{sc['id']}  truth: {','.join(sc['truth']) or '-'}", (8, 470),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2))


def sheet(tiles: list, title: str, cols: int = 5) -> np.ndarray:
    h, w = tiles[0].shape[:2]
    rows = -(-len(tiles) // cols)
    out = np.full((rows * h + 30, cols * w, 3), 30, np.uint8)
    cv2.putText(out, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        out[30 + r * h:30 + (r + 1) * h, c * w:(c + 1) * w] = t
    return out


def infer(name, spec, prompts, scs, ev, area, out: Path) -> dict:
    from vision.detection.open_vocab import Detector
    det = Detector(spec, prompts, ev["image_size"])
    images, tiles = [], []
    for sc in scs:
        found, ms = det.predict(sc["cap"].color, ev["min_conf"])
        rows, masks = [], []
        for d in found:
            m = d.mask if d.mask is not None else inner_box_mask(d.box, sc["depth"].shape)
            loc = locate(m, sc["depth"], sc["cap"].K, sc["T"], sc["table"], ev["above_table_mm"])
            rows.append({"label": d.label, "raw": d.raw, "conf": round(d.conf, 4),
                         "box": [round(v, 1) for v in d.box], "mask": d.mask is not None,
                         "mask_px": int(d.mask.sum()) if d.mask is not None else None,
                         "inside": in_area(loc and loc["xy"], area), "loc": loc})
            masks.append(d.mask)
        images.append({"id": sc["id"], "truth": sc["truth"], "infer_ms": round(ms, 1), "dets": rows})
        tiles.append(tile(sc, rows, masks, ev["report_conf"]))
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "sheets" / f"{name.replace('/', '__')}.jpg"),
                sheet(tiles, f"{name}  conf>={ev['report_conf']}  (gray = outside work area)"))
    run = {"run": name, "model": spec["name"], "kind": spec["kind"], "prompts": prompts, "images": images}
    (out / "detections").mkdir(parents=True, exist_ok=True)
    (out / "detections" / f"{name.replace('/', '__')}.json").write_text(
        json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")
    return run


def report(runs: list, ev: dict, out: Path):
    rows = []
    for r in runs:
        ims = [{**im, "truth": set(im["truth"])} for im in r["images"]]
        ms = statistics.median(im["infer_ms"] for im in r["images"])
        for t in ev["thresholds"]:
            rows.append({"run": r["run"], "infer_ms_median": ms,
                         **summarize(ims, CLASSES, t, ev["same_object_iou"])})
        for c in CLASSES:
            r.setdefault("best", {})[c] = best_conf(ims, c)
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    rc = ev["report_conf"]
    lines = [f"# 검출기 비교 ({ev['session']}, {rows[0]['images']}장, 기준값 {rc})", "",
             "재현율 = 물체가 있는 사진 중 작업 구역 안에서 그 이름을 찾은 사진. 오검출 = 없는 물체 + 중복 + 한 물체 두 이름.",
             "", "| 실행 | 컵 | 물통 | 곽티슈 | 전체 | 오검출 | 두 이름 | 구역 밖 | 추론 ms |", "|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        if x["conf"] == rc:
            lines.append(f"| {x['run']} | {x['cup_recall']} | {x['bottle_recall']} | {x['tissue_box_recall']} | "
                         f"{x['recall_all']} | {x['false_all']} | {x['two_names']} | {x['outside']} | "
                         f"{x['infer_ms_median']:.0f} |")
    lines += ["", "## 물체가 있는 사진에서 최고 신뢰도 (중앙값 / 최솟값, 0 = 못 찾음)", "",
              "| 실행 | 컵 | 물통 | 곽티슈 |", "|---|---|---|---|"]
    for r in runs:
        cell = [f"{statistics.median(v):.2f} / {min(v):.2f}" if v else "-" for v in (r["best"][c] for c in CLASSES)]
        lines.append(f"| {r['run']} | " + " | ".join(cell) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> int:
    cfg = load_config()
    ev = cfg["detect_eval"]
    runs = run_list(ev)
    ap = argparse.ArgumentParser(description="사전학습 검출기 비교 (로봇을 움직이지 않음)")
    ap.add_argument("--runs", nargs="*", choices=[r[0] for r in runs])
    ap.add_argument("--from-cache", action="store_true", help="추론하지 않고 저장한 검출로 지표만 계산")
    a = ap.parse_args()
    out = ROOT / ev["output"] / ev["session"]
    chosen = [r for r in runs if not a.runs or r[0] in a.runs]
    done = []
    if a.from_cache:
        for name, *_ in chosen:
            p = out / "detections" / f"{name.replace('/', '__')}.json"
            if p.is_file():
                done.append(json.loads(p.read_text(encoding="utf-8")))
    else:
        scs = scenes(cfg)
        print(f"장면 {len(scs)}장, 테이블 높이 {min(s['table'] for s in scs):.1f}~{max(s['table'] for s in scs):.1f}mm")
        for name, spec, _, prompts in chosen:
            print(f"… {name}")
            done.append(infer(name, spec, prompts, scs, ev, cfg["capture"]["table"]["area"], out))
    if not done:
        raise SystemExit("결과 없음")
    report(done, ev, out)
    print(f"\n저장: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
