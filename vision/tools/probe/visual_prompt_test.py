"""이 스크립트는 로봇을 움직이지 않는다. 3단계 시험: 물통만 사진 예시(YOLOE 시각 프롬프트)로 찾고,
컵·곽티슈는 글자 프롬프트로 찾는다. 예시로 쓴 사진은 채점에서 뺀다 (한 장 빼고 시험).

  cd vision && unset PYTHONPATH && source .venv/bin/activate
  python tools/probe/visual_prompt_test.py

결과: results/detect_eval/<세션>/visual_prompt/ summary.md, detections.json, sheets/*.jpg
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_detectors import scenes, sheet, tile  # noqa: E402
from vision.settings import ROOT, load_config  # noqa: E402
from vision.detection.open_vocab import _in_dir  # noqa: E402
from vision.eval.detect_eval import in_area, inner_box_mask, locate, score_label_with_boxes, summarize  # noqa: E402

ORDER = ["cup", "bottle", "tissue_box"]


def main() -> int:
    cfg = load_config()
    ev, cap = cfg["detect_eval"], cfg["capture"]
    vp_cfg = ev["visual_prompt"]
    spec = next(m for m in ev["models"] if m["name"] == vp_cfg["model"])
    text = ev["prompts"][vp_cfg["text"]]
    boxes = vp_cfg["bottle_boxes"]
    lying = set(vp_cfg["lying"])
    area = cap["table"]["area"]
    out = ROOT / ev["output"] / ev["session"] / "visual_prompt"
    (out / "sheets").mkdir(parents=True, exist_ok=True)

    scs = scenes(cfg)
    by_id = {s["id"]: s for s in scs}
    missing = set(boxes) - set(by_id)
    if missing:
        raise SystemExit(f"상자는 있는데 장면이 없음: {missing}")
    with_bottle = [s["id"] for s in scs if "bottle" in s["truth"]]
    if set(with_bottle) != set(boxes):
        raise SystemExit(f"물통이 있는 사진과 정답 상자가 다름: {set(with_bottle) ^ set(boxes)}")

    from ultralytics import YOLOE
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor
    weights = ROOT / spec["weights"]
    with _in_dir(weights.parent):
        model = YOLOE(str(weights))
        tpe = model.get_text_pe([text[c] for c in ORDER])            # (1, 3, D), 순서: 컵, 물통(글자), 곽티슈
    vp = YOLOEVPSegPredictor(overrides={"task": "segment", "mode": "predict", "imgsz": ev["image_size"],
                                        "conf": ev["min_conf"], "device": "cpu", "verbose": False})
    vp.setup_model(model=model.model, verbose=False)
    vpe = {}
    for k, b in boxes.items():
        vp.set_prompts({"bboxes": np.array([b], float), "cls": np.array([0])})
        vpe[k] = vp.get_vpe(by_id[k]["cap"].color)                   # (1, 1, D), 정규화됨

    def bottle_pe(keys):
        v = torch.cat([vpe[k] for k in keys], 1).mean(1, keepdim=True)
        return torch.nn.functional.normalize(v, dim=-1)

    # (이름, 물통 클래스의 임베딩 목록, 예시 사진). 물통 클래스가 둘 이상이면 모두 bottle로 합친다
    text_b = tpe[:, 1:2]
    runs = [("text", [text_b], [])]
    runs += [(f"vp {k}", [bottle_pe([k])], [k]) for k in vp_cfg["lying"]]
    runs += [("vp bottle_standing/02", [bottle_pe(["bottle_standing/02"])], ["bottle_standing/02"])]
    runs += [(f"vp {a} + {b}", [bottle_pe([a, b])], [a, b]) for a, b in vp_cfg["pairs"]]
    runs += [(f"text + vp {k}", [text_b, bottle_pe([k])], [k]) for k in vp_cfg["lying"]]
    runs += [(f"text + vp {a} + {b}", [text_b, bottle_pe([a, b])], [a, b]) for a, b in vp_cfg["pairs"]]

    results = []
    for name, pe_bs, refs in runs:
        pe = torch.cat([tpe[:, :1], *[b.type_as(tpe) for b in pe_bs], tpe[:, 2:]], 1)
        labels = ["cup"] + ["bottle"] * len(pe_bs) + ["tissue_box"]
        model.set_classes([f"c{i}" for i in range(len(labels))], pe)
        images, tiles = [], []
        for sc in scs:
            r = model.predict(sc["cap"].color, conf=ev["min_conf"], device="cpu", imgsz=ev["image_size"],
                              retina_masks=True, verbose=False)[0]
            masks = r.masks.data.cpu().numpy().astype(np.uint8) if r.masks is not None else None
            rows, ms = [], []
            for i, (c, p, b) in enumerate(zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist(),
                                              strict=True)):
                m = masks[i] if masks is not None else inner_box_mask(b, sc["depth"].shape)
                loc = locate(m, sc["depth"], sc["cap"].K, sc["T"], sc["table"], ev["above_table_mm"])
                rows.append({"label": labels[int(c)], "conf": round(p, 4), "box": [round(v, 1) for v in b],
                             "inside": in_area(loc and loc["xy"], area), "loc": loc})
                ms.append(m if masks is not None else None)
            images.append({"id": sc["id"], "truth": sc["truth"], "ref": sc["id"] in refs, "dets": rows})
            tiles.append(tile(sc, rows, ms, ev["report_conf"]))
        test = [im for im in images if not im["ref"]]
        groups = {"standing": [i for i in boxes if i not in lying], "lying": [i for i in boxes if i in lying]}
        row = {"run": name, "refs": refs, "n_test": len(test)}
        for t in ev["thresholds"]:
            b = score_label_with_boxes(test, "bottle", boxes, groups, t, vp_cfg["hit_iou"])
            s = summarize([{**im, "truth": set(im["truth"])} for im in test], ORDER, t, ev["same_object_iou"])
            row[t] = {"bottle": b, "cup": s["cup_recall"], "tissue_box": s["tissue_box_recall"],
                      "other_false": s["cup_false"] + s["tissue_box_false"] + s["cup_dup"] + s["tissue_box_dup"],
                      "two_names": s["two_names"]}
        results.append({**row, "images": images})
        safe = name.replace("/", "_").replace(" ", "_").replace("+", "and")
        sheet_img = sheet(tiles, f"{name}  conf>={ev['report_conf']}  (refs excluded from score: {refs})")
        import cv2
        cv2.imwrite(str(out / "sheets" / f"{safe}.jpg"), sheet_img)
        print(f"… {name}")

    lines = [f"# 시각 프롬프트 시험 ({ev['session']}, 모델 {spec['name']}, 컵·곽티슈는 글자 '{vp_cfg['text']}')", "",
             "물통 맞음 = 정답 상자 위의 물통 검출 (작업 구역 안). 엉뚱 = 물통 이름이 다른 곳(컵, 빈 곳, 물통 없는 사진)에 붙음.",
             "예시로 쓴 사진은 채점에서 뺐다. 그래서 실행마다 시험 장 수가 다르다.", ""]
    for t in ev["thresholds"]:
        lines += [f"## 기준값 {t}", "", "| 실행 | 시험 장 수 | 세운 물통 | 누운 물통 | 물통 엉뚱 | 컵 | 곽티슈 | 다른 오검출 | 두 이름 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in results:
            x = r[t]
            lines.append(f"| {r['run']} | {r['n_test']} | {x['bottle']['standing']} | {x['bottle']['lying']} | "
                         f"{x['bottle']['wrong']} | {x['cup']} | {x['tissue_box']} | {x['other_false']} | {x['two_names']} |")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "detections.json").write_text(json.dumps(
        [{k: v for k, v in r.items()} for r in results], ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n".join(lines))
    print(f"저장: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
