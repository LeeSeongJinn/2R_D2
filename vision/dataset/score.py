"""검출 결과 채점. 모델 종류와 상관없이 같은 방법으로 센다."""
from __future__ import annotations

import numpy as np


def match(truth, preds, iou_min=0.5) -> tuple:
    """truth: [(클래스, 마스크)], preds: [(클래스, 점수, 마스크)] → (짝 [(정답 번호, 예측 번호, iou)], 놓친 정답, 엉뚱한 예측)"""
    left, pairs, wrong = set(range(len(truth))), [], []
    for j in sorted(range(len(preds)), key=lambda j: -preds[j][1]):
        c, _, m = preds[j]
        best = max(((float((m & truth[i][1]).sum() / max(1, (m | truth[i][1]).sum())), i)
                    for i in left if truth[i][0] == c), default=(0.0, None))
        if best[1] is not None and best[0] >= iou_min:
            left.discard(best[1])
            pairs.append((best[1], j, best[0]))
        else:
            wrong.append(j)
    return pairs, sorted(left), wrong


def summarize(results, classes, conf: float, iou_min=0.5) -> dict:
    """results: [(사진 이름, truth, preds)] → 물건별 찾음/전체/엉뚱함/윤곽 겹침, 틀린 사진."""
    out = {n: {"total": 0, "found": 0, "wrong": 0, "iou": []} for n in classes}
    bad = {}
    for name, truth, preds in results:
        preds = [p for p in preds if p[1] >= conf]
        pairs, missed, wrong = match(truth, preds, iou_min)
        for c, _ in truth:
            out[classes[c]]["total"] += 1
        for i, _, v in pairs:
            out[classes[truth[i][0]]]["found"] += 1
            out[classes[truth[i][0]]]["iou"].append(v)
        for j in wrong:
            out[classes[preds[j][0]]]["wrong"] += 1
        why = [f"{classes[truth[i][0]]} 놓침" for i in missed] + [f"{classes[preds[j][0]]} 엉뚱함" for j in wrong]
        if why:
            bad[name] = why
    for r in out.values():
        r["iou"] = round(float(np.mean(r["iou"])), 3) if r["iou"] else None
    return {"conf": conf, "iou_min": iou_min, "classes": out, "bad": bad}


def unfair(model_ds: dict, data_ds: dict) -> str | None:
    """모델을 학습한 데이터셋과 채점할 데이터셋(info.json)을 보고, 채점하면 안 되는 이유를 돌려준다."""
    if model_ds["classes"] != data_ds["classes"]:
        return "물건 목록이 다름"
    if (model_ds["keep_px"], model_ds["mask_gray"]) != (data_ds["keep_px"], data_ds["mask_gray"]):
        return "사진을 회색으로 가린 영역이 다름"
    held = set(model_ds["val_names"])
    seen = [n for n in data_ds["val_names"] if n.split("__")[0] in model_ds["train_sessions"] and n not in held]
    return f"학습에 쓴 사진 {len(seen)}장이 확인용에 있음 ({seen[0]} 등)" if seen else None


def table(s: dict) -> str:
    rows = [f"기준값 {s['conf']}, 윤곽 겹침 {s['iou_min']} 이상이면 찾은 것으로 셈", f"{'물건':<12} 찾음/전체  엉뚱함  평균 겹침"]
    rows += [f"{n:<12} {r['found']:>4}/{r['total']:<5} {r['wrong']:>5}   {r['iou'] if r['iou'] is not None else '-'}"
             for n, r in s["classes"].items()]
    return "\n".join(rows)
