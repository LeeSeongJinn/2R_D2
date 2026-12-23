"""로컬 미리보기와 관측 결과 저장."""

import json

import cv2
import numpy as np


def draw(image, data, mask, style):
    # The preview is scaled. All exported coordinates use the input resolution.
    h, w = image.shape[:2]
    s = min(style["max_width"] / w, style["max_height"] / h, style["max_scale"])
    view = cv2.resize(image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    teal, amber, ink = (144, 190, 0), (0, 149, 255), (38, 32, 20)
    if mask is not None:
        small = cv2.resize(
            mask, (view.shape[1], view.shape[0]), interpolation=cv2.INTER_NEAREST
        )
        selected = small.astype(bool)
        view[selected] = (
            (1 - style["tint"]) * view[selected] + style["tint"] * np.array(teal)
        ).astype(np.uint8)
        contours, _ = cv2.findContours(
            small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(view, contours, -1, teal, 2, cv2.LINE_AA)

    def pt(p):
        return tuple(np.rint(np.array(p) * s).astype(int))

    ok = data["status"] == "candidate_2d"
    if ok:
        a, b = map(pt, data["axis_line_px"])
        cv2.line(view, a, b, ink, 3, cv2.LINE_AA)
        cv2.line(view, a, b, (255, 255, 255), 1, cv2.LINE_AA)
        a, b = map(pt, data["edges_px"])
        cv2.line(view, a, b, ink, 6, cv2.LINE_AA)
        cv2.line(view, a, b, amber, 4, cv2.LINE_AA)
        for p in (a, b, pt(data["center_px"])):
            cv2.circle(view, p, 7, ink, -1, cv2.LINE_AA)
            cv2.circle(view, p, 4, amber, -1, cv2.LINE_AA)
        title = f"BOTTLE   {data['confidence']:.1%}     /     2D CANDIDATE"
        sub = f"Center {data['center_px']} px     Width {data['width_px']} px"
        last = f"Body {data['body_axis_deg']:.1f} deg     Closing {data['closing_axis_deg']:.1f} deg"
    elif data["status"] == "mask_only":
        title = (
            f"{data['target'].upper()}   {data['confidence']:.1%}     /     MASK ONLY"
        )
        sub = "No grasp pose estimated"
        last = "RGB segmentation"
    else:
        title = "NO CANDIDATE"
        sub = data["status"].replace("_", " ").upper()
        last = f"Show one whole {data['target']}"
    margin = max(0, style["min_width"] - view.shape[1])
    view = cv2.copyMakeBorder(
        view, 0, 112, margin // 2, margin - margin // 2, cv2.BORDER_CONSTANT, value=ink
    )
    for i, (line, color) in enumerate(
        [(title, teal), (sub, (245, 245, 245)), (last, amber)]
    ):
        cv2.putText(
            view,
            line,
            (18, view.shape[0] - 81 + 34 * i),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            color,
            2 if i == 0 else 1,
            cv2.LINE_AA,
        )
    return view


def save(out, data, mask, view):
    out.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out / "preview.jpg"), view):
        raise OSError("Cannot write preview")
    # Always replace the previous mask, even if this observation has no target.
    if mask is None:
        mask = np.zeros(data["image_wh"][::-1], dtype=np.uint8)
    if not cv2.imwrite(str(out / "mask.png"), mask * 255):
        raise OSError("Cannot write mask")
    report = json.dumps(data, indent=2)
    (out / "result.json").write_text(report + "\n", encoding="utf-8")
    print(report, "\nSaved:", out)
