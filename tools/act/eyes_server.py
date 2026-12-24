"""RF-DETR로 물건을 찾아 답한다. eyes.py가 따로 켜고 끈다 (RF-DETR은 venvs/detect에서만 돈다). 로봇을 움직이지 않는다."""
import json
import os
import socket
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ros2_ws/src/bedside_vla/bedside_vla"))
import wire  # noqa: E402


def main(folder: str, fd: str) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import rfdetr
    d, con = Path(folder), socket.socket(fileno=int(fd))
    info = json.loads((d / "info.json").read_text(encoding="utf-8"))
    net = getattr(rfdetr, info["train"]["weights"]).from_checkpoint(str(d / info["weights"]), device="cuda")
    if list(net.class_names) != info["dataset"]["classes"]:
        raise SystemExit(f"모델의 물건 목록이 설정과 다름: {net.class_names}")

    def look(rgb, low: float) -> tuple:
        r = net.predict(rgb, threshold=low, include_source_image=False)
        ok = [i for i, k in enumerate(r.class_id) if r.mask is not None and 0 <= k < len(info["dataset"]["classes"])]
        return ([{"label": info["dataset"]["classes"][int(r.class_id[i])], "conf": float(r.confidence[i]), "box": [float(v) for v in r.xyxy[i]]} for i in ok],
                b"".join(np.packbits(np.asarray(r.mask[i]) > 0.5).tobytes() for i in ok))

    look(np.zeros((480, 848, 3), np.uint8), 0.5)              # 첫 답은 느리다
    wire.send(con, {"ready": True})
    while True:
        try:
            head, body = wire.recv(con)
        except (OSError, ValueError):                         # eyes.py가 끝남
            return
        found, masks = look(np.frombuffer(body, np.uint8).reshape(head["shape"]), head["low"])
        wire.send(con, {"found": found}, masks)


if __name__ == "__main__":
    main(*sys.argv[1:])
