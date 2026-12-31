"""RF-DETR이 찾은 물건을 표시한 사진: 시킨 물건은 희게, 다른 물건은 어둡게, 나머지는 검게. 모델에 원래 사진과 함께 둘째 사진으로 준다. 로봇을 움직이지 않는다.
  ACT_CONFIG=<설정> venvs/bedside/bin/python tools/act/spotlight.py <저장 폴더>      many.out의 split.json에 있는 녹화 사진마다 만들어 둔다. 이어서 할 수 있다
시킨 물건은 이름이 아니라 잰 자리로 고른다: 뚜껑 연 병을 자주 못 알아보고 뒤에 앉은 사람을 병으로 본다 (녹화 사진 2026-12-30).
잰 자리에 겹치는 것이 없으면 흰 것이 없는 사진이 된다. 배울 때와 로봇에서 같은 outline(), draw()를 쓴다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/act"), *(str(ROOT / "ros2_ws/src" / p) for p in ("bedside_core", "bedside_robot", "bedside_perception", "bedside_vla"))]
SIZE = (424, 240)                                     # 모델에 주는 그림 크기 (tools/config/act.yaml image_wh)
MODEL, LOW = "vision/models/objects-rfdetr_v4", 0.3   # 자리로 거르므로 낮은 점수도 받는다. 잡으러 가는 사진 111장에서 병 95, 컵 100, 휴지 갑 95% (v2는 병 78%)
OVERLAP, WHITE, GRAY = 0.4, 255, 90
SHAPE = {"cup": (0.039, True), "bottle": (0.0424, True), "tissue_box": (0.060, False)}      # 반지름이나 한 변의 절반 [m], 둥근지


def target(thing: str, step: str) -> str:
    """녹화 종류와 단계 → 갈 물건. 붓기의 뒤 단계는 컵."""
    return "cup" if thing.startswith("cup") or step in ("carry", "tilt", "upright", "pour") else "bottle" if thing.startswith(("pour", "bottle")) else "tissue_box"


def outline(at, label: str, pose, k, hw=(480, 848)) -> np.ndarray:
    """잰 자리(x, y, 윗면 높이)의 물건이 사진에서 차지할 곳 (H, W) bool. pose: 카메라 자세 4x4, k: (fx, fy, cx, cy)."""
    import cv2
    import spot as sp
    from bedside_core.safety import body
    half, is_round = SHAPE[label]
    p, out = body.shell(body.Post(label, at[0], at[1], half, 0.0, at[2], 0.0, is_round), 0.0), np.zeros(hw, np.uint8)
    p = p[(p - pose[:3, 3]) @ pose[:3, 2] > 0.03]     # 카메라 뒤에 있는 점은 화면에 없다
    if len(p) >= 3:
        cv2.fillConvexPoly(out, cv2.convexHull(np.round(np.clip(sp.pixels(p, k, pose), -3000, 3000)).astype(np.int32)), 1)
    return out > 0


def draw(masks: list, where: np.ndarray, size=SIZE) -> np.ndarray:
    """찾은 것들의 윤곽과 시킨 물건이 있을 곳 → 모델에 줄 RGB 사진 (H, W, 3) uint8."""
    import cv2
    masks = [np.asarray(m).astype(bool) for m in masks]
    share = [(m & where).sum() / max(1, (m | where).sum()) for m in masks]
    best = int(np.argmax(share)) if share and max(share) > OVERLAP else -1
    out = np.zeros(size[::-1], np.uint8)
    for i in [*(i for i in range(len(masks)) if i != best), *([best] if best >= 0 else [])]:      # 시킨 물건을 맨 위에
        out[cv2.resize(masks[i].astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA) > 127] = WHITE if i == best else GRAY
    return np.repeat(out[..., None], 3, 2)


def finder():
    from eyes import open_eyes, settings
    return open_eyes({**settings()["eyes"], "rfdetr": MODEL, "rfdetr_conf": LOW}, "rfdetr")


def seer(eyes, links, hand, tcp, k):
    """로봇에서: (사진, 관절, 자리, 물건 이름) → 모델에 줄 표시 사진 (회색). eyes: 켜 둔 MODEL (eyes.Detr). 배울 때처럼 LOW까지 받는다. 켜 둔 프로그램은 같이 쓴다."""
    import copy
    import spot as sp
    eyes = copy.copy(eyes)
    eyes.low = LOW
    return lambda img, joints, at, label: draw([s.mask for s in eyes.find(img, whole=True)], outline(at, label, sp.camera_pose(joints, links, hand, tcp), k, img.shape[:2]))[..., 0]


def main(to: str) -> int:
    import cv2
    import spot as sp
    from bedside_core.config import config_path, load_config
    from convert import _links, place_of, settings
    c = settings()
    hand, tcp = np.load(ROOT / "ros2_ws/src/bedside_perception/config/flange_to_cam.npy"), load_config(config_path(ROOT, "real.yaml"))["arm"]["tcp_length"]
    src = json.loads((ROOT / c["many"]["out"] / "split.json").read_text(encoding="utf-8"))["source"]
    said = {v: k for one in c["many"]["things"].values() for k, v in (one.get("parts") or {}).items()}      # 글 → 단계
    eyes, links, white = finder(), _links(), []
    try:
        for n, x in enumerate(src):
            d, step = ROOT / x["raw"] / x["name"], said[x["task"]]
            meta, out = json.loads((d / "meta.json").read_text(encoding="utf-8")), Path(to) / x["thing"] / x["name"]
            rows = {r["i"]: r for r in map(json.loads, (d / "synced.jsonl").read_text(encoding="utf-8").splitlines())}
            files, kk = sorted((d / "frames").glob("*.jpg")), np.array(meta["camera_K"])
            img = dict(zip(rows, files))
            at, label = place_of(meta, step, c), target(x["thing"], step)
            out.mkdir(parents=True, exist_ok=True)
            for i in x["frames"]:
                f = out / f"{i:06d}.png"
                if f.exists():
                    continue
                im = cv2.imread(str(img[i]))
                pose = sp.camera_pose(np.radians(rows[i]["joint"]), links, hand, tcp)
                pic = draw([s.mask for s in eyes.find(im, whole=True)], outline(at, label, pose, (kk[0, 0], kk[1, 1], kk[0, 2], kk[1, 2])))
                white.append(pic.max() == WHITE)
                part = f.with_suffix(".tmp.png")
                cv2.imwrite(str(part), pic[..., 0])
                part.rename(f)
            print(f"{n + 1}/{len(src)} {x['task']} {x['name']} 흰 것이 있는 사진 {np.mean(white or [0]) * 100:.0f}%", flush=True)
            white = []
    finally:
        eyes.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
