"""녹화를 LeRobot 형식으로 바꾼다. 이 스크립트는 로봇을 움직이지 않는다. 원본은 고치지 않는다.
  venvs/act/bin/python tools/act/convert.py
입력: 손목 컬러 그림, 관절 6개(도)와 그리퍼 폭(0~1).  답: 다음 장의 관절 6개(도)와 그리퍼 명령(1 = 열기, 0 = 닫기).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from episodes import usable  # noqa: E402

NAMES = [f"joint{i}" for i in range(1, 7)]


def settings() -> dict:
    import yaml
    return yaml.safe_load((ROOT / "tools/config/act.yaml").read_text(encoding="utf-8"))


def moving_rows(rows: list, c: dict) -> list:
    """멈춘 구간을 idle_keep장으로 줄인 뒤 남는 줄. 마지막 줄은 항상 남긴다."""
    keep, idle = [], 0
    for a, b in zip(rows, rows[1:]):
        still = (np.abs(np.subtract(b["joint"], a["joint"])).max() < c["idle_deg"] and abs(b["width"] - a["width"]) < c["idle_width_mm"]
                 and a["grip_cmd"] == b["grip_cmd"])
        idle = idle + 1 if still else 0
        if idle <= c["idle_keep"]:
            keep.append(a)
    return keep + [rows[-1]]


def vectors(rows: list, c: dict) -> tuple:
    """(상태, 답). 답은 다음 줄의 관절과 그리퍼 명령이고, 마지막 줄의 답은 그 자리에 있기."""
    s = np.array([[*r["joint"], min(r["width"] / c["width_max_mm"], 1.0)] for r in rows], np.float32)
    nxt = rows[1:] + rows[-1:]
    return s, np.array([[*r["joint"], float(r["grip_cmd"] != "close")] for r in nxt], np.float32)


def episodes(c: dict) -> list:
    return [d for d in usable(ROOT / c["raw"]) if d.name >= c["since"]]


def held_out(eps: list, c: dict) -> list:
    """확인용으로 남길 회 번호. 로봇에서 가까운 순으로 세워 고르게 뽑는다."""
    xy = [json.loads((d / "meta.json").read_text(encoding="utf-8"))["xy"] for d in eps]
    order = sorted(range(len(eps)), key=lambda i: float(np.hypot(*xy[i])))
    return sorted(order[c["val_every"] // 2::c["val_every"]])


def main() -> int:
    import cv2
    from lerobot.datasets import LeRobotDataset
    c, out = settings(), None
    out = ROOT / c["out"]
    if out.exists():
        print(f"이미 있습니다: {out}\n다시 만들려면 이 폴더를 다른 이름으로 옮기세요")
        return 1
    w, h = c["image_wh"]
    vec = {"dtype": "float32", "shape": (7,)}
    ds = LeRobotDataset.create(repo_id="local/tissue", root=out, fps=c["fps"], robot_type="m0609_rg2", use_videos=False, features={
        "observation.images.wrist": {"dtype": "image", "shape": (h, w, 3), "names": ["height", "width", "channels"]},
        "observation.state": {**vec, "names": [*NAMES, "width"]}, "action": {**vec, "names": [*NAMES, "open"]}})
    eps, src, n0 = episodes(c), [], 0
    for d in eps:
        rows = [json.loads(x) for x in (d / "synced.jsonl").read_text(encoding="utf-8").splitlines()]
        files, n0 = sorted((d / "frames").glob("*.jpg")), n0 + len(rows)
        img = {r["i"]: f for r, f in zip(rows, files)}
        rows = moving_rows(rows, c)
        for r, s, a in zip(rows, *vectors(rows, c)):
            im = cv2.cvtColor(cv2.resize(cv2.imread(str(img[r["i"]])), (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            ds.add_frame({"observation.images.wrist": im, "observation.state": s, "action": a, "task": c["task"]})
        ds.save_episode()
        src.append({"name": d.name, "frames": [r["i"] for r in rows]})
        print(f"{len(src)}/{len(eps)} {d.name} {len(rows)}장", flush=True)
    ds.finalize()
    val = held_out(eps, c)
    (out / "split.json").write_text(json.dumps({"train": [i for i in range(len(eps)) if i not in val], "val": val, "source": src}), encoding="utf-8")
    print(f"끝: {len(eps)}회, 그림 {n0} → {ds.num_frames}장, 확인용 {val}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
