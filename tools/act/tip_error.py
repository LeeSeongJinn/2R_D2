"""잡는 순간의 손끝이 실제와 몇 mm 다른지 잰다. 이 스크립트는 로봇을 움직이지 않는다.
  venvs/act/bin/python tools/act/tip_error.py ros2_ws/src/bedside_robot/handover/data/act/runs/first/checkpoints/last/pretrained_model [val|train]
녹화된 장면을 보여 주고 잰 값이다. 실제로는 앞의 오차가 쌓이므로 이보다 나쁠 수 있다.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert import ROOT, settings  # noqa: E402

BEFORE = (40, 20, 10, 5)      # 닫기 몇 장 전 (10장 = 1초)


def turns(q) -> np.ndarray:
    """관절각(도) → 관절까지 쌓인 회전 6개를 옆으로 이은 3x21 (앞의 3칸은 바닥)."""
    R, out = np.eye(3), [np.eye(3)]
    for a, ax in zip(np.radians(q), "zyyzyz"):
        c, s = np.cos(a), np.sin(a)
        R = R @ (np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) if ax == "z" else np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]))
        out.append(R)
    return np.hstack(out)


def fit_links(raw: Path, names: list) -> tuple:
    """녹화의 (관절, 손끝)에서 팔 길이를 구한다. (길이 벡터, 맞춘 뒤 가장 큰 오차 mm)"""
    rows = [json.loads(x) for n in names for x in (raw / n / "synced.jsonl").read_text(encoding="utf-8").splitlines()[::10]]
    A, b = np.vstack([turns(r["joint"]) for r in rows]), np.concatenate([r["tcp"][:3] for r in rows])
    v = np.linalg.lstsq(A, b, rcond=None)[0]
    return v, float(np.linalg.norm((A @ v - b).reshape(-1, 3), axis=1).max())


def main(path: str, split: str = "val") -> int:
    import torch
    from lerobot.datasets import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    c = settings()
    out = ROOT / c["out"]
    sp = json.loads((out / "split.json").read_text(encoding="utf-8"))
    v, worst = fit_links(ROOT / c["raw"], [e["name"] for e in sp["source"]])
    print(f"손끝 계산 오차 (녹화된 손끝과 비교): 최대 {worst:.2f}mm")
    policy = ACTPolicy.from_pretrained(path).eval().cuda()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=path)
    ds = LeRobotDataset("local/tissue", root=out)
    off = np.cumsum([0] + [len(e["frames"]) for e in sp["source"]])
    table = {b: [] for b in BEFORE}
    for e in sp[split]:
        act = np.stack([ds[int(i)]["action"].numpy() for i in range(off[e], off[e + 1])])
        shut, line = int(np.argmax(act[:, 6] < 0.5)), []
        goal = turns(act[shut, :6]) @ v
        for b in BEFORE:
            if shut < b:
                continue
            row = ds[int(off[e] + shut - b)]
            x = {k: row[k][None] for k in ("observation.images.wrist", "observation.state")}
            with torch.inference_mode():
                p = post(policy.predict_action_chunk(pre(x))).cpu().numpy()[0]
            d = turns(p[b, :6]) @ v - goal
            table[b].append((np.hypot(*d[:2]), d[2], abs(p[b, 5] - act[shut, 5])))
            line.append(f"{b / c['fps']:.1f}초 전 옆 {table[b][-1][0]:.0f} 높이 {d[2]:+.0f} 회전 {table[b][-1][2]:.0f}도")
        print(f"{sp['source'][e]['name']} ({goal[0]:.0f},{goal[1]:.0f},{goal[2]:.0f}): " + " | ".join(line))
    for b, r in table.items():
        if r:
            r = np.abs(np.array(r))
            print(f"닫기 {b / c['fps']:.1f}초 전에 물으면: 옆 중간값 {np.median(r[:, 0]):.0f} 최대 {r[:, 0].max():.0f}mm, 높이 중간값 {np.median(r[:, 1]):.0f} 최대 {r[:, 1].max():.0f}mm, 6번 관절 중간값 {np.median(r[:, 2]):.0f}도")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
