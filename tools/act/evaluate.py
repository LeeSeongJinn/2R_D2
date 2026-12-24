"""배우지 않은 5회로 채점한다. 이 스크립트는 로봇을 움직이지 않는다.
  venvs/act/bin/python tools/act/evaluate.py ros2_ws/src/bedside_robot/handover/data/act/runs/first/checkpoints/last/pretrained_model
녹화된 사진을 보여 주고, 모델이 답한 앞으로의 관절각이 사람이 모은 실제 움직임과 얼마나 다른지 잰다.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert import ROOT, settings  # noqa: E402


def main(path: str, split: str = "val", stride: int = 5) -> int:
    import torch
    from lerobot.datasets import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    c = settings()
    out = ROOT / c["out"]
    sp = json.loads((out / "split.json").read_text(encoding="utf-8"))
    policy = ACTPolicy.from_pretrained(path).eval().cuda()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=path)
    ds = LeRobotDataset("local/tissue", root=out)
    off = np.cumsum([0] + [len(e["frames"]) for e in sp["source"]])
    H, errs, stay, grip = policy.config.chunk_size, [], [], []
    for e in sp[split]:
        rows = [ds[int(i)] for i in range(off[e], off[e + 1])]
        act = np.stack([r["action"].numpy() for r in rows])
        real = int(np.argmax(act[:, 6] < 0.5))                       # 실제로 닫기 시작한 장
        when = []
        one = []
        for i in range(0, len(rows), stride):
            b = {k: rows[i][k][None] for k in ("observation.images.wrist", "observation.state")}
            with torch.inference_mode():
                p = post(policy.predict_action_chunk(pre(b))).cpu().numpy()[0]
            n = min(H, len(rows) - i)
            d = np.abs(p[:n, :6] - act[i:i + n, :6]).max(1)
            errs.append(np.r_[d, np.full(H - n, np.nan)])
            one.append(np.nanmean(d))
            stay.append(np.r_[np.abs(rows[i]["observation.state"][:6].numpy() - act[i:i + n, :6]).max(1), np.full(H - n, np.nan)])
            shut = p[:n, 6] < 0.5
            if i <= real < i + n and shut.any():
                when.append(i + int(np.argmax(shut)) - real)
        grip += when
        print(f"{sp['source'][e]['name']}: 평균 차이 {np.mean(one):.2f}도, 닫는 때 차이 {np.median(when) / c['fps'] if when else float('nan'):+.1f}초")
    m, s = np.nanmean(errs, 0), np.nanmean(stay, 0)
    for k in (0, 4, 9, 24, H - 1):
        print(f"{(k + 1) / c['fps']:.1f}초 뒤: 차이 {m[k]:.2f}도 (가만히 있으면 {s[k]:.2f}도)")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
