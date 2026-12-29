"""배운 모델(best.zip)을 로봇에서 torch 없이 쓰게 숫자만 꺼낸다. 다시 배우는 것이 아니다. 로봇을 움직이지 않는다.
  venvs/rl/bin/python tools/rl/plug/export.py logs/rl/plug/v2_s1/best.zip --name "plug-ppo v1" --out tools/rl/plug/plug_ppo_v1.npz
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from ppo import PPO, numbers
from task import FIXES, KEEP, MOST, SHIFT

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    net = numbers(PPO.load(a.model, device="cpu").policy)
    sha = hashlib.sha256(a.model.read_bytes()).hexdigest()
    np.savez(a.out, name=a.name, sha256=sha, layers=len(net), keep=KEEP, most=MOST, fixes=FIXES, shift=SHIFT,
             **{f"w{i}": w for i, (w, _) in enumerate(net)}, **{f"b{i}": b for i, (_, b) in enumerate(net)})
    print(f"{a.out} ({a.out.stat().st_size / 1000:.0f}KB), 원본 sha256 {sha[:12]}")
