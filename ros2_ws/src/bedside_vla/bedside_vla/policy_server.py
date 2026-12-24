"""학습한 모델을 켜 두고 물으면 답한다. 이 스크립트는 로봇을 움직이지 않는다. 이 PC 안에서만 접속된다.
  cd ~/leash_arm && env -u PYTHONPATH venvs/act/bin/python ros2_ws/src/bedside_vla/bedside_vla/policy_server.py --model <pretrained_model 폴더>
"""
import argparse
import hashlib
import os
import socket
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wire  # noqa: E402

SIZE = (424, 240)        # 학습한 그림 크기. tools/config/act.yaml의 image_wh와 같아야 한다


class Policy:
    def __init__(self, path: str):
        import torch
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors
        self.torch, self.sha256 = torch, hashlib.sha256((Path(path) / "model.safetensors").read_bytes()).hexdigest()
        self.net = ACTPolicy.from_pretrained(path).eval().cuda()
        self.pre, self.post = make_pre_post_processors(self.net.config, pretrained_path=path)
        self(np.zeros((480, 848, 3), np.uint8), [0.0] * self.net.config.input_features["observation.state"].shape[0])       # 첫 답은 느리다

    def __call__(self, image_bgr, state) -> np.ndarray:
        """학습 때와 같은 순서로 줄이고 색을 바꾼다 (tools/act/convert.py)."""
        import cv2
        rgb = cv2.cvtColor(cv2.resize(image_bgr, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        t = self.torch
        x = {"observation.images.wrist": t.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.0,
             "observation.state": t.tensor([state], dtype=t.float32)}
        with t.inference_mode():
            return self.post(self.net.predict_action_chunk(self.pre(x))).cpu().numpy()[0]


def answer(policy, head: dict, body: bytes) -> dict:
    if "hello" in head:
        return {"sha256": policy.sha256}
    try:
        shape, state = head["shape"], head["state"]
        if len(shape) != 3 or shape[2] != 3 or len(state) not in (2, 7):
            raise ValueError(f"입력 모양이 다릅니다: 그림 {shape}, 상태 {len(state)}")
        return {"n": head["n"], "action": policy(np.frombuffer(body, np.uint8).reshape(shape), state).tolist()}
    except Exception as e:
        return {"n": head.get("n"), "error": f"{type(e).__name__}: {e}"}


def serve(policy, sock) -> None:
    """한 번에 한 곳만 상대한다."""
    while True:
        con, _ = sock.accept()
        with con:
            try:
                while True:
                    wire.send(con, answer(policy, *wire.recv(con)))
            except (OSError, ValueError):
                pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=8790)
    a = ap.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    p = Policy(a.model)
    with socket.create_server(("127.0.0.1", a.port)) as s:
        print(f"준비됨 {a.port} {p.sha256[:12]}", flush=True)
        serve(p, s)
