"""학습한 모델을 켜 두고 물으면 답한다. 이 스크립트는 로봇을 움직이지 않는다. 이 PC 안에서만 접속된다.
  cd ~/leash_arm && env -u PYTHONPATH venvs/smolvla/bin/python ros2_ws/src/bedside_vla/bedside_vla/policy_server.py --port 8790 --model <pretrained_model 폴더>
SmolVLA와 ACT(휴지, 통합 프로그램)를 켠다. 포트는 act.yaml과 같아야 한다.
"""
import argparse
import hashlib
import json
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
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        self.kind = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))["type"]
        if self.kind not in ("smolvla", "act"):
            raise SystemExit(f"이 프로그램이 모르는 모델입니다: {self.kind}")
        self.torch, self.sha256 = torch, hashlib.sha256((Path(path) / "model.safetensors").read_bytes()).hexdigest()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            print("주의: 그래픽카드가 없어 CPU로 답합니다. 느려서 로봇에는 쓸 수 없습니다 (늦은 답은 로봇 쪽이 거부합니다)", flush=True)
        self.net = get_policy_class(self.kind).from_pretrained(path).eval().to(self.device)
        self.pre, self.post = make_pre_post_processors(self.net.config, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": self.device}})
        self.size = self.net.config.input_features["observation.state"].shape[0]      # 7, 물건 자리를 배운 모델은 10
        self.spot = "observation.images.spot" in self.net.config.input_features      # 물건 표시 사진도 받는 모델 (tools/act/spotlight.py)
        self(np.zeros((480, 848, 3), np.uint8), [0.0] * self.size, "warm up", np.zeros(SIZE[::-1], np.uint8) if self.spot else None)       # 첫 답은 느리다

    def __call__(self, image_bgr, state, task: str = "", spot=None) -> np.ndarray:
        """학습 때와 같은 순서로 줄이고 색을 바꾼다 (tools/act/convert.py). task: SmolVLA에게 줄 할 일 글. ACT는 글을 배우지 않아 쓰지 않는다. spot: 물건 표시 사진 (240, 424) 회색."""
        import cv2
        rgb = cv2.cvtColor(cv2.resize(image_bgr, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        t = self.torch
        x = {"observation.images.wrist": t.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.0,
             "observation.state": t.tensor([state], dtype=t.float32)}
        if self.spot:
            x["observation.images.spot"] = t.from_numpy(np.repeat(spot[None], 3, 0).copy())[None].float() / 255.0
        more = {}
        if self.kind == "smolvla":
            if not task:
                raise ValueError("SmolVLA에는 할 일 글(task)이 있어야 합니다")
            x["task"] = [task]
            c = self.net.config                  # 무작위 대신 늘 0에서 시작한다: 같은 사진이면 같은 답 (2026-12-24 비교에서 정함)
            more["noise"] = t.zeros((1, c.chunk_size, c.max_action_dim), device=self.device)
        with t.inference_mode():
            return self.post(self.net.predict_action_chunk(self.pre(x), **more)).float().cpu().numpy()[0]


def answer(policy, head: dict, body: bytes) -> dict:
    if "hello" in head:
        return {"sha256": policy.sha256}
    try:
        shape, state = head["shape"], head["state"]
        if len(shape) != 3 or shape[2] != 3 or len(state) != getattr(policy, "size", 7):
            raise ValueError(f"입력 모양이 다릅니다: 그림 {shape}, 상태 {len(state)}")
        size, more = int(np.prod(shape)), ()
        if bool(head.get("spot")) != getattr(policy, "spot", False):
            raise ValueError("물건 표시 사진이 있어야 하는 모델인데 없거나, 받지 않는 모델인데 왔습니다")
        if head.get("spot"):                     # 손목 사진 뒤에 이어 온다
            more = (np.frombuffer(body[size:], np.uint8).reshape(SIZE[::-1]),)
        return {"n": head["n"], "action": policy(np.frombuffer(body[:size], np.uint8).reshape(shape), state, head.get("task", ""), *more).tolist()}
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
