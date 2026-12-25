"""배운 모델을 종류(ACT, SmolVLA)에 상관없이 같은 방법으로 부른다. 로봇을 움직이지 않는다. 가상환경 venvs/smolvla에서 둘 다 된다."""
import json
from pathlib import Path

import numpy as np


def combine(answers, smooth: int = 0) -> np.ndarray:
    """답 여러 개 [n, 50, 7] → 평균 하나 [50, 7]. smooth: 관절 길을 이만큼의 장(홀수)씩 2차 곡선으로 고른다. 0이면 안 한다."""
    a = np.asarray(answers, float).mean(0)
    if smooth:
        a[:, :6] = _smoother(len(a), smooth) @ a[:, :6]
    return a


def _smoother(n: int, w: int) -> np.ndarray:
    """줄마다 가까운 w장에 2차 곡선을 맞춰 그 자리 값을 읽는 행렬 [n, n] (Savitzky-Golay). 양 끝은 끝의 w장을 쓴다."""
    out = np.zeros((n, n))
    for i in range(n):
        lo = min(max(i - w // 2, 0), n - w)
        x = np.arange(lo, lo + w) - i
        out[i, lo:lo + w] = np.linalg.pinv(np.vander(x, 3))[2]
    return out


class Net:
    def __init__(self, path, many: int = 1, smooth: int = 0, zero: bool = False):
        """many: SmolVLA에게 서로 다른 시작값으로 이만큼 물어 평균 낸다. zero: 무작위 대신 0에서 시작해 늘 같은 답을 받는다."""
        import torch
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        self.many, self.smooth, self.zero = many, smooth, zero
        self.torch, self.kind = torch, json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))["type"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = get_policy_class(self.kind).from_pretrained(str(path)).eval().to(self.device)
        self.pre, self.post = make_pre_post_processors(self.net.config, pretrained_path=str(path), preprocessor_overrides={"device_processor": {"device": self.device}})

    def answers(self, rgb, state, task: str, n: int = 1, seed: int = 0, zero: bool = False) -> np.ndarray:
        """rgb: (240, 424, 3) uint8, state: 관절 6(도)와 폭(0~1). 답 [n, 50, 7]. ACT는 늘 같은 답이라 하나만 준다."""
        t = self.torch
        x = {"observation.images.wrist": t.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.0,
             "observation.state": t.as_tensor(state, dtype=t.float32)[None], "task": [task]}
        with t.inference_mode():
            b, more = self.pre(x), {}
            if self.kind != "act":
                c = self.net.config
                shape = (n, c.chunk_size, c.max_action_dim)
                more["noise"] = t.zeros(shape, device=self.device) if zero else t.randn(shape, device=self.device, generator=t.Generator(self.device).manual_seed(seed))
                b = {k: v.expand(n, *v.shape[1:]) if t.is_tensor(v) and v.dim() and v.shape[0] == 1 else v for k, v in b.items()}
            return self.post(self.net.predict_action_chunk(b, **more)).float().cpu().numpy()

    def __call__(self, rgb, state, task: str, seed: int = 0) -> np.ndarray:
        return combine(self.answers(rgb, state, task, self.many, seed, self.zero), self.smooth)
