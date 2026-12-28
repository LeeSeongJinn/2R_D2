"""PPO 학습의 속 (train.py가 부른다). 로봇을 움직이지 않는다."""
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
from hand import ROOT
from hands import VALID, _start, play, worker
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv
from task import SIZE


class Envs(VecEnv):
    """여러 프로세스가 시도를 여러 개씩 맡는다. 시도마다 걸리는 시간이 달라 한 개씩 맡기면 서로 기다린다."""

    def __init__(self, workers: int, each: int, seed: int):
        from gymnasium.spaces import Box
        super().__init__(workers * each, Box(-np.inf, np.inf, (SIZE,), np.float32), Box(-1, 1, (2,), np.float32))
        self.each, self.pipes = each, []
        ctx = mp.get_context("forkserver")
        for w in range(workers):
            a, b = ctx.Pipe()
            ctx.Process(target=worker, args=(b, seed * 100_000 + w * each, each), daemon=True).start()
            self.pipes.append(a)

    def reset(self):
        for p in self.pipes:
            p.send(("reset", None))
        return np.stack([o for p in self.pipes for o in p.recv()])

    def step_async(self, a):
        for i, p in enumerate(self.pipes):
            p.send(("step", a[i * self.each:(i + 1) * self.each]))

    def step_wait(self):
        rows = [r for p in self.pipes for r in p.recv()]
        o, r, d, info = zip(*rows)
        return np.stack(o), np.array(r, np.float32), np.array(d), list(info)

    def close(self):
        for p in self.pipes:
            p.send(("close", None))

    def get_attr(self, name, indices=None):
        return [None] * self.num_envs

    def set_attr(self, *_, **__):
        pass

    def env_method(self, *_, **__):
        return []

    def env_is_wrapped(self, *_, **__):
        return [False] * self.num_envs


def numbers(policy) -> list:
    """정책 신경망의 (가중치, 더하는 값)들. torch 없이도 답을 낼 수 있다."""
    layers = [m for m in policy.mlp_extractor.policy_net if hasattr(m, "weight")] + [policy.action_net]
    return [(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()) for m in layers]


class Watch(BaseCallback):
    def __init__(self, to: Path, every: int, n: int, pool):
        super().__init__()
        self.to, self.every, self.n, self.pool, self.next, self.best, self.t0, self.eps = to, every, n, pool, 0, -1e9, time.time(), []

    def _on_step(self) -> bool:
        self.eps += [(i["ok"], i["t"]) for i in self.locals["infos"] if "ok" in i]
        return True

    def _on_rollout_start(self) -> None:
        if self.num_timesteps < self.next:
            return
        self.next += self.every
        self.score()

    def score(self) -> None:
        net = numbers(self.model.policy)
        got = self.pool.map(play, [(net, VALID + i) for i in range(self.n)], chunksize=4)
        ok, t = np.array([g[0] for g in got]), np.array([g[1] for g in got])
        row = {"steps": self.num_timesteps, "ok": round(float(ok.mean()), 4), "t": round(float(t[ok].mean()), 1) if ok.any() else None, "n": round(float(np.mean([g[2] for g in got])), 1),
               "std": round(float(self.model.policy.log_std.detach().exp().mean()), 3), "train_ok": round(float(np.mean([e[0] for e in self.eps[-500:]])), 3) if self.eps else None, "s": round(time.time() - self.t0)}
        print(json.dumps(row), flush=True)
        with (self.to / "curve.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        value = ok.mean() * 100 - (t[ok].mean() if ok.any() else 240)       # 고르는 기준: 성공률 1%p와 1초를 같게 본다
        if value > self.best:
            self.best = value
            self.model.save(self.to / "best")


def run(a) -> None:
    to = ROOT / "logs/rl/plug" / a.name
    to.mkdir(parents=True)                                     # 있으면 멈춘다. 전의 결과를 덮어쓰지 않는다
    (to / "args.json").write_text(json.dumps(vars(a), indent=1), encoding="utf-8")
    pool, envs = mp.get_context("forkserver").Pool(a.workers, _start), Envs(a.workers, a.each, a.seed)
    torch.set_num_threads(4)
    model = PPO("MlpPolicy", envs, n_steps=16, batch_size=320, n_epochs=8, gamma=0.98, gae_lambda=0.95, learning_rate=a.lr, ent_coef=a.ent, seed=a.seed, device="cpu",
                policy_kwargs={"net_arch": [128, 128], "log_std_init": a.std})
    watch = Watch(to, a.every, a.valid, pool)
    model.learn(a.steps, callback=watch)
    watch.score()
    model.save(to / "model")
    envs.close()
    pool.terminate()
