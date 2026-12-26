"""화면 시선 보정: 눈 특징 → 화면 좌표(0~1). numpy만 쓴다.

gaze_ui/web/app.py의 drop_outliers, Mapper, 실패 기준을 필요한 만큼 옮겼다.
저장하는 것은 숫자(눈 특징과 점 좌표)뿐이다. 영상도 pickle도 쓰지 않는다.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

KEEP = 0.8               # 한 점에서 중앙값에 가까운 80%만 쓴다 (곁눈질, 반쯤 감은 눈 버리기)
HEAD_COLS, HEAD_WEIGHT = 6, 2.0      # eyetrax 특징 끝 6칸은 머리 자세
ALPHA = 1.0
MIN_POINTS, MIN_SAMPLES = 8, 60
NOT_ENOUGH = "얼굴이 잘 안 잡혔어요. 밝은 곳에서 다시 해 주세요"


def drop_outliers(F: np.ndarray) -> np.ndarray:
    if len(F) < 10:
        return F
    dist = np.linalg.norm(F - np.median(F, axis=0), axis=1)
    return F[np.argsort(dist)[:int(len(F) * KEEP)]]


class Ridge:
    def __init__(self, X: np.ndarray, Y: np.ndarray):
        self.mean, std = X.mean(axis=0), X.std(axis=0)
        self.scale = np.where(std > 0, std, 1.0)
        self.w = np.ones(X.shape[1])
        self.w[-HEAD_COLS:] = HEAD_WEIGHT
        Z = (X - self.mean) / self.scale * self.w
        Zc = Z - Z.mean(axis=0)
        self.coef = np.linalg.solve(Zc.T @ Zc + ALPHA * np.eye(Z.shape[1]), Zc.T @ (Y - Y.mean(axis=0)))
        self.intercept = Y.mean(axis=0) - Z.mean(axis=0) @ self.coef

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.scale * self.w @ self.coef + self.intercept


class Calibration:
    def __init__(self, path: Path, version: int):
        self.path, self.version = Path(path), version
        self.model, self.at, self.groups = None, "", []
        try:
            with np.load(self.path, allow_pickle=False) as d:
                if int(d["ver"]) == version:
                    self.model, self.at = Ridge(d["X"], d["Y"]), str(d["at"])
        except FileNotFoundError:
            pass
        except Exception as e:
            print("저장된 보정을 못 읽었어요. 다시 맞춰 주세요:", e, flush=True)

    def start(self) -> None:
        self.groups = []

    def add(self, xy, feats) -> int:
        if len(feats):
            self.groups.append((tuple(xy), np.asarray(feats, float)))
        return len(feats)

    def finish(self) -> dict:
        kept = [(xy, drop_outliers(F)) for xy, F in self.groups]
        self.groups = []
        if len(kept) < MIN_POINTS or sum(len(F) for _, F in kept) < MIN_SAMPLES:
            return {"ok": False, "msg": NOT_ENOUGH}
        X = np.vstack([F for _, F in kept])
        Y = np.vstack([np.tile(xy, (len(F), 1)) for xy, F in kept])
        self.model, self.at = Ridge(X, Y), time.strftime("%Y-%m-%d %H:%M")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.path, X=X, Y=Y, ver=self.version, at=self.at)
        err = float(np.mean(np.linalg.norm(self.model.predict(X) - Y, axis=1)))
        return {"ok": True, "err_pct": round(err * 100, 1)}

    def predict(self, feat):
        if self.model is None:
            return None
        x, y = self.model.predict(np.asarray(feat, float)[None])[0]
        return float(x), float(y)

    def reset(self) -> None:
        self.path.unlink(missing_ok=True)
        self.model, self.at, self.groups = None, "", []
