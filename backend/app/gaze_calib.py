"""화면 시선 보정: 눈 특징 → 화면 좌표(0~1). numpy만 쓴다.

gaze_ui/web/app.py의 drop_outliers, Mapper, 실패 기준을 필요한 만큼 옮겼다.
저장하는 것은 숫자(눈 특징과 점 좌표)뿐이다. 영상도 pickle도 쓰지 않는다.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

KEEP = 0.8               # 한 점에서 중앙값에 가까운 80%만 쓴다 (곁눈질, 반쯤 감은 눈 버리기)
ALPHA = 1.0
MIN_POINTS, MIN_SAMPLES = 8, 60
NOT_ENOUGH = "얼굴이 잘 안 잡혔어요. 밝은 곳에서 다시 해 주세요"


def drop_outliers(F: np.ndarray) -> np.ndarray:
    if len(F) < 10:
        return F
    dist = np.linalg.norm(F - np.median(F, axis=0), axis=1)
    return F[np.argsort(dist)[:int(len(F) * KEEP)]]


class Ridge:
    def __init__(self, X: np.ndarray, Y: np.ndarray, weights=np.ones):
        self.mean, std = X.mean(axis=0), X.std(axis=0)
        self.scale = np.where(std > 0, std, 1.0)
        self.w = np.asarray(weights(X.shape[1]), float)
        Z = (X - self.mean) / self.scale * self.w
        Zc = Z - Z.mean(axis=0)
        self.coef = np.linalg.solve(Zc.T @ Zc + ALPHA * np.eye(Z.shape[1]), Zc.T @ (Y - Y.mean(axis=0)))
        self.intercept = Y.mean(axis=0) - Z.mean(axis=0) @ self.coef

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.scale * self.w @ self.coef + self.intercept


def miss(X: np.ndarray, Y: np.ndarray, weights=np.ones) -> np.ndarray:
    """점 하나씩 빼고 배워 그 점을 맞혔을 때 빗나간 거리의 중앙값 (가로, 세로). 배운 점에서의 오차는 실제보다 훨씬 작게 나온다."""
    off = []
    for xy in np.unique(Y, axis=0):
        out = (Y == xy).all(axis=1)
        off.append(np.abs(np.median(Ridge(X[~out], Y[~out], weights).predict(X[out]), axis=0) - xy))
    return np.median(off, axis=0)


class Calibration:
    def __init__(self, path: Path, version: int, weights=np.ones):
        """weights: 특징 칸 수 → 칸마다의 가중치 (시선 엔진이 정한다)."""
        self.path, self.version, self.weights = Path(path), version, weights
        self.model, self.at, self.groups = None, "", []
        try:
            with np.load(self.path, allow_pickle=False) as d:
                if int(d["ver"]) == version:
                    self.model, self.at = Ridge(d["X"], d["Y"], self.weights), str(d["at"])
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
        self.model, self.at = Ridge(X, Y, self.weights), time.strftime("%Y-%m-%d %H:%M")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.path, X=X, Y=Y, ver=self.version, at=self.at)
        err = float(np.mean(np.linalg.norm(self.model.predict(X) - Y, axis=1)))
        x, y = miss(X, Y, self.weights) * 100
        return {"ok": True, "err_pct": round(err * 100, 1), "miss_x": round(float(x), 1), "miss_y": round(float(y), 1)}

    def predict(self, feat):
        if self.model is None:
            return None
        x, y = self.model.predict(np.asarray(feat, float)[None])[0]
        return float(x), float(y)

    def reset(self) -> None:
        self.path.unlink(missing_ok=True)
        self.model, self.at, self.groups = None, "", []
