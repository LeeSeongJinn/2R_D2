"""녹화 한 회에서 '갑 위에서 옆으로 벗어났다가 고쳐 가는 장면'을 만든다. 이 스크립트는 로봇을 움직이지 않는다.

녹화의 갑 위 장면은 모두 티슈 바로 위라서, 배운 모델은 갑이 옆에 보여도 고치지 않았다 (2026-12-24: 사진을 3cm 밀어도 답이 0~7%만 따라감).
사진은 바닥과 갑 윗면을 평면으로 보고 카메라가 옆으로 옮겨 간 것처럼 다시 그린다. 새로 보이는 가장자리는 같은 회의 앞선 사진들로 채운다:
한 색으로 채우면 모델이 티슈 대신 그 자국을 보고 방향을 맞힐 수 있다.
"""
import json
from pathlib import Path

import numpy as np

from convert import ROOT, _frame, frame_moves, moving_rows


class Scene:
    """한 회의 사진들과 카메라 자세. 갑 자리는 깊이로 잰다."""

    def __init__(self, d: Path, c: dict):
        import cv2
        self.c, self.wh = c, tuple(c["image_wh"])
        rows = [json.loads(x) for x in (d / "synced.jsonl").read_text(encoding="utf-8").splitlines()]
        files, deep = sorted((d / "frames").glob("*.jpg")), sorted((d / "depth").glob("*.png"))
        self.at = {r["i"]: k for k, r in enumerate(rows)}
        self.files, self.deep, self.cache, self.cv2 = files, deep, {}, cv2
        self.rows = moving_rows(rows, c)
        self.shut = next(k for k, r in enumerate(self.rows) if r["grip_cmd"] == "close")
        k = np.array(json.loads((d / "meta.json").read_text(encoding="utf-8"))["camera_K"])
        self.k = np.diag([self.wh[0] / 848, self.wh[1] / 480, 1.0]) @ k
        self.k_full = k
        self.hand = np.load(ROOT / "ros2_ws/src/bedside_robot/handover/config/flange_to_cam.npy")
        self.tip = [_frame(np.radians(r["joint"])) for r in self.rows]

    def image(self, i: int) -> np.ndarray:
        if i not in self.cache:
            im = self.cv2.imread(str(self.files[self.at[self.rows[i]["i"]]]))
            self.cache[i] = self.cv2.resize(im, self.wh, interpolation=self.cv2.INTER_AREA)
        return self.cache[i]

    def camera(self, i: int, off=(0, 0)) -> tuple:
        p, r = self.tip[i]
        return p - r[:, 2] * 0.213 + r @ self.hand[:3, 3] / 1000 + np.array([*off, 0.0]), r @ self.hand[:3, :3]

    def box(self):
        """갑이 다 보이는 앞선 장면에서 잰 갑 윗면 네 모서리(m). 갑은 닫기 전까지 움직이지 않는다. 못 재면 None."""
        for i in range(self.shut - 4, 0, -3):
            if (b := self._box(i)) is not None:
                return b
        return None

    def _box(self, i: int):
        z = self.cv2.imread(str(self.deep[self.at[self.rows[i]["i"]]]), -1)[::4, ::4].astype(float) / 1000
        v, u = np.mgrid[0:480:4, 0:848:4]
        at, r = self.camera(i)
        k = self.k_full
        p = np.stack([(u - k[0][2]) / k[0][0] * z, (v - k[1][2]) / k[1][1] * z, z], -1) @ r.T + at
        h = self.c["fix"]["box_z"]
        ok = ((z > 0.1) & (abs(p[..., 2] - h) < 0.015)).astype(np.uint8)
        n, lab, st, _ = self.cv2.connectedComponentsWithStats(ok, connectivity=8)
        if n < 2:
            return None
        pts = (p[lab == 1 + int(np.argmax(st[1:, 4]))][:, :2] * 1000).astype(np.float32)
        rect = self.cv2.minAreaRect(pts)
        return self.cv2.boxPoints(rect) / 1000 if min(rect[1]) > 105 and max(rect[1]) < 135 else None

    def draw(self, i: int, off, box) -> np.ndarray:
        """장면 i에서 카메라만 옆으로 off(m)만큼 옮겨 간 것처럼 그린 사진 (BGR)."""
        cv2, f, (w, h) = self.cv2, self.c["fix"], self.wh
        at, r = self.camera(i, off)
        v, u = np.mgrid[0:h, 0:w]
        ray = np.stack([(u - self.k[0, 2]) / self.k[0, 0], (v - self.k[1, 2]) / self.k[1, 1], np.ones((h, w))], -1) @ r.T
        top, low = (at + ray * ((z - at[2]) / ray[..., 2])[..., None] for z in (f["box_z"], f["table_z"]))
        on_top = _inside(top, box)
        p = np.where(on_top[..., None], top, low)
        wide = box.mean(0) + (box - box.mean(0)) * 1.08          # 갑 옆면과 모서리까지 넉넉히
        out, todo = np.zeros((h, w, 3), np.uint8), np.ones((h, w), bool)
        for s in [i] + [j for j in range(i - 3, max(-1, i - 60), -4)]:
            a, rs = self.camera(s)
            q = (p - a) @ rs
            x, y = (self.k[n, n] * q[..., n] / np.maximum(q[..., 2], 1e-3) + self.k[n, 2] for n in (0, 1))
            up = a + (p - a) * ((f["box_z"] - a[2]) / (p[..., 2] - a[2]))[..., None]
            seen = on_top | ~_inside(up, wide)                   # 그 사진에서 갑에 가려져 있던 바닥은 쓰지 않는다 (갑이 두 겹으로 보인다)
            ok = todo & seen & (q[..., 2] > 0.05) & (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
            if ok.any():
                out[ok] = cv2.remap(self.image(s), x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)[ok]
                todo &= ~ok
            if not todo.any():
                break
        if todo.any():                                      # 어디에도 없던 곳은 주변 색으로 메운다
            out = cv2.inpaint(out, todo.astype(np.uint8), 3, cv2.INPAINT_TELEA) if todo.mean() < 0.05 else np.where(todo[..., None], np.median(out[~todo], 0).astype(np.uint8), out)
        self.missing = float(todo.mean())
        return out


def _inside(p, box):
    e = np.roll(box, -1, 0) - box
    side = np.stack([e[j, 0] * (p[..., 1] - box[j, 1]) - e[j, 1] * (p[..., 0] - box[j, 0]) for j in range(4)])
    return (side >= 0).all(0) | (side <= 0).all(0)


def places(s: Scene, c: dict) -> list:
    """벗어난 장면을 만들 수 있는 때: 닫기 전, 정한 높이, 그리퍼가 수직."""
    f = c["fix"]
    return [i for i in range(10, s.shut - 3) if f["z"][0] <= s.tip[i][0][2] <= f["z"][1] and -s.tip[i][1][2, 2] > np.cos(np.radians(f["tilt_deg"]))]


def make(d: Path, c: dict, seed: int):
    """(사진 RGB들, 상태들, 답들)을 fix.per_episode번 낸다."""
    s, f, rng = Scene(d, c), c["fix"], np.random.default_rng(seed)
    can, box = places(s, c), s.box()
    for _ in range(f["per_episode"] if can and box is not None else 0):
        i = int(rng.choice(can))
        a, far, n = rng.uniform(0, 2 * np.pi), f["off_max"] * np.sqrt(rng.uniform(0.04, 1)), int(rng.integers(f["steps"][0], f["steps"][1] + 1))
        t = 1 - np.arange(n) / n
        offs = (far * np.array([np.cos(a), np.sin(a)]))[None] * (t * t * (3 - 2 * t))[:, None]
        rest = list(range(i, min(len(s.rows), s.shut + f["after_close"])))
        ims = [s.draw(i, o, box) for o in offs] + [s.image(j) for j in rest]
        tips = [(s.tip[i][0] + np.array([*o, 0.0]), s.tip[i][1]) for o in offs] + [s.tip[j] for j in rest]
        shut = [False] * n + [s.rows[j]["grip_cmd"] == "close" for j in rest]
        state = np.array([[float(x), float(not x)] for x in shut], np.float32)
        act = np.c_[frame_moves(tips), [float(not x) for x in shut[1:] + shut[-1:]]].astype(np.float32)
        yield [s.cv2.cvtColor(x, s.cv2.COLOR_BGR2RGB) for x in ims], state, act
