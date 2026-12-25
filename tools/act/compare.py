"""ACT와 SmolVLA를 같은 장면, 같은 자로 비교한다. 이 스크립트는 로봇을 움직이지 않는다.
  venvs/smolvla/bin/python tools/act/compare.py --name ACT --out act.json <pretrained_model 폴더>
  venvs/smolvla/bin/python tools/act/compare.py --tune --name SmolVLA --out tune.json <폴더>   답을 다듬는 방법들을 한꺼번에 (모델에는 장면마다 한 번만 묻는다)
  venvs/smolvla/bin/python tools/act/compare.py --speed --name ACT --out act_speed.json <폴더>     답하는 시간과 메모리 (GPU가 놀 때만)
녹화 사진을 보여 주고 잰 값이다. 실제 성공률이 아니다. 안 배운 회는 5회뿐이라 작은 차이는 뜻이 없다.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert import ROOT, _frame, _links, settings, vectors  # noqa: E402

for p in ("bedside_core", "bedside_robot"):
    sys.path.insert(0, str(ROOT / "ros2_ws/src" / p))
SEEDS = 3
MANY = 8                # 평균 낼 때 받는 답의 수
WAYS = {"그대로": (1, 0, False), "0에서 시작": (1, 0, True), "평균8": (MANY, 0, False), "고르기15": (1, 15, False), "0+고르기15": (1, 15, True), "평균8+고르기15": (MANY, 15, False)}
HOVER = 0.38            # 손끝이 이 높이까지 내려온 때를 '갑 위에 도착'으로 본다 (깊이로 재는 높이 0.33~0.47 안)


def tips(path):
    return np.array([_frame(np.radians(v[:6]))[0] for v in path])


def mm(v):
    v = np.asarray(v, float)
    return {"n": len(v), "mid": round(float(np.median(v)), 1), "p95": round(float(np.percentile(v, 95)), 1), "max": round(float(v.max()), 1)} if len(v) else {"n": 0}


def episode(c, sp, e):
    import cv2
    d = ROOT / sp["source"][e].get("raw", c["raw"]) / sp["source"][e]["name"]
    rows = [json.loads(x) for x in (d / "synced.jsonl").read_text(encoding="utf-8").splitlines()]
    rows, files = [rows[i] for i in sp["source"][e]["frames"]], [sorted((d / "frames").glob("*.jpg"))[i] for i in sp["source"][e]["frames"]]
    state, act = vectors(rows, c)
    photo = lambda i: cv2.cvtColor(cv2.resize(cv2.imread(str(files[i])), tuple(c["image_wh"]), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)  # noqa: E731
    return d, state, act, photo


class Asked:
    """장면마다 모델에 한 번만 묻고 답을 모두 적어 둔다. way를 바꿔 가며 같은 답으로 비교한다."""

    def __init__(self, net, task, all_ways: bool = False):
        self.all = all_ways            # 다듬는 방법을 모두 비교할 때만 무작위와 0을 둘 다 묻는다
        self.net, self.kind, self.task, self.seen, self.way = net, net.kind, task, {}, (1, 0, False)

    def save(self, path) -> None:
        np.savez_compressed(path, **{f"{i}|{k!r}|{j}": x for i, (k, v) in enumerate(self.seen.items()) for j, x in enumerate(v) if x is not None})

    def load(self, path) -> None:
        import ast
        for name, x in np.load(path).items():
            _, k, j = name.split("|")
            self.seen.setdefault(ast.literal_eval(k), [None, None])[int(j)] = x

    def __call__(self, key, im, state, seed: int = 0):
        from policies import combine
        many, smooth, zero = self.way
        if key not in self.seen:
            n = 1 if self.kind == "act" else SEEDS * MANY
            smol = self.kind != "act"
            self.seen[key] = (self.net.answers(im(), state, self.task, n) if self.all or not (smol and zero) else None,
                              self.net.answers(im(), state, self.task, 1, zero=True) if smol and (self.all or zero) else None)
        got, still = self.seen[key]
        return combine(still if zero else got[seed * MANY: seed * MANY + many], smooth)


def quality(net, c, sp, which, robot) -> dict:
    from bedside_core.safety import joint_path as jp
    from bedside_robot.act_run import plan
    r = {k: [] for k in ("home", "arrive", "shift", "j1", "j5", "close1", "close2", "close4", "late", "spread", "shake", "sent", "fast")}
    far = ask = ok = 0
    why = {}
    for e in which:
        d, state, act, photo = episode(c, sp, e)
        s = int(np.argmax(act[:, 6] < 0.5))
        true, goal = tips(act), tips(act[s:s + 1])[0]
        for i in sorted({*range(0, s, 8), *(s - b for b in (10, 20, 40) if s >= b)}):
            got = []
            z = _frame(np.radians(state[i][:6]))[0][2]
            for seed in range(SEEDS if net.kind != "act" and not net.way[2] else 1):
                a = net((e, i), lambda: photo(i), state[i], seed)
                t = tips(a)
                got.append(t)
                n = min(len(a), len(act) - i)
                err = np.abs(a[:n, :6] - act[i:i + n, :6]).max(1)
                r["j1"].append(err[min(9, n - 1)])
                if n == len(a):
                    r["j5"].append(err[-1])
                if s - i in (10, 20, 40) and s - i < len(a):
                    r[f"close{(s - i) // 10}"].append(np.linalg.norm((t[s - i] - goal)[:2]) * 1000)
                shut = np.flatnonzero(a[:, 6] < 0.5)
                if len(shut) and s - i < len(a) - 5:
                    r["late"].append(abs(shut[0] - (s - i)) / c["fps"])
                low = np.flatnonzero(t[:, 2] < HOVER)
                if z > HOVER + 0.02 and len(low):                # 아직 높은 곳: 갑 위에 도착할 때 옆으로 얼마나 빗나가나
                    ref = true[i + int(np.flatnonzero(true[i:, 2] < HOVER)[0])]            # 시연이 같은 높이를 지난 자리 (이때 시연도 아직 옆으로 가는 중)
                    r["home" if i == 0 else "arrive"].append(np.linalg.norm((t[low[0]] - ref)[:2]) * 1000)
                    miss = np.linalg.norm((t[low[0]] - goal)[:2]) * 1000                      # 여기서 깊이로 재면 옆으로 옮겨야 하는 거리
                    r["shift"].append(miss)
                    far += miss > robot["aim"]["shift_max"] * 1000
                r["shake"].append(np.linalg.norm(np.diff(t[:45], 2, axis=0), axis=1).mean() * 1000)
                if z >= robot["aim"]["turn_z"]:
                    q = np.radians(state[i][:6]).astype(float)
                    pts = plan(np.radians(a[:, :6]), a[:, 6], q, False, robot, robot["aim"]["turn_z"])[0]
                    if len(pts):
                        ask += 1
                        if len(pts) > 2:                         # 로봇이 실제로 지나는 점들(5장마다)의 꺾임. 휘어 가는 길이면 0이 아니다
                            r["sent"].append(np.linalg.norm(np.diff(tips(np.degrees(pts)), 2, axis=0), axis=1).mean() * 1000)
                        bad = jp.check(q, pts, robot["limits"])
                        if not bad:
                            pts = jp.even(q, pts, robot["limits"], robot["speed"])
                            bad = jp.check(q, pts, robot["limits"])
                        ok += not bad
                        if bad:
                            why[bad.split(" (")[0]] = why.get(bad.split(" (")[0], 0) + 1
                            continue
                        v = np.linalg.norm(np.diff(tips(np.degrees([q, *pts])), axis=0), axis=1)
                        r["fast"].append(v.sum() / jp.duration(q, pts, robot["limits"], robot["speed"]) * 1000)
            if len(got) > 1:
                g = np.array(got)[:, 44]
                r["spread"].append(np.linalg.norm(g - g.mean(0), axis=1).max() * 1000)
    return {**{k: mm(v) for k, v in r.items()}, "far": int(far), "paths": ask, "paths_ok": ok, "why": why}


def recover(net, c, sp, which) -> dict:
    """갑 위에서 3cm 벗어난 합성 장면: 얼마나 되돌아오나 (100%면 제자리)."""
    import cv2
    from bedside_core.safety.joint_path import line
    from offsets import Scene, places
    back, left = [], []
    for e in which:
        d = ROOT / c["raw"] / sp["source"][e]["name"]
        sc = Scene(d, c)
        can, box, st = places(sc, c), sc.box(), vectors(sc.rows, c)[0]
        for i in can[:: max(1, len(can) // 3)][:3]:
            q = np.radians(sc.rows[i]["joint"])
            for a in np.arange(4) * np.pi / 2 + 0.4:
                off = 0.03 * np.array([np.cos(a), np.sin(a)])
                q2 = line(q, _frame(q)[0] + np.r_[off, 0], _links())
                if q2 is None:
                    continue
                y = net((e, i, float(a)), lambda: cv2.cvtColor(sc.draw(i, off, box), cv2.COLOR_BGR2RGB), np.float32([*np.degrees(q2[-1]), st[i][6]]))
                shut = np.flatnonzero(y[:, 6] < 0.5)
                miss = (tips(y)[int(shut[0]) if len(shut) else -1] - sc.tip[sc.shut][0])[:2]
                left.append(np.linalg.norm(miss) * 1000)
                back.append(100 * (1 - miss @ off / (off @ off)))
    return {"back_percent": mm(back), "left_mm": mm(left)}


def speed(net, path, c, sp) -> dict:
    t = net.torch
    _, state, _, photo = episode(c, sp, sp["val"][0])
    im = photo(0)
    first = time.perf_counter()
    net(im, state[0], c["task"])
    first = time.perf_counter() - first
    for _ in range(5):
        net(im, state[0], c["task"])
    t.cuda.reset_peak_memory_stats()
    ms = []
    for i in range(100):
        a = time.perf_counter()
        net(im, state[0], c["task"], i)
        ms.append((time.perf_counter() - a) * 1000)
    ps = list(net.net.parameters())
    return {"first_ms": round(first * 1000), "ms": mm(ms), "infer_mem_mb": round(t.cuda.max_memory_allocated() / 2**20),
            "params_m": round(sum(p.numel() for p in ps) / 1e6, 1), "file_mb": round((Path(path) / "model.safetensors").stat().st_size / 2**20)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--zero", action="store_true", help="무작위 대신 0에서 시작 (늘 같은 답)")
    ap.add_argument("--many", type=int, default=1, help="답을 이만큼 받아 평균")
    ap.add_argument("--smooth", type=int, default=0, help="길을 이만큼의 장씩 고르기 (홀수)")
    a = ap.parse_args()
    import torch
    import yaml
    from policies import Net
    torch.set_num_threads(2)
    c = settings()
    sp = json.loads((ROOT / c["out"] / "split.json").read_text(encoding="utf-8"))
    robot = yaml.safe_load((ROOT / "ros2_ws/src/bedside_robot/config/act.yaml").read_text(encoding="utf-8"))
    net = Net(a.path, a.many, a.smooth, a.zero)
    if a.speed:
        out = speed(net, a.path, c, sp)
    else:
        asked, out, kept = Asked(net, c["task"], a.tune), {}, a.out.with_suffix(".npz")
        if a.tune and kept.exists():
            asked.load(kept)
        for name, way in (WAYS if a.tune else {"": (min(a.many, MANY), a.smooth, a.zero)}).items():
            asked.way = way
            one = {"val": quality(asked, c, sp, sp["val"], robot), "train": quality(asked, c, sp, sp["train"][::9], robot)}
            if not a.tune:
                one["val_3cm"] = recover(asked, c, sp, sp["val"])
            out = {**out, name: one} if a.tune else one
            if a.tune and not kept.exists():
                asked.save(kept)
            print(name, "끝", flush=True)
    out = {"name": a.name, "kind": net.kind, "path": a.path, "many": a.many, "smooth": a.smooth, **out}
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
