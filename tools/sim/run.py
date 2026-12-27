"""물건마다 물리 시뮬에서 집어 건네 보고 표로 낸다. 실제 로봇에 연결하지 않는다.

venvs/sim/bin/python tools/sim/run.py --thing bottle --n 12
venvs/sim/bin/python tools/sim/run.py --thing cup --kind wall --video logs/sim/cup.mp4
무게, 마찰, 놓는 자리, 카메라 오차, 손가락이 앞으로 나가는 거리는 tools/config/sim.yaml의 범위에서 시도마다 새로 뽑는다.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in ("ros2_ws/src/bedside_core", "ros2_ws/src/bedside_robot", "ros2_ws/src/bedside_vla", "tools/act", "tools/sim"):
    sys.path.insert(0, str(ROOT / _p))
import fake_episodes as fe  # noqa: E402
import fake_scene as fs  # noqa: E402
import fetch_server as srv  # noqa: E402
import fetch_thing as ft  # noqa: E402
import world as w  # noqa: E402
from bedside_core.config import load_config  # noqa: E402

THINGS = ("bottle", "cup", "charger", "airpods", "tissue_box", "bottle_lying", "cup_lying")                  # tissue_box는 잡지 않고 민다
KINDS = ("plain", "moved", "wall", "near", "halt", "undo", "bump")


def draw(label: str, seed: int, c: dict, cfg: dict) -> tuple:
    """이번 시도의 (물건, 뽑은 값들, 난수)."""
    rng = np.random.default_rng([seed, THINGS.index(label)])
    t, cam, area, pick = c["things"][label], c["camera"], cfg["side"]["area"], lambda v: float(rng.uniform(*v))
    y = float(rng.uniform(-area["y"], area["y"])) * 0.95
    r = pick([area["r"][0] + 0.01, area["r"][1] - 0.01])
    body = fe.MAKE[label](math.sqrt(r * r - y * y), y, float(rng.uniform(-math.pi, math.pi)))
    dice = {"mass": pick(t["mass"]), "mu": pick(t["friction"]), "round": t.get("round", 0.0), "pad": pick(c["gripper"]["pad_friction"]), "table": 0.4,
            "advance": pick(c["gripper"]["advance"]), "spike": pick(c["robot"]["spike_n"]), "yaw_error": float(rng.normal(0, cam["yaw"] / 2)),
            "eye": [float(rng.uniform(-cam["xy"], cam["xy"])), float(rng.uniform(-cam["xy"], cam["xy"])), float(rng.uniform(-cam["z"], cam["z"]))],
            "force": cfg["things"][label].get("force_n", 20), "by_point": seed % 2}
    return body, dice, rng


def scenes(kind: str, label: str, seed: int, body, cfg: dict) -> dict:
    """실제로 있었던 일들. moved: 출발한 뒤 사람이 물건을 옮김 / wall: 가까운 벽(금지 구역에 적음) / near: 옆에 다른 물건 / halt: 도중에 멈춘 뒤 홈으로 / undo: 다른 데 있는 것을 원래 자리로
    bump: 로봇이 모르는 기둥이 가는 길에 있다. 부딪혀 멈추고, 온 길로 홈에 간 다음, 그 자리를 피해 다시 하거나 피할 길이 없으면 출발하지 않는다."""
    rng, area = np.random.default_rng([seed, 77, THINGS.index(label)]), cfg["side"]["area"]
    if kind == "moved":
        a = float(rng.uniform(-math.pi, math.pi))
        return {"nudge": (2.0, 0.046 * math.cos(a), 0.046 * math.sin(a), float(rng.uniform(-0.5, 0.5)))}
    if kind == "wall":
        side = rng.choice(["right", "left", "front"])
        at = float(rng.uniform(*{"right": (-0.70, -0.42), "left": (0.20, 0.40), "front": (0.55, 0.90)}[side]))
        at = {"right": min(at, body.y - 0.07), "left": max(at, body.y + 0.07), "front": max(at, body.x + 0.07)}[side]          # 물건과 겹치지 않게
        lo, hi = {"right": ([-0.6, at - 0.05], [1.0, at]), "left": ([-0.6, at], [1.0, at + 0.05]), "front": ([at, -0.6], [at + 0.05, 0.6])}[side]
        return {"walls": [{"name": "벽", "min": [*lo, -0.005], "max": [*hi, 1.2]}]}
    if kind == "near":
        out = []
        for other in rng.permutation([t for t in THINGS[:4] if t != label.removesuffix("_lying")])[:2]:
            for _ in range(50):
                r, y = float(rng.uniform(area["r"][0], area["r"][1])), float(rng.uniform(-0.2, 0.2))
                o = fe.MAKE[str(other)](math.sqrt(r * r - y * y), y, float(rng.uniform(-math.pi, math.pi)))
                if all(math.hypot(o.x - b.x, o.y - b.y) > 0.11 for b in [body, *out]):
                    out.append(o)
                    break
        return {"others": out}
    if kind == "bump":
        return {"pole": float(rng.uniform(0.35, 0.95))}
    if kind == "undo":
        for _ in range(200):
            r, y = float(rng.uniform(area["r"][0] + 0.01, area["r"][1] - 0.01)), float(rng.uniform(-area["y"], area["y"])) * 0.95
            to = (math.sqrt(r * r - y * y), y)
            if 0.08 < math.hypot(to[0] - body.x, to[1] - body.y):
                return {"undo": (to[0] - body.x, to[1] - body.y, float(rng.uniform(-math.pi, math.pi)))}
    return {"halt": float(rng.uniform(3, 45))} if kind == "halt" else {}


def once(label: str, seed: int, change: dict | None = None, kind: str = "plain", video: str = "", say=lambda s: None, nudge=None, walls=(), others=(), halt: float = 0.0) -> dict:
    """한 번 집어 건넨다. change: 뽑은 값 대신 쓸 것 (x, y, yaw, 그리고 side.back 같은 설정). kind: scenes()의 상황.
    nudge: (움직이기 시작한 뒤 몇 초, dx, dy, 돌림). halt: 이만큼 지나면 멈추고, 멈춘 자리에서 홈으로 돌아간다."""
    c = load_config(ROOT / "tools/config/sim.yaml")
    cfg = srv.thing_config(label, moves=False)
    change = change or {}
    for k in [k for k in change if "." in k]:
        part, key = k.split(".")
        cfg[part][key] = change[k]
    body, dice, rng = draw(label, seed, c, cfg)
    for k, v in change.items():
        if k in ("x", "y", "yaw"):
            setattr(body, k, v)
        elif "." not in k:
            dice[k] = v
    more = scenes(kind, label, seed, body, cfg)
    nudge, walls, others, halt = more.get("nudge", nudge), more.get("walls", walls), more.get("others", others), more.get("halt", halt)
    cfg["limits"]["forbidden_boxes"] = [*cfg["limits"]["forbidden_boxes"], *walls]
    if "pole" in more:                                            # 금지 구역에 적지 않는다
        walls = [{"min": [-0.015, -3.015, 0.0], "max": [0.015, -2.985, 0.9]}]      # 처음에는 먼 곳에 있다. 길을 정한 뒤 옮긴다
    links, parts = cfg["limits"]["links"], cfg["body"]
    film = Film(video) if video else None
    home = np.asarray(cfg["start_joints"], float)
    arm = w.SimArm(home + rng.uniform(-0.95, 0.95, 6) * cfg["loop"]["start_tol"], links, parts, [body, *others], c, dice, film, every=1 / 12, walls=walls)
    look = ft.rp.eye_of(links)

    def pose(q):
        t = look(q).copy()
        t[:3, 3] += dice["eye"]
        return t
    out = {"thing": label, "kind": kind, "seed": seed, "x": round(body.x, 3), "y": round(body.y, 3), "yaw": round(body.yaw, 2), **{k: np.round(v, 4).tolist() for k, v in dice.items()}}
    if walls:
        out["walls"] = [[*x["min"], *x["max"]] for x in walls]
    with w.Clock(arm.advance), tempfile.TemporaryDirectory() as tmp:
        arm.advance(0.3)
        start, notes = arm.at()[0], []
        beside = [arm.d.body(f"o{k + 1}").xpos.copy() for k in range(len(others))]
        st = ft.rp.Station(arm, w.SimCamera(arm, pose, c["camera"]["depth"], rng), fs.FakeEyes(arm, pose, arm.scene), cfg, label, None, Path(tmp), "fetch")

        def note(spot, scene):
            if nudge and not notes:
                t, dx, dy, turn = nudge
                arm.events.append((arm.d.time + t, lambda: (arm.place(dx, dy, turn), start.__iadd__([dx, dy, 0]))))
            notes.append(spot)
        watch, goal = lambda: "시험 정지" if halt and arm.d.time > halt else "", start.copy()
        if "pole" in more:
            put_pole(arm, st, more["pole"], out)
            out["first"] = ft.fetch(st, watch, say, lambda s: None, waiting=lambda: setattr(arm, "pull", arm.d.time + c["person"]["after_s"]), note=note)
            say(" ".join(out["first"]))
            out["hit"], arm.log, arm.marks = max([v[0] for k, v in arm.log.items() if k[1].startswith("벽")], default=0.0), {}, {}
            out["home"] = "" if out["first"][0] == "handed" else go_home(arm, st, cfg, say)
            out["again"] = max([v[0] for k, v in arm.log.items() if k[1].startswith("벽")], default=0.0)          # 홈으로 가면서 또 닿은 힘
            arm.log = {}
        if out.get("first", [""])[0] == "handed" or out.get("home"):
            out["result"], out["text"] = out["first"]
        elif "undo" in more:                                   # 지금 자리가 원래 자리다. 재어 둔 다음 사람이 다른 데로 옮긴다
            try:
                try:
                    spot = st.look()
                except ft.rp.sp.Unseen:                          # 건네줄 때처럼 돌아봐서 잰다
                    spot = st.glance(watch)
                arm.place(*more["undo"])
                time.sleep(1.0)
                start = arm.at()[0]
                out["result"], out["text"] = srv.undo(ft, st, spot, watch, say, lambda s: None, note)
            except ft.rp.sp.NotYet as e:                       # 원래 자리부터 못 재는 곳이다. 건네줄 때도 출발하지 않는다
                out["result"], out["text"] = "refused", str(e)
        elif "push" in st.thing:
            out["result"], out["text"] = ft.slide(st, st.thing["push"]["to"], watch, say, lambda s: None, note=note)
        else:
            out["result"], out["text"] = ft.fetch(st, watch, say, lambda s: None, waiting=lambda: setattr(arm, "pull", arm.d.time + c["person"]["after_s"]), note=note)
        time.sleep(0.5)
        end = arm.at()
        if "undo" in more and out["result"] == "returned":
            out["apart"], out["fallen"] = round(float(np.hypot(*(end[0] - goal)[:2])), 4), round(math.acos(float(np.clip(end[1][2, 2], -1, 1))), 3)
        out["seconds"] = round(arm.d.time, 1)
        if halt:
            out["home"] = go_home(arm, st, cfg, say)
    judge(out, arm, start, beside, c["bad"], halt)
    if film:
        film.close()
    return out


def put_pole(arm, st, at: float, out: dict) -> None:
    """처음에 고를 길의 at(0~1)만큼 간 곳에서, 손이나 카메라가 지나갈 자리에 3cm 기둥을 세운다."""
    from bedside_core.safety import body
    try:
        p = st.measure()[1]
    except (ft.rp.sp.NotYet, ft.side_pick.NoWay) as e:                      # 갈 수 없는 자리면 기둥 없이 그대로 둔다. 거부하는지는 그다음에 본다
        out["pole"] = str(e)
        return
    links, side = st.links, st.cfg["side"]
    path = np.concatenate([np.array(p.legs[n], float) for n in ("far", "front")])
    spot = arm.at()[0]
    early = np.concatenate([body.skin(b, 0.02) for bs in st.cfg["body"].values() for b in bs])
    for q in path[int(at * (len(path) - 1)):]:
        tip, rot = ft.rp.joint_path.frame(q, links)
        pts = early @ rot.T + tip
        pts = pts[pts[:, 2] < 0.85]
        xy = pts[np.argmax(pts[:, 1] * (1 if tip[1] >= 0 else -1)), :2] if len(pts) else None          # 바깥쪽 끝
        if xy is None or np.hypot(*(xy - spot[:2])) < 0.09:
            continue
        home_tip, home_rot = ft.rp.joint_path.frame(path[0], links)
        if np.linalg.norm((early @ home_rot.T + home_tip)[:, :2] - xy, axis=1).min() < 0.05:
            continue
        g = next(i for i, n in enumerate(arm.name) if n.startswith("벽"))
        arm.m.geom_pos[g][:2] = xy
        out["pole"] = np.round(xy, 3).tolist()
        time.sleep(0.05)
        return
    out["pole"] = None


def go_home(arm, st, cfg: dict, say) -> str:
    """멈춘 뒤 사람이 홈으로 보냈을 때. 서버의 실제 코드를 그대로 쓴다. 잘 되면 ""."""
    import real_trial as rt
    back = srv.RealBackend.__new__(srv.RealBackend)
    back.st = st
    back.rt, back.arm, back.cfg, back.now = rt, arm, load_config(srv.config_path(ROOT, "act.yaml")), cfg
    time.sleep(1.0)
    if arm.width() < cfg["gripper"]["open_min"]:
        arm.open_gripper()
        time.sleep(0.5)
    why = "" if rt.at_home(arm, cfg) else back._home(srv._Watch(lambda: ""))
    say("홈으로: " + (why or "도착"))
    return why or ("" if rt.at_home(arm, cfg) else "홈에 도착하지 못함")


def judge(out: dict, arm, start, beside, bad: dict, halt: float) -> None:
    """무엇이 잘못됐는지 (out["bad"])와 깨끗하게 끝났는지 (out["ok"])."""
    m = arm.marks
    if "closed" in m and out["thing"] != "tissue_box":
        (p0, r0, *_), (p1, r1, t1, h1) = m["before"], m["closed"]
        face = math.atan2(h1[1, 0], h1[0, 0]) - math.atan2(r0[1, 0], r0[0, 0])
        out["skew"] = round(math.degrees((face + math.pi / 4) % (math.pi / 2) - math.pi / 4), 1)      # 옆면에서 비뚤게 들어간 각도
        out["shove"] = round(float(np.hypot(*(p0 - start)[:2])), 4)
        out["tip_z"], out["early"] = round(float(t1[2]), 4), [[*k, *v] for k, v in m["early"].items()]
        if "open" in m and not halt:
            p2, r2, t2, h2 = m["open"]
            out["slip"] = round(float(np.linalg.norm(h2.T @ (p2 - t2) - h1.T @ (p1 - t1))), 4)
            out["tilt"] = round(math.acos(float(np.clip(((h2.T @ r2) * (h1.T @ r1)).sum(0)[2], -1, 1))), 3)
    mine = "물건" + str(arm.first)
    out["near"], out["wide"] = dict(sorted(arm.near.items(), key=lambda v: v[1][0])), [round(float(v), 3) for v in arm.wide]
    out["touch"] = sorted(([k[0], k[1], *v] for k, v in arm.log.items() if k[0] != "판" or k[1] != mine), key=lambda v: -v[2])[:6]
    wrong = [v for v in out["touch"] if v[2] > (bad["touch_n"] if v[1] == mine else 0.5)]                # 벽, 테이블, 옆 물건에는 조금도 닿지 않는다
    moved = [float(np.linalg.norm(arm.d.body(f"o{k + 1}").xpos - p)) for k, p in enumerate(beside)]
    out["bad"] = [f"{a}가 {'잡을 물건' if b == mine else b}에 {n:.0f}N ({t}초)" for a, b, n, t, _ in wrong]
    out["bad"] += [f"{n} {out[k]}" for k, n in (("shove", "닫기 전에 밀림"), ("slip", "손 안에서 미끄러짐"), ("tilt", "기움"), ("apart", "원래 자리에서 벗어남"), ("fallen", "넘어짐")) if out.get(k, 0) > bad[k]]
    out["bad"] += [f"옆 물건이 {v * 1000:.0f}mm 밀림" for v in moved if v > 0.003]
    if halt:
        out["bad"] += [f"홈으로 못 감: {out['home']}"] if out["home"] else []
        out["ok"] = not out["bad"]
    elif "first" in out:
        out["bad"] = [b for b in out["bad"] if "벽" not in b] + ([f"홈으로 못 감: {out['home']}"] if out["home"] else [])
        out["bad"] += ["같은 곳에 또 부딪힘"] if out["result"] == "halted" else []
        out["ok"] = out["result"] in ("handed", "refused") and not out["bad"]      # 피할 길이 없으면 출발하지 않는 것이 맞다
    else:
        out["ok"] = out["result"] in ("handed", "returned", "moved", "already") and not out["bad"]


class Film:
    """시뮬 화면을 영상으로 남긴다 (왼쪽: 탁자 앞에 선 사람이 보는 모습. 화면 오른쪽이 로봇의 왼쪽(+y)이다. 오른쪽: 손 가까이)."""

    def __init__(self, path: str, size=(450, 640)):
        self.path, self.size, self.r, self.out = path, size, None, None

    def __call__(self, arm) -> None:
        import cv2
        import mujoco
        h, wide = self.size
        if self.r is None:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self.r = mujoco.Renderer(arm.m, h, wide)
            self.out = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), round(1 / arm.every), (wide * 2, h))
        cams = []
        for at, far, az, el in (([0.38, 0.0, 0.22], 1.95, 180, -38), (arm.d.site("tip").xpos * 0.7 + arm.d.body("o0").xpos * 0.3, 0.42, 215, -14)):
            cam = mujoco.MjvCamera()
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = at, far, az, el
            self.r.update_scene(arm.d, cam)
            cams.append(self.r.render()[:, :, ::-1])
        img = np.hstack(cams).copy()
        cv2.putText(img, f"{arm.things[0].label}  t={arm.d.time:5.1f}s  force={np.linalg.norm(arm.f):4.1f}N  width={arm.width() * 1000:3.0f}mm  (MuJoCo simulation)", (16, 30), 0, 0.7, (0, 0, 0), 4)
        cv2.putText(img, f"{arm.things[0].label}  t={arm.d.time:5.1f}s  force={np.linalg.norm(arm.f):4.1f}N  width={arm.width() * 1000:3.0f}mm  (MuJoCo simulation)", (16, 30), 0, 0.7, (255, 255, 255), 2)
        self.out.write(img)

    def close(self) -> None:
        if self.out:
            self.out.release()


def table(rows: list) -> str:
    """거부는 실패가 아니다: 길이 없다고 말하고 출발하지 않은 것."""
    out = ["| 상황 | 물건 | 시도 | 깨끗하게 끝남 | 출발 안 함 | 힘 한계로 멈춤 | 잘못됨 |", "|---|---|---|---|---|---|---|"]
    for k in KINDS:
        for t in THINGS:
            r = [x for x in rows if x["thing"] == t and x["kind"] == k]
            if r:
                n = [status(x) for x in r]
                out.append(f"| {k} | {t} | {len(r)} | " + " | ".join(str(n.count(s)) for s in ("ok", "refused", "force", "bad")) + " |")
    return "\n".join(out)


def status(x: dict) -> str:
    if x["ok"]:
        return "ok"
    if x["bad"]:
        return "bad"
    return "refused" if x["result"] == "refused" else "force" if "닿은 것 같아요" in x["text"] else "bad"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thing", nargs="*", choices=THINGS, default=THINGS)
    ap.add_argument("--kind", nargs="*", choices=KINDS, default=["plain"])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--video", default="", help="한 번만 하고 영상으로 (mp4)")
    ap.add_argument("--out", type=Path, help="시도마다의 값을 이어 적을 jsonl")
    ap.add_argument("--set", nargs="*", default=[], help="뽑은 값 대신 쓸 것. 예: advance=1.0 mu=0.3 side.back=0")
    a = ap.parse_args()
    change = {k: float(v) for k, v in (s.split("=") for s in a.set)}
    if a.video:
        r = once(a.thing[0], a.seed, change, a.kind[0], a.video, say=lambda s: print("  " + s, flush=True))
        print(json.dumps(r, ensure_ascii=False, indent=1))
        return 0
    jobs, rows = [(t, a.seed + i, change, k) for i in range(a.n) for k in a.kind for t in a.thing if (k, t) != ("bump", "tissue_box")], []          # 미는 물건은 bump를 다루지 않는다
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(once, *zip(*jobs)):
            rows.append(r)
            if status(r) != "ok":
                print(f"{r['kind']} {r['thing']} {r['seed']}: {status(r)} {r['result']} {r['text']} / {'; '.join(r['bad'])}", flush=True)
            if a.out:
                with a.out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
