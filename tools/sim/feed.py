"""먹여주기를 물리 시뮬에서 처음부터 끝까지 해 보고 표로 낸다. 실제 로봇에 연결하지 않는다.

venvs/sim/bin/python tools/sim/feed.py --n 8                                                  # 표로
MUJOCO_GL=egl venvs/sim/bin/python tools/sim/feed.py --kind plain --video logs/sim/feed.mp4       # 영상으로
진짜 코드: 전체 순서(bedside_robot/feeding), 길, 힘·속도 검사, 손목 카메라로 다가가며 다시 재기(guard), 기다리기(Hold), 화면에 얼굴이 드는지(look.pixel).
가짜: 팔과 그리퍼, 과자의 모양과 무게, 납작한 접시, 사람(움직이는 머리와 몸, 물고 당기기),
카메라 (입 자리는 그때의 참값에 1cm쯤의 오차를 더한 것, 과자는 홈 자세의 손목 카메라에서 깊이 그림을 그려 진짜 찾기 코드(bedside_perception/snack.py)로 찾는다. 얼굴·RF-DETR 사진은 만들지 않는다).
고정 카메라 사람 감시는 넣지 않는다: 과자를 든 손과 입이 31cm라 늘 걸린다 (2026-12-28, 사용자가 손목+얼굴 카메라로 바꾸기로 함).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace as N

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in ("ros2_ws/src/bedside_core", "ros2_ws/src/bedside_robot", "ros2_ws/src/bedside_perception", "ros2_ws/src/bedside_vla", "ros2_ws/src/bedside_gaze", "tools/act", "tools/sim"):
    sys.path.insert(0, str(ROOT / _p))
import fake_scene as fs  # noqa: E402
import fetch_server as srv  # noqa: E402
import world as w  # noqa: E402
from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_gaze.people import spread  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402
from bedside_perception import snack as finding  # noqa: E402
from bedside_robot.feeding import look, path  # noqa: E402
from bedside_robot.feeding.run import Feeder  # noqa: E402

KINDS = {"plain": "앞으로 와서 물고 당긴 뒤 물러남", "stay": "물고 가져간 뒤에도 8초 동안 숙이고 있음", "moved": "가는 도중 머리가 8cm 움직임 → 물러나 접시에 둠", "halt": "아무 때나 정지 → 사람이 확인 → 온 길로 돌아옴",
         "touch": "가는 도중 사람이 앞으로 와서 막음 → 물러나 접시에 둠"}
UP = np.array([0, 0, 1.0])
DEPTH_NOISE = 0.003                            # 손목 D435 깊이의 흔들림 [m] (약 85cm 거리. ★확인: 실물)
BITE_S = 3.0                                   # 서서 기다리기 시작한 뒤 이만큼 지나 물고 당긴다


class FeedArm(w.SimArm):
    """SimArm에 움직이는 사람을 더한 것. human을 주면 10Hz로 사람을 보는 고정 카메라도 흉내 낸다."""

    def __init__(self, *a, mouth, face, human, camera, reach: float, **kw):
        self.mouth, self.face, self.human, self.camera, self.reach = np.array(mouth), np.array(face), human, camera, reach
        self.lean, self.shift, self.away, self.moves, self.seen = 0.0, np.zeros(3), 0.0, [], -1.0
        self.closest = 9.0                     # 서기 전에 과자 끝과 입이 가장 가까웠던 거리
        self.served = False
        super().__init__(*a, **kw)

    @property
    def _last(self):                           # fetch_server.where가 읽는 이름
        return time.monotonic(), self.d.qpos[:6].copy()

    def lips(self) -> np.ndarray:
        return self.mouth + self.shift + self.face * self.lean - self.face * self.away

    def tip(self) -> np.ndarray:
        """과자의 아래 끝 (입 쪽 끝)."""
        o = self.d.body("o0")
        return o.xpos + o.xmat.reshape(3, 3) @ [0, 0, self.high]

    def _person(self, t: float) -> None:
        for m in self.moves:                   # (이름, 언제부터, 몇 초 동안, 어디로)
            k = np.clip((t - m[1]) / m[2], 0, 1)
            if t >= m[1]:
                setattr(self, m[0], m[4] + (np.asarray(m[3]) - m[4]) * k) if len(m) > 4 else m.append(getattr(self, m[0]))
        at, body = self.lips(), self.mouth + self.shift * 0.5 + self.face * (self.lean * 0.6 - self.away)
        self.d.mocap_pos[self.m.body("머리").mocapid[0]] = at - self.face * 0.10 + UP * 0.05
        self.d.mocap_pos[self.m.body("몸").mocapid[0]] = body - self.face * 0.13 - UP * 0.36
        if not self.served:
            self.closest = min(self.closest, float(np.linalg.norm(self.tip() - at)))
        self._bite(t, at)
        if self.human is not None and t - self.seen >= 0.1:
            self.seen, side = t, np.array([-self.face[1], self.face[0], 0])
            sh = [body - self.face * 0.10 + side * s * 0.18 - UP * 0.20 for s in (1, -1)]
            show = lambda pts: [N(x=p[0], y=p[1], z=p[2]) for p in self.camera + spread(np.array(pts) - self.camera, 0.25)]  # noqa: E731
            old = time.time() - 0.15           # 찍혀서 받기까지
            self.human.take(N(valid=True, header=N(frame_id="base_link", stamp=N(sec=int(old), nanosec=int(old % 1 * 1e9))), heads=show([at - self.face * 0.09 + UP * 0.06]),
                              bodies=show([*sh, (sh[0] + sh[1]) / 2]), hands=[]))


    def _bite(self, t: float, at) -> None:
        """물고 사람 쪽(-face)으로 당긴다. 놓으면 과자는 입에 붙어 함께 움직인다."""
        if self.pull is None or t < self.pull:
            return
        if self.held_at is not None:
            self.mouthful = self.mouthful if getattr(self, "mouthful", None) is not None else self.held_at - at
            x, v = self.d.body("o0").xpos, self.d.body("o0").cvel
            k = self.m.body_mass[self.first] * 900
            self.d.xfrc_applied[self.first, :3] = k * (at + self.mouthful - x) - k / 15 * v[3:] + [0, 0, self.m.body_mass[self.first] * 9.81]
            self.d.xfrc_applied[self.first, 3:] = -float(self.m.body_inertia[self.first].min()) * 20 * v[:3]
            return
        self.d.xfrc_applied[self.first, :3] = -self.face * min(1.0, (t - self.pull) / 0.5) * self.c["person"]["pull_n"]


class Film:
    """왼쪽: 전체, 오른쪽: 입 앞."""

    def __init__(self, path: str, size=(540, 720)):
        self.path, self.size, self.r, self.out, self.text = path, size, None, None, ""

    def __call__(self, arm) -> None:
        import cv2
        import mujoco
        h, wide = self.size
        if self.r is None:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self.r = mujoco.Renderer(arm.m, h, wide)
            self.out = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), round(1 / arm.every), (wide * 2, h))
        pics = []
        for at, far, az, el in (([0.45, -0.30, 0.28], 2.1, 65, -22), (arm.mouth + arm.face * 0.22 - UP * 0.02, 1.0, math.degrees(math.atan2(arm.face[1], arm.face[0])) + 80, -12)):
            cam = mujoco.MjvCamera()
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = at, far, az, el
            self.r.update_scene(arm.d, cam)
            pics.append(self.r.render()[:, :, ::-1])
        img = np.hstack(pics).copy()
        cv2.putText(img, f"t={arm.d.time:5.1f}s  snack to mouth={np.linalg.norm(arm.tip() - arm.lips()) * 100:4.0f}cm  force={np.linalg.norm(arm.f):4.1f}N   {self.text}  (MuJoCo simulation)", (14, 28), 0, 0.6, (20, 20, 20), 2)
        self.out.write(img)

    def close(self) -> None:
        if self.out:
            self.out.release()


def scene(c: dict) -> tuple:
    """(과자에 붙일 것, 접시와 사람). 접시는 납작한 원판. 과자는 그 위에 따로 선다."""
    b = c["plate"]
    x, y, h = b["at"][0], b["at"][1], b["top"] - fs.TABLE
    plate = f'<geom name="접시" type="cylinder" pos="{x} {y} {fs.TABLE + h / 2}" size="{b["radius"]} {h / 2}" {w.WORLD} rgba=".93 .92 .88 1"/>'
    skin, cloth = 'rgba=".93 .76 .64 1"', 'rgba=".45 .62 .78 1"'
    person = f'''<body name="머리" mocap="true"><geom name="사람머리" type="ellipsoid" size="0.085 0.085 0.115" {w.WORLD} {skin}/><geom name="사람머리카락" type="ellipsoid" pos="0 0 0.035" size="0.092 0.092 0.095" contype="0" conaffinity="0" rgba=".2 .15 .12 1"/></body>
                 <body name="몸" mocap="true"><geom name="사람몸" type="capsule" fromto="0 0 -0.16 0 0 0.14" size="0.13" {w.WORLD} {cloth}/><geom name="사람목" type="capsule" fromto="0 0 0.2 0 0 0.32" size="0.045" contype="0" conaffinity="0" {skin}/></body>'''
    return "", plate + person


def once(kind: str, seed: int, video: str = "", say=lambda s: None) -> dict:
    rng = np.random.default_rng([seed, list(KINDS).index(kind)])
    sim, act = load_config(ROOT / "tools/config/sim.yaml"), srv.zones(load_config(config_path(ROOT, "act.yaml")), "real")
    c = path.settings(ROOT, act)
    pick = lambda v: float(rng.uniform(*v))  # noqa: E731
    area = c["plate"]["area"]                                                            # 접시는 둘 수 있는 구역 안 아무 데나 (찾는 코드는 이 자리를 모른다)
    c = path.snack_settings({**c, "plate": {**c["plate"], "at": [pick((area["min"][0] + 0.03, area["max"][0] - 0.03)), pick((area["min"][1] + 0.03, area["max"][1] - 0.03))], "top": fs.TABLE + c["plate"]["height"]}})   # 과자(±3cm)가 구역 안에 들게
    links, sn, b, seat = c["limits"]["links"], c["snack"], c["plate"], c["seat"]
    mouth = np.array([pick((lo + 0.012, hi - 0.012)) for lo, hi in zip(seat["min"], seat["max"])])  # 잰 값의 오차(1.2cm까지)를 더해도 seat 안에 들도록
    mid = (np.array(seat["min"]) + seat["max"]) / 2
    turn = math.atan2(mid[1], mid[0]) + math.radians(pick((-15, 15)) + 180)              # 얼굴이 보는 쪽: 로봇 받침 쪽 ±15도 (2026-12-28, 정면 자리. 전에는 오른쪽 옆이라 -75~-35)
    face = np.array([math.cos(turn), math.sin(turn), 0.0])
    back = math.radians(pick((0, 15)))                                                   # 고정 카메라: 환자 바로 옆에서 뒤로 15도 안 (feeding.yaml stick)
    camera = mouth + 1.6 * (np.array([-face[1], face[0], 0.0]) * math.cos(back) - face * math.sin(back)) + UP * pick((0.2, 0.5))
    dice = {"mass": pick((0.03, 0.08)), "mu": pick((0.4, 0.7)), "round": 0.0, "pad": pick(sim["gripper"]["pad_friction"]), "table": 0.4, "advance": pick(sim["gripper"]["advance"]),
            "spike": pick((0.0, 5.0)), "yaw_error": 0.0,   # spike: 실물에서 본 9.1N이 튀면 힘 한계에 걸려 헛멈춤이 난다 (docs/SIM.md)
            "force": sn["force_n"], "by_point": seed % 2}
    off = rng.uniform(-0.03, 0.03, 2)                                                    # 접시 위에서 과자를 세운 자리 (가운데에서 3cm 안)
    bottom = sn["top"] - sn["length"]
    post = fs.Body("snack", b["at"][0] + off[0], b["at"][1] + off[1], math.radians(pick((-90, 90))),                     # 아무 방향으로 세운다
                   [("box", sn["width"] / 2, sn["thick"] / 2, bottom - fs.TABLE, sn["top"] - fs.TABLE, (40, 70, 110))])
    box = {}
    found, K = load_config(config_path(ROOT, "perception.yaml"))["snack"], np.array([[fs.K[0], 0, fs.K[2]], [0, fs.K[1], fs.K[3]], [0, 0, 1.0]])
    cam_hand, tcp = np.load(config_path(ROOT, "perception.yaml").parent / "flange_to_cam.npy"), load_config(config_path(ROOT, "real.yaml"))["arm"]["tcp_length"]
    film, (on, around) = Film(video) if video else None, scene(c)
    FeedArm.high = bottom - fs.TABLE
    arm = box["arm"] = FeedArm(np.asarray(c["start_joints"]) + rng.uniform(-0.9, 0.9, 6) * c["loop"]["start_tol"], links, c["body"], [post], sim, dice, film, every=1 / 12, on_thing=on, around=around,
                               mouth=mouth, face=face, human=None, camera=camera, reach=0.0)
    status, times = srv.Status([], "sim"), {}
    out = {"kind": kind, "seed": seed, "mouth": mouth.round(3).tolist(), "face": round(math.degrees(turn)) - 180, "mass": round(dice["mass"], 2), "spike": round(dice["spike"], 1)}

    with w.Clock(arm.advance):
        arm.advance(0.3)
        start, halt_at = arm.d.body("o0").xpos.copy(), pick((3, 75)) if kind == "halt" else 1e9
        hold = srv.Hold(status, lambda: "", lambda: False)       # "됐어"는 하지 않는다. 물고 당겨서 받는다. 고정 카메라 감시는 없다
        watch = lambda: "시험 정지" if arm.d.time > halt_at else ""  # noqa: E731

        def begin(feeding: bool = False, settle: float = 0.0) -> None:
            """서서 기다리기 시작: 사람이 숙여 먹고, 다시 기대앉는다."""
            t = arm.d.time
            arm.served, times["served"], arm.pull = True, t, t + BITE_S
            srv.Hold.begin(hold, feeding, settle)
            arm.moves += [["lean", t + 1.0, 1.5, c["stop"]["gap"] - 0.005], ["lean", t + 6.0 + (8.0 if kind == "stay" else 0.0), 1.5, 0.0]]
        hold.begin = begin

        def tell(text: str) -> None:
            say(f"{arm.d.time:5.1f}s {text}")
            times.setdefault(text.split(" (")[0], arm.d.time)
            if text == "과자를 드릴게요" and kind == "moved":
                arm.moves.append(["shift", arm.d.time + pick((1, 6)), 0.4, UP * 0.08 * (1 if seed % 2 else -1)])
            if text == "과자를 드릴게요" and kind == "touch":
                arm.moves.append(["lean", arm.d.time + pick((2, 6)), 1.0, 0.25])
        states = {"handover": "waiting for the person", "returning": "going back"}

        def state(name: str) -> None:
            if film:
                film.text = states.get(name, "")

        def measure():
            """손목 카메라: 지금 입 자리 + 오차. 화면 밖이면 못 잼."""
            for _ in range(10):                      # 10장을 재는 시간
                time.sleep(0.1)
            lips = arm.lips()
            T = joint_path.camera(arm.joints(), links, cam_hand, tcp)
            px = look.pixel(lips, T)
            if not (np.isfinite(px).all() and (px >= 0).all() and (px <= np.array(look.SIZE)).all()):
                raise path.NoWay("얼굴이 화면 밖이에요")
            return N(point=lips + np.clip(rng.normal(0, 0.006, 3), -0.012, 0.012), facing=face)

        def shot():
            """손목 카메라 깊이: 지금 자세에서 접시와 과자를 광선으로 그리고 잡음을 더한다 (fake_scene.render)."""
            o = arm.d.body("o0")
            yaw = math.atan2(o.xmat[3], o.xmat[0])
            bodies = [fs.Body("", b["at"][0], b["at"][1], 0.0, [("round", b["radius"], b["radius"], 0.0, b["top"] - fs.TABLE, (230, 230, 230))]),
                      fs.Body("snack", o.xpos[0], o.xpos[1], yaw, [("box", sn["width"] / 2, sn["thick"] / 2, b["top"] - fs.TABLE, sn["top"] - fs.TABLE, (40, 70, 110))])]
            T = joint_path.camera(arm.joints(), links, cam_hand, tcp)
            d = fs.render(T, bodies)[1]
            d = d + rng.normal(0, DEPTH_NOISE, d.shape) * (d > 0)
            return finding.look(d, K, T, b, sn, found)

        def find():
            """진짜 찾기 코드(bedside_perception/snack.py)에 그린 깊이를 준다."""
            try:
                got = finding.find(shot, found)
            except finding.NotSeen as e:
                raise path.NoWay(str(e)) from e
            out["found"] = [round(got.x - arm.d.body("o0").xpos[0], 4), round(got.y - arm.d.body("o0").xpos[1], 4), round(got.yaw - math.degrees(post.yaw), 1)]
            out["plate_err"] = [round(got.plate.x - b["at"][0], 4), round(got.plate.y - b["at"][1], 4), round(got.plate.top - b["top"], 4)]
            return got.x, got.y, got.yaw, got.plate.as_dict()
        job = Feeder(arm, c, measure, None, mock=True, find=find)
        out["result"], out["text"] = job.run(watch, tell, state, hold)
        out["took"], out["stopped"] = round(arm.d.time), bool(arm.stops)
        out["waited"] = round(times["served"] - times["과자를 가지러 가요"], 1) if "served" in times else None
        out["closest"] = round(arm.closest, 3)
        bad = []
        if job.done:                                                                     # 섰다. 사람이 비켜난 뒤 직원이 확인하고 온 길로 돌려보낸다
            arm.moves.append(["away", arm.d.time, 1.0, 1.2])
            arm.served = True
            arm.advance(1.5)
            if not job.recover(lambda text: True, lambda: ""):
                bad.append("돌아오지 못함")
        arm.advance(1.0)
        if film:
            film.close()
        o = arm.d.body("o0")
        apart, tilt = float(np.linalg.norm(o.xpos - start)), math.degrees(math.acos(min(1.0, o.xmat[8])))
    hit = {f"{a}-{b}": v for (a, b), v in arm.log.items() if b not in ("물건",) and not b.startswith("물건") and b not in ("대롱", "과자")}
    out.update(apart_mm=round(apart * 1000, 1), tilt_deg=round(tilt, 1), hit=hit)
    want = {"plain": ("handed",), "stay": ("handed",), "moved": ("halted", "missed"), "touch": ("halted", "missed"), "halt": ("halted", "gone", "handed", "refused")}[kind]
    turned = out["result"] == "refused" and "돌려 세워" in out["text"]             # 쥘 수 없는 방향 (약 -30~-6도). 맞는 거부
    if out["result"] not in want and not turned:
        bad.append(f"결과 {out['result']}: {out['text']}")
    if out["closest"] < c["stop"]["gap"] - 0.02 and kind not in ("touch", "moved"):
        bad.append(f"과자 끝이 입에서 {out['closest'] * 100:.0f}cm까지 감")
    if hit:
        bad.append("닿음 " + ", ".join(hit))
    if out["result"] != "handed" and (apart > 0.012 or tilt > 5):                     # 드리지 않았으면 과자는 제자리에 서 있어야 한다
        bad.append(f"과자가 {apart * 1000:.0f}mm 옮겨지거나 {tilt:.0f}도 기움")
    if np.abs(arm.joints() - c["start_joints"]).max() > c["loop"]["start_tol"]:
        bad.append("홈이 아님")
    return {**out, "bad": bad}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", nargs="*", choices=list(KINDS), default=list(KINDS))
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--video", default="", help="한 번만 하고 영상으로 (mp4)")
    ap.add_argument("--out", type=Path, help="시도마다의 값을 이어 적을 jsonl")
    a = ap.parse_args()
    if a.video:
        print(json.dumps(once(a.kind[0], a.seed, a.video, lambda s: print("  " + s, flush=True)), ensure_ascii=False, indent=1))
        return 0
    rows, jobs = [], [(k, a.seed + i) for i in range(a.n) for k in a.kind]
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(once, *zip(*jobs)):
            rows.append(r)
            if r["bad"]:
                print(f"{r['kind']} {r['seed']}: {'; '.join(r['bad'])} / {r['text']}", flush=True)
            if a.out:
                a.out.parent.mkdir(parents=True, exist_ok=True)
                with a.out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("| 상황 | 시도 | 잘 끝남 | 결과 | 입과 가장 가까웠던 거리 | 과자가 옮겨진 거리 |\n|---|---|---|---|---|---|")
    for k in a.kind:
        g = [r for r in rows if r["kind"] == k]
        kinds = ", ".join(f"{x} {sum(r['result'] == x for r in g)}" for x in sorted({r["result"] for r in g}))
        print(f"| {k} ({KINDS[k]}) | {len(g)} | {sum(not r['bad'] for r in g)} | {kinds} | {min(r['closest'] for r in g) * 100:.0f}cm | {max(r['apart_mm'] for r in g):.0f}mm |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
