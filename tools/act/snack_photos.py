"""⚠ 이 프로그램은 로봇을 움직인다 (--check, --mock 제외). 그리퍼는 움직이지 않는다. 사람이 비상정지 버튼 옆에서 직접 실행한다.

과자 객체인식 학습 사진을 찍는다. 과자를 한 번 놓으면 홈 → 오른쪽 → 위 → 왼쪽 → 홈으로 돌며 16곳에서 멈춰 한 장씩 찍는다. 과자에는 닿지 않는다.
과자를 놓을 자리와 방향은 프로그램이 알려 준다. 5번이면 80장 (객체인식 v1에 들어간 휴지 사진과 같은 수). 자리와 멈추는 곳은 tools/config/snack_photos.yaml.

  tools/robot/arm_run.sh tools/act/snack_photos.py --check    로봇을 움직이지 않는다: 연결, 과자 찾기, 16곳의 길 검사
  tools/robot/arm_run.sh tools/act/snack_photos.py --one      한 번만 (16장). 처음에는 이것부터
  tools/robot/arm_run.sh tools/act/snack_photos.py            남은 것을 모두. 이미 다 찍은 자리는 건너뛴다
  python tools/act/snack_photos.py --mock                     가짜 팔과 그린 사진 (임시 폴더에 저장)
책상 밖은 회색으로 가려 저장한다. 사람 감시가 없으므로 테이블 근처에 아무도 없을 때만 쓴다. 다른 PC의 로봇 서버는 먼저 끈다.
움직이는 동안 멈추기: 비상정지, Ctrl+C, 카메라 창에서 스페이스나 글자 키.
"""
import argparse
import itertools
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import feed_pick_trial as pick
from feed_pick_trial import ROOT, Halted, config_path, joint_path, load_config, path
from bedside_perception.locate import cloud

sys.path.insert(0, str(ROOT))
from vision.dataset.scene_io import save_capture  # noqa: E402

GRAY = 114                                                   # vision/capture/auto.py FILL과 같은 값
SIDES = {"top": 0.0, "left": math.pi / 2, "right": -math.pi / 2}


def aim(at, side: str, tilt: float, far: float, roll: float, hand, tcp: float) -> tuple:
    """카메라가 at(로봇 기준)을 far에서 보게 하는 (손끝 자리, 손끝 방향). tilt, roll은 도."""
    a, t, w = SIDES[side], math.radians(tilt), math.radians(roll)
    out = np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t)])      # 과자에서 카메라 쪽
    up = np.array([math.cos(w), math.sin(w), 0.0])
    y = -(up - out * (up @ out))
    y /= np.linalg.norm(y)
    r = np.column_stack([np.cross(y, -out), y, -out]) @ hand[:3, :3].T
    return np.asarray(at, float) + out * far - r @ hand[:3, 3] / 1000 + r[:, 2] * tcp, r


def rough(mm, K, T, area: dict, c: dict) -> tuple:
    """깊이에서 과자가 있는 자리 (x, y). 크기와 방향은 보지 않는다. 못 찾으면 NoWay."""
    p, pad = cloud(np.asarray(mm) * 0.001, K, T), c["pad"]
    lo, hi = np.array(area["min"]) - pad, np.array(area["max"]) + pad
    p = p[(p[:, 2] > c["z"][0]) & (p[:, 2] < c["z"][1]) & (p[:, :2] > lo).all(1) & (p[:, :2] < hi).all(1)]
    if len(p) < c["points"]:
        raise path.NoWay("구역 안에서 과자를 찾지 못했어요. 알려 준 자리에 세워 주세요")
    mid = np.median(p[:, :2], axis=0)
    if (np.linalg.norm(p[:, :2] - mid, axis=1) < c["near"]).mean() < c["share"]:
        raise path.NoWay("구역 안에 과자 말고 다른 것도 있어요. 과자 하나만 두세요")
    return float(mid[0]), float(mid[1])


def off_table(shape, K, T, table) -> np.ndarray:
    """책상 밖을 보는 화소 (True = 가린다). 책상 면과 과자 높이에서 책상 안이면 남긴다."""
    v, u = np.mgrid[:shape[0], :shape[1]]
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(shape[:2])], -1) @ T[:3, :3].T
    keep = np.zeros(shape[:2], bool)
    for z in (0.0, 0.05):
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (z - T[2, 3]) / d[..., 2]
            x, y = T[0, 3] + s * d[..., 0], T[1, 3] + s * d[..., 1]
        keep |= (s > 0) & (x > table[0]) & (x < table[2]) & (y > table[1]) & (y < table[3])
    return ~keep


class Photos(pick.PickTrial):
    """PickTrial의 이동·검사·멈추기를 그대로 쓰고, 멈추는 곳만 다르다. 그리퍼 명령은 없다."""

    def __init__(self, arm, c, cam, photo: dict, hand, tcp: float):
        super().__init__(arm, c, None)
        self.cam, self.photo, self.hand, self.tcp = cam, photo, hand, tcp

    def eye(self, q) -> tuple:
        fx, fy, cx, cy = self.cam.k
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), joint_path.camera(q, self.c["limits"]["links"], self.hand, self.tcp)

    def spot(self) -> tuple:
        """지금 자세(홈)에서 찾은 과자 자리."""
        _, mm, _ = self.cam.read()
        return rough(mm, *self.eye(self.arm.joints()), self.c["plate"]["area"], self.photo["find"])

    def high(self, now, q) -> bool:
        """가는 동안 손끝이 min_tip보다 낮아지지 않고, 빈손 이동의 힘 한계(feeding.yaml empty)를 쓰는 앞쪽 경계를 넘지 않는지."""
        links = self.c["limits"]["links"]
        p = np.array([joint_path.frame(j, links)[0] for j in joint_path.split(now, [q], 0.05)])
        return bool(p[:, 2].min() >= self.photo["min_tip"] and p[:, 0].max() <= self.c["empty"]["max_x"] - 0.01)

    def tour(self, at) -> list:
        """홈에서 떠나 멈출 곳들 [(설명, 관절)]과 마지막 홈. 구간마다 길을 검사한다. 움직이지 않는다. 못 가면 NoWay."""
        links, s, home = self.c["limits"]["links"], self.photo["swap"], np.asarray(self.c["start_joints"], float)
        c = path.snack_settings({**self.c, "plate": {**self.c["plate"], "at": list(at)}}, at, 0.0)
        c["snack"] = {**c["snack"], "thick": c["snack"]["width"]}          # 어느 방향으로 서 있든 피하게 넓은 쪽으로 본다
        self.c, now, out = c, home, []
        for n, st in enumerate(self.photo["stops"], 1):
            tries = sorted(itertools.product([0, *s["roll"]], s["tilt"], s["far"]), key=lambda v: abs(v[0]) / 15 + abs(v[1]) / 8 + abs(v[2]) / 0.04)
            for roll, tilt, far in tries:
                w = {"side": st["side"], "tilt": st["tilt"] + tilt, "far": round(st["far"] + far, 3), "roll": st["roll"] + roll}
                if w["far"] < 0.26 or (st["side"] == "top" and tilt) or (st["side"] != "top" and w["tilt"] < 12) or any(w == o[0] for o in out):
                    continue
                p, r = aim((*at, self.photo["aim_z"]), w["side"], w["tilt"], w["far"], w["roll"], self.hand, self.tcp)
                q = next((q for q in (joint_path.reach(seed, p, r, links) for seed in (now, *path._seeds(home))) if q is not None and self.high(now, q) and not path.bad(now, {"look": [q]}, c)), None)
                if q is not None:
                    out.append((w, q))
                    now = q
                    break
            else:
                raise path.NoWay(f"{n}번째 멈출 곳({st['side']})에 갈 수 없어요. 과자를 구역 가운데 쪽으로 옮겨 주세요")
        why = path.bad(now, {"look": [home]}, c) or ("" if self.high(now, home) else "손끝이 너무 낮아져요")
        if why:
            raise path.NoWay(f"마지막에 홈으로 바로 올 수 없어요: {why}")
        return [*out, (None, home)]

    def shoot(self, folder: Path, n: int, where: dict, at, place: dict, watch) -> None:
        """멈춰 선 자리에서 한 장. 찍는 동안 팔이 움직였으면 다시 찍는다."""
        time.sleep(self.photo["settle_s"])
        for _ in range(3):
            self._stop_if(watch)
            before = self.arm.joints()
            shots = [self.cam.read() for _ in range(self.photo["frames"])]
            q = self.arm.joints()
            if np.abs(q - before).max() <= self.photo["still"]:
                break
        else:
            raise Halted("찍는 동안 팔이 계속 흔들려요")
        K, T = self.eye(q)
        img = shots[-1][0].copy()
        img[off_table(img.shape, K, T, self.photo["table"])] = GRAY
        save_capture(folder / f"{n:02d}", img, np.stack([s[1] for s in shots]), {"K": K, "depth_scale_m": 0.001},
                     {"objects": [{"name": "snack", "posture": "standing"}], "place": place, "snack_xy": list(at), "stop": where, "joints": q.tolist(), "base_T_camera": T.tolist()})

    def round(self, folder: Path, place: dict, at, stops: list, watch) -> tuple:
        """한 바퀴. (ok | halted, 글). 다 찍고 홈에 와야 폴더 이름에서 _partial을 뗀다."""
        self.done, self.trace, part = [], [], folder.with_name(folder.name + "_partial")
        try:
            self.shoot(part, 1, {"side": "home"}, at, place, watch)
            for n, (where, q) in enumerate(stops, 2):
                name = "홈" if where is None else {"top": "위", "left": "왼쪽", "right": "오른쪽"}[where["side"]]
                print(f"  {'홈으로' if where is None else f'{n}/{len(stops)} {name}'}", flush=True)
                self._go("look", [q], watch)
                if where is not None:
                    self.shoot(part, n, where, at, place, watch)
        except (Halted, RuntimeError) as e:                  # RuntimeError: 카메라가 끊긴 것
            self.arm.stop()
            return "halted", str(e)
        self.done.clear()
        if not self._home():
            return "halted", "홈에 도착하지 못했어요"
        part.rename(folder)
        return "ok", f"{len(stops)}장 저장: {folder}"


def left(root: Path, places: list) -> list:
    """아직 다 찍지 않은 자리 [(번호, 자리)]."""
    return [(n, p) for n, p in enumerate(places, 1) if not any(d.is_dir() and not d.name.endswith("_partial") for d in root.glob(f"place{n}_*"))]


def tell(n: int, p: dict) -> str:
    x, y = p["at"]
    side = "가운데" if abs(y) < 0.01 else f"{'왼쪽' if y > 0 else '오른쪽'}으로 {abs(y) * 100:.0f}cm"
    return f"[{n}번] 과자를 로봇 받침에서 앞 {x * 100:.0f}cm, {side}에 세워 주세요. 방향은 넓은 면이 {p['turn']} (왼쪽·오른쪽은 로봇이 볼 때)"


class Drawn:
    """--mock: 책상에 과자 하나가 선 깊이를 그려 주는 카메라."""
    k = (612.0, 612.0, 424.0, 240.0)

    def __init__(self, arm, eye, at):
        self.arm, self.eye, self.at = arm, eye, at

    def read(self) -> tuple:
        K, T = self.eye(self.arm.joints())
        v, u = np.mgrid[:480, :848]
        d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((480, 848))], -1) @ T[:3, :3].T
        s = lambda z: np.where(d[..., 2] < -0.05, (z - T[2, 3]) / np.minimum(d[..., 2], -0.05), 0.0)  # noqa: E731
        table, top = s(0.0), s(0.045)
        on = (np.abs(T[0, 3] + top * d[..., 0] - self.at[0]) < 0.025) & (np.abs(T[1, 3] + top * d[..., 1] - self.at[1]) < 0.025) & (top > 0)
        mm = np.clip(np.where(on, top, table) * 1000, 0, 5000).astype(np.uint16)
        img = np.full((480, 848, 3), 200, np.uint8)
        img[on] = (40, 80, 160)
        return img, mm, time.monotonic()


def mock(photo: dict, hand, tcp: float) -> int:
    from bedside_robot.act_mock import MockJointArm
    c = path.settings(ROOT)
    for s in (c["speed"], c["speed"]["low"]):
        s["tip_max"] = 1e9                                   # 가짜 팔은 빨리 움직인다
    photo = {**photo, "settle_s": 0.0}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for n, p in left(root, photo["places"]):
            f = Photos(MockJointArm(c["start_joints"], fast=100.0), dict(c), None, photo, hand, tcp)
            f.cam = Drawn(f.arm, lambda q: f.eye(q), p["at"])
            at = f.spot()
            res, msg = f.round(root / f"place{n}_mock", p, at, f.tour(at), lambda: "")
            print(n, res, msg, "그리퍼 명령", f.arm.grips)
            if res != "ok" or f.arm.grips:
                return 1
        return 0 if len(list(root.glob("*/*/color.png"))) == 16 * len(photo["places"]) and not left(root, photo["places"]) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--check", "--one", "--mock"):
        ap.add_argument(k, action="store_true")
    a = ap.parse_args()
    photo = load_config(ROOT / "tools/config/snack_photos.yaml")
    hand, tcp = np.load(config_path(ROOT, "perception.yaml").parent / "flange_to_cam.npy"), load_config(config_path(ROOT, "real.yaml"))["arm"]["tcp_length"]
    if a.mock:
        return mock(photo, hand, tcp)
    import real_trial as rt
    from fetch_server import zones
    raw = ROOT / "vision/datasets/raw"
    root = next(iter(sorted(raw.glob(f"*_{photo['session']}"))), raw / f"{time.strftime('%Y%m%d')}_{photo['session']}")
    todo = left(root, photo["places"])
    if not todo and not a.check:
        print(f"이미 모두 찍었어요: {root}")
        return 0
    cfg, real = zones(load_config(config_path(ROOT, "act.yaml")), "real"), load_config(config_path(ROOT, "real.yaml"))
    rt.warn_zones()
    cam = rt.topic_camera()
    if cam is None:
        print("카메라 토픽이 꺼져 있어요. 다른 터미널에서 CAM_FPS=30 tools/robot/camera_topic.sh를 켜 주세요")
        return 1
    try:
        c = path.settings(ROOT, cfg)
        arm = rt.connect(cfg, real)
        arm.speed = c["speed"]
        if a.check:
            f = Photos(arm, dict(c), cam, photo, hand, tcp)
            if not f._home():
                print("홈 자세가 아니에요. tools/act/feed_pick_trial.py --home을 먼저 해 주세요")
                return 1
            at = f.spot()
            print(f"과자: 앞 {at[0] * 100:.1f} 좌우 {at[1] * 100:.1f}cm. 멈출 곳 {len(f.tour(at))}곳(홈 포함) 길 검사 통과. 로봇은 움직이지 않았어요")
            return 0
        for n, p in todo[:1] if a.one else todo:
            f = Photos(arm, dict(c), cam, photo, hand, tcp)
            if not f._home() or arm.width() < c["gripper"]["open_min"]:
                print("홈이 아니거나 그리퍼가 닫혀 있어요. tools/act/feed_pick_trial.py --home을 먼저 해 주세요")
                return 1
            while True:
                if not rt.ask(f"{tell(n, p)}\n과자 말고 다른 물건은 치웠고, 비상정지 옆에 있고, 테이블 근처에 아무도 없고, 다른 PC의 로봇 서버를 껐습니까? 팔이 과자 둘레를 돌며 찍습니다"):
                    return 1
                try:
                    at = f.spot()
                    stops = f.tour(at)
                    break
                except (path.NoWay, RuntimeError) as e:
                    print(f"출발하지 않음: {e}", flush=True)
            print(f"과자: 앞 {at[0] * 100:.1f} 좌우 {at[1] * 100:.1f}cm", flush=True)
            watch = rt.Watch(cam)
            with watch:
                res, msg = f.round(root / f"place{n}_{time.strftime('%H%M%S')}", p, at, stops, watch)
            print(res, msg, flush=True)
            pick.save("photos", res, msg, f)
            if res != "ok":
                print("로봇은 그 자리에 있어요. 왜 멈췄는지 먼저 보세요")
                again = rt.Watch(cam)
                with again:
                    f.trace = []
                    back = f.recover(rt.ask, again)
                pick.save("recover", "ok" if back else "halted", "", f)
                return 1
        print(f"남은 자리 {len(left(root, photo['places']))}곳")
        return 0
    finally:
        cam.close()


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)                                           # 통신 스레드가 남아 끝날 때 Aborted가 나는 것을 막는다. 팔은 이미 서 있다
