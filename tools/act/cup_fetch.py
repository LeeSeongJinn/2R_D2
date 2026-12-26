"""⚠ 로봇 서버(fetch_server.py --real)가 부르면 로봇과 그리퍼를 움직인다. 모의에서는 가짜 팔.

서 있는 컵: 홈에서 손목 카메라로 재고 → 옆에서 수평으로 잡아 → 건네고(위로 당기면 놓는다) → 홈.
길은 bedside_robot/cup.py (pick.py와 같다), 이동은 정지·화면 끊김·사람 감시·힘 검사를 받는 real_trial.go와 give()를 쓴다.
누운 컵은 여기서 잡지 않는다: spot.Turned를 내면 서버가 위에서 잡는 방법(top.yaml cup_lying)으로 바꾼다. 되돌리기는 없다.
"""
import copy

import numpy as np
import real_trial as rt
import spot

from bedside_core.config import config_path, load_config
from bedside_core.safety import body, joint_path
from bedside_perception import objects
from bedside_perception.locate import cloud, on_table
from bedside_robot import cup, side_pick
from bedside_robot.give import give

ROOT = rt.ROOT
CLEAR = 90.0                   # 컵 옆에 다른 것이 없어야 하는 거리 [mm] (pick.py CLEAR와 같다)
ARRIVED = 10.0                 # 컵 위에 온 자리가 계산과 이만큼 넘게 다르면 내려가지 않는다 [mm]


class Stop(Exception):
    """(결과, 글). refused: 움직이기 전에 그만둠. halted: 움직이다 그 자리에 섬."""

    def __init__(self, result: str, why: str):
        super().__init__(why)
        self.result, self.why = result, why


def refuse(why: str):
    raise Stop("refused", why)


class CupFetch:
    def __init__(self, arm, cam, eyes, cfg: dict, hand: np.ndarray, tcp: float, approved: bool):
        """cfg: 서버의 act.yaml 설정 (common.yaml의 금지 구역을 더한 것). hand, tcp: 손-눈 보정과 TCP 길이 [m].
        approved: 실제 팔에서 써도 된다고 사람이 켠 것 (cup_side.yaml approved). 모의는 True."""
        self.arm, self.cam, self.eyes, self.base, self.hand, self.tcp, self.approved = arm, cam, eyes, cfg, hand, tcp, approved
        self.cfg, self.c, self.done = cfg, None, []      # done: 지나온(지나는 중인) 길 [(이름, 관절 점들)]. 비면 움직이지 않은 것
        self.released = False

    def run(self, watch, say, state, hold) -> tuple:
        try:
            if not self.approved:
                refuse("컵 옆 잡기는 아직 승인 전이에요 (cup_side.yaml approved)")
            if not rt.at_home(self.arm, self.base) or self.arm.width() < self.base["gripper"]["open_min"]:
                refuse("홈 자세가 아니거나 그리퍼가 닫혀 있어요. 로봇 터미널에서 확인해 주세요")
            xy = self.measure(say)
            legs = self.plan(xy)
            if watch():
                refuse(watch())
            return self.move(legs, watch, say, state, hold)
        except Stop as e:
            return e.result, e.why
        except cup.CupError as e:
            return "refused", str(e)

    def measure(self, say) -> np.ndarray:
        """홈에서 잰 선 컵의 입구 가운데 [mm]."""
        pcfg = load_config(ROOT / "ros2_ws/src/bedside_perception/config/perception.yaml")["objects"]
        T = spot.camera_pose(self.arm.joints(), self.base["limits"]["links"], self.hand, self.tcp)
        shots = []
        while len(shots) < 5:
            img, mm, _ = self.cam.read()
            shots.append((img, mm))
        img, depth = shots[-1][0], np.median(np.stack([mm for _, mm in shots]).astype(float), axis=0) * 0.001
        fx, fy, cx, cy = self.cam.depth()[1]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)
        cups = [f for f in self.eyes.find(img) if f.label == "cup"]
        if len(cups) != 1:
            refuse("컵을 찾지 못해 출발하지 않았어요" if not cups else "컵이 여러 개 보여요. 하나만 남겨 주세요")
        mask = np.asarray(cups[0].mask, bool)
        tall = {**pcfg, "sizes": {**pcfg["sizes"], "cup": {**pcfg["sizes"]["cup"], "height": [0.068, 0.125]}}}
        try:
            plane = objects.table_plane(on_table(cloud(depth, K, T, step=4), pcfg), pcfg)
            f = objects.measure("cup", 1.0, mask, depth, K, T, plane, tall)       # 섰으면 윗면이 둥글게 재진다
        except objects.NotGraspable as e:
            refuse(f"서 있는 컵으로 보이지 않아요 ({e})")
        if f.posture != "standing":                      # 누운 컵도 재어진다. 재기만 됐다고 선 컵으로 알면 안 된다 (2026-12-26)
            raise spot.Turned("컵이 누워 있어요", "cup_lying")
        T_mm = T.copy()
        T_mm[:3, 3] *= 1000.0
        table = float(objects.table_at(plane, T[0, 3], T[1, 3])) * 1000.0
        xy = cup.rim_center({"T": T_mm, "K": K}, mask, table)
        table = float(objects.table_at(plane, xy[0] / 1000.0, xy[1] / 1000.0)) * 1000.0
        xy = cup.rim_center({"T": T_mm, "K": K}, mask, table)
        if self.crowded(xy, table, mask, depth, K, T):
            refuse("컵 바로 옆에 손이나 다른 물건이 있어요. 비켜 주세요")
        say(f"서 있는 컵을 찾았어요 ({xy[0]:.0f}, {xy[1]:.0f})")
        return xy

    def crowded(self, xy, table: float, mask: np.ndarray, depth: np.ndarray, K, T) -> bool:
        """컵 마스크 밖의 것이 컵 가운데에서 CLEAR 안, 테이블 위 15mm 넘게 있는지."""
        import cv2
        grown = cv2.dilate(mask.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
        p = cloud(np.where(grown, 0.0, depth), K, T, step=2) * 1000.0
        near = (np.linalg.norm(p[:, :2] - xy, axis=1) < CLEAR) & (p[:, 2] > table + 15.0) & (p[:, 2] < table + 400.0)
        return int(near.sum()) > load_config(config_path(ROOT, "side.yaml"))["record"]["around_points"]

    def plan(self, xy) -> dict:
        legs, c, m = cup.plan(ROOT, xy, give=True, zones=self.base["limits"]["forbidden_boxes"])
        why = cup.why_not(legs, c, m)
        if why:
            refuse(f"이 자리의 컵은 옆에서 잡을 수 없어요 (x {xy[0]:.0f}, y {xy[1]:.0f}: {why})")
        now, boxes = np.radians(cup.HOME_J), m["limits"]["forbidden_boxes"]
        for name, points in legs.items():                        # 그리퍼와 카메라도 금지 구역에 안 닿는지
            path = joint_path.split(now, points, cup.STEP)
            if boxes and body.check(path[0], path[1:], m["links"], m["body"], -10.0, None, 0.0, (), 0.0, None, boxes):
                refuse(f"금지 구역에 그리퍼나 카메라가 닿아요 ({name})")
            now = np.asarray(points[-1])
        self.c = c
        cfg = copy.deepcopy(self.base)
        cfg["limits"] = m["limits"]
        self.cfg = cfg
        return legs

    def split(self, now, points) -> list:
        return list(joint_path.split(now, points, self.cfg["limits"]["first_jump"] * 0.9)[1:])

    def go(self, name: str, points, watch) -> None:
        now = self.arm.joints()
        pts = self.split(now, points)
        self.done.append((name, [now, *pts]))
        why = rt.go(self.arm, self.cfg, pts, watch)
        if why:
            raise Stop("halted", why)

    def holds(self) -> bool:
        lo, hi = (v / 1000.0 for v in self.c["hold"])
        return lo <= self.arm.width() <= hi

    def move(self, legs, watch, say, state, hold) -> tuple:
        self.done, self.released = [], False
        if hasattr(self.arm, "g"):
            self.arm.g.g["force_n"] = self.c["force_n"]
        say("컵 위로 가요")
        self.go("to_above", legs["to_above"], watch)
        above = [self.c["pose"][0], self.c["pose"][1], self.c["pose"][2] + self.c["above"]]
        dr = getattr(self.arm, "dr", None)
        if dr is not None:                                   # 내려가기 전에 조종기가 말하는 자리와 견준다 (계산 모형이 틀리면 손목이 책상에 닿는다)
            off = float(np.linalg.norm(np.array(dr.get_current_posx()[0][:3], float) - above))
            print(f"컵 위 도착: 조종기와 계산의 차이 {off:.1f}mm", flush=True)
            if off > ARRIVED:
                raise Stop("halted", f"컵 위에 온 자리가 계산과 {off:.0f}mm 달라 내려가지 않아요 (TCP 설정 확인)")
        self.go("down", legs["down"], watch)
        self.arm.close_gripper()
        if not self.holds():
            self.arm.open_gripper()
            raise Stop("halted", "컵을 잡은 폭이 아니에요. 그리퍼를 열고 섰어요")
        say("컵을 잡았어요")
        self.go("lift", legs["lift"], watch)
        if not self.holds():
            raise Stop("halted", "컵을 놓친 것 같아 멈췄어요. 컵을 확인해 주세요")
        state("handover")
        now = self.arm.joints()
        self.done.append(("carry", [now, *self.split(now, legs["carry"])]))
        g = give(self.arm, self.cfg, watch, say, hold.begin, way=_Way(self, legs), clear=hold)
        self.released = g.released
        if g.ok:
            self.done = []
            return "handed", g.reason
        return "gone" if g.released else "halted", f"{g.reason} (단계: {g.stage}{', 놓음' if g.released else ''})"

    # ── 멈춘 뒤 ──
    def recover(self, ask, watch) -> bool:
        """온 길을 거꾸로 간다. 컵을 쥐고 있으면 잡았던 자리까지 내려가 거기서 연다. 놓은 뒤였으면 마저 물러나 홈으로."""
        if not ask("비상정지 옆에 있고 로봇 근처에 아무도 없습니까? 온 길로 돌아갑니다"):
            return False
        now = self.arm.joints()
        if self.released:
            return self._follow(self.done[-1][1], now, watch)
        legs, k = self.done, len(self.done) - 1
        while k >= 0:
            name, path = legs[k]
            fine = joint_path.split(path[0], path[1:], 0.02)
            near = np.abs(fine - self.arm.joints()).max(1)
            if k == len(legs) - 1 and near.min() > load_config(config_path(ROOT, "side.yaml"))["side"]["strayed"]:
                print("팔이 온 길 위에 있지 않아요. 펜던트로 홈에 옮겨 주세요")
                return False
            if name == "down" and self.arm.width() < self.cfg["gripper"]["open_min"]:
                if not ask("그리퍼를 엽니다. 컵이 책상에 닿아 있거나 손으로 받치고 있나요?"):
                    return False
                self.arm.open_gripper()
            back = list(fine[:int(near.argmin())][::-1]) if k == len(legs) - 1 else list(fine[:-1][::-1])
            if back:
                why = rt.go(self.arm, self.cfg, back, watch)
                if why:
                    self.done = legs[:k + 1]
                    print("돌아가지 못함:", why)
                    return False
            k -= 1
        self.done = []
        return rt.at_home(self.arm, self.base)

    def _follow(self, path, now, watch) -> bool:
        fine = joint_path.split(path[0], path[1:], 0.02)
        rest = list(fine[int(np.abs(fine - now).max(1).argmin()) + 1:])
        why = rt.go(self.arm, self.cfg, rest, watch) if rest else ""
        if why:
            print("돌아가지 못함:", why)
            return False
        self.done = []
        return rt.at_home(self.arm, self.base)


class _Way:
    """give()가 쓰는 길: 건네는 곳까지(carry), 놓은 뒤 곧게 빠지고 홈으로."""

    def __init__(self, job: CupFetch, legs: dict):
        self.job, self.legs = job, legs

    def ready(self, cfg: dict) -> str:
        return ""

    def there(self, now, cfg: dict):
        return self.job.split(now, self.legs["carry"])

    def home(self, now, cfg: dict):
        out = [self.job.split(now, self.legs["back"])]
        out.append(self.job.split(out[0][-1], self.legs["home"]))
        self.job.done.append(("back", [now, *out[0], *out[1]]))
        return out
