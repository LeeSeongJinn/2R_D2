"""⚠ 이 프로그램은 로봇과 그리퍼를 움직인다 (--check, --mock 제외). 사람이 비상정지 버튼 옆에서 직접 실행한다.

먹여주기의 앞부분만 실물에서 처음 확인한다: 홈 → 구역 위에서 멈춰 과자 재기(스캔) → 과자 위에서 한 번 더 재서 맞추기 → 집기 → 똑바로 조금 들기 → 제자리에 내려놓기 → 홈.
과자인지는 구별하지 않는다. 구역 안에 과자 크기로 솟은 것 하나를 깊이로 잰다. 잰 사진과 깊이는 logs/feed_scan/에 남긴다 (테이블만 보인다).
사람 쪽으로는 가지 않고 얼굴도 재지 않는다. 그래서 feeding.yaml approved(사람에게 먹여 주기 승인)가 false여도 쓴다. approved는 바꾸지 않는다.

  tools/robot/arm_run.sh tools/act/feed_pick_trial.py --check    로봇을 움직이지 않는다: 연결과 스캔 자리까지의 길 검사
  tools/robot/arm_run.sh tools/act/feed_pick_trial.py --home     홈으로만 간다 (과자를 쥐던 자리에서 멈췄을 때)
  tools/robot/arm_run.sh tools/act/feed_pick_trial.py --scan     스캔 자리에서 과자를 재고 홈으로 (먼저 이것부터)
  tools/robot/arm_run.sh tools/act/feed_pick_trial.py --hover    스캔하고 과자 위까지만 가서 한 번 더 재고 홈으로
  tools/robot/arm_run.sh tools/act/feed_pick_trial.py            집어 들었다가 제자리에 내려놓기
  python tools/act/feed_pick_trial.py --mock                     가짜 팔 (장비를 안 움직임)
사람 감시가 없으므로 테이블 근처에 아무도 없을 때만 쓴다. 다른 PC의 로봇 서버는 먼저 끈다.
움직이는 동안 멈추기: 비상정지, Ctrl+C, 카메라 창에서 스페이스나 글자 키.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("tools/act", "ros2_ws/src/bedside_core", "ros2_ws/src/bedside_robot", "ros2_ws/src/bedside_perception"):
    sys.path.insert(0, str(ROOT / p))
from bedside_core.config import config_path, load_config  # noqa: E402
from bedside_core.safety import joint_path  # noqa: E402
from bedside_robot.feeding import path  # noqa: E402
from bedside_robot.feeding.run import Feeder, Halted  # noqa: E402
from bedside_robot.real_arm import RobotError  # noqa: E402

LOG, SCANS = ROOT / "logs/feed_pick.jsonl", ROOT / "logs/feed_scan"


class PickTrial(Feeder):
    """Feeder의 움직이기·검사·멈추기를 그대로 쓰고, 순서만 집었다 내려놓기로 줄인 것."""

    trace: list = []                                         # 구간마다 {leg, s, peak_n, at_peak}: 어디서 왜 멈췄는지 볼 때

    def _move(self, points, watch, tip=None, joint=None) -> None:
        """Feeder의 이동 그대로. 구간마다 출발할 때와 힘이 가장 크게 달라진 값[N]과 그 방향, 그때 손끝 자리를 적어 둔다."""
        read, base, t0 = self.arm.force, None, time.monotonic()
        leg = {"leg": self.leg, "s": 0.0, "peak_n": 0.0}

        def force():
            nonlocal base
            v = np.asarray(read(), float)
            base = v if base is None else base
            n = float(np.linalg.norm(v - base))
            if n > leg["peak_n"]:
                leg.update(peak_n=round(n, 1), at_peak=np.round(v - base, 1).tolist(), at_s=round(time.monotonic() - t0, 1))
            return v
        leg["limit_n"] = self._force(points, tip, joint)["travel"]
        self.arm.force = force
        try:
            super()._move(points, watch, tip, joint)
        finally:
            self.arm.force = read
            leg.update(s=round(time.monotonic() - t0, 1), tip=joint_path.frame(self.arm.joints(), self.c["limits"]["links"])[0].round(3).tolist())
            self.trace.append(leg)

    leg = ""

    def _go(self, name, points, watch, tip=None, joint=None) -> None:
        self.leg = name
        super()._go(name, points, watch, tip, joint)

    def _back(self, watch, ask=None, legs=None) -> None:
        self.leg = "돌아오기"
        super()._back(watch, ask, legs)

    def homeward(self) -> dict:
        """지금 자세(과자를 쥐던 낮은 자리에서 멈췄을 때도) → 똑바로 위로 → 홈. 검사는 먹여주기 한계로 한다. 움직이지 않는다. 안 되면 NoWay.
        티슈용 관절 범위(act.yaml)로 보는 real_trial.go_home은 이 자리에서 출발하지 못한다 (실물 2026-12-28, 5번 관절 65도)."""
        now, links = self.arm.joints(), self.c["limits"]["links"]
        p, r = joint_path.frame(now, links)
        az = np.degrees(np.arctan2(r[1, 1], r[0, 1]))        # 손끝이 아래일 때 손이 보는 쪽
        c = path.snack_settings({**self.c, "plate": {**self.c["plate"], "at": [float(p[0]), float(p[1])]}}, p[:2], az)
        top, home = self.c["scan"]["at"][2], np.asarray(self.c["start_joints"], float)
        up = joint_path.line(now, np.array([p[0], p[1], top]), links) if p[2] < top - 0.005 else []
        if up is None:
            raise path.NoWay("똑바로 올라갈 수 없어요")
        legs = {**({"back": list(up)} if len(up) else {}), "look": [home]}
        why = path.bad(now, legs, c)
        if why:
            raise path.NoWay(why)
        return legs

    def go_home(self, watch) -> str:
        """문제면 이유, 도착하면 ""."""
        try:
            for name, points in self.homeward().items():
                self.leg = "홈: 위로" if name == "back" else "홈: 이동"
                self._move(points, watch, self.c["near_tip"] if name == "back" else None)
        except (path.NoWay, Halted) as e:
            return str(e)
        return "" if self._home() else "홈에 도착하지 못했어요"

    near = None                                              # near((x, y)): 과자 위에서 그 둘레만 다시 재는 함수 (finder와 같은 답)

    def plan(self, again: bool = False) -> dict:
        """지금 자세에서 과자를 찾고 여기서부터 갈 길을 검사한다. 움직이지 않는다. 안 되면 NoWay.
        again: 과자 위에서 다시 잰다. 자리와 방향만 고치고 높이는 스캔 때 것을 쓴다 (가까이서는 테이블이 안 보여 높이가 틀린다)."""
        if again:
            old = self.c["grip_at"][:2]
            x, y, yaw, _ = self.near(old)
            plate = {k: self.c["plate"][k] for k in ("radius", "top")} | {"at": [x, y]}
            print(f"다시 잼: {np.hypot(x - old[0], y - old[1]) * 1000:.0f}mm 달라짐", flush=True)
        else:
            x, y, yaw, plate = self.find()
        up = {"above": self.c["scan"]["near"]}
        c, whys = {**self.c, "snack": {**self.c["snack"], **up}, "plate": {**self.c["plate"], **plate}}, []
        for az in (yaw, yaw + 180.0):                        # 그리퍼는 앞뒤가 같다
            s = path.snack_settings(c, (x, y), az)
            try:
                legs = path.pick({**s, "start_joints": self.arm.joints()})      # 홈이 아니라 지금 자세(스캔 자리)에서 출발
            except path.NoWay as e:
                whys.append(str(e))
                continue
            self.c = s
            print(f"과자: 앞 {x * 100:.1f} 좌우 {y * 100:.1f}cm, 방향 {yaw:.0f}도 → 쥐는 손끝 높이 {s['grip_at'][2] * 100:.1f}cm, 드는 높이 {(s['lift_z'] - s['grip_at'][2]) * 100:.1f}cm", flush=True)
            return legs
        raise path.NoWay(f"이 방향({yaw:.0f}도)으로 선 과자는 쥘 수 없어요. 조금 돌려 세워 주세요 ({whys[0]})")

    def trial(self, watch, upto: str = "pick", keep=lambda: None) -> tuple:
        """(결과, 글). ok: 내려놓고 홈. missed: 못 찾거나 못 집고 홈. halted: 그 자리에 섬.
        upto: scan(재기만), hover(과자 10cm 위까지), pick. keep(): 스캔 자리에서 사진을 남긴다."""
        self.done, self.trace, slow, why = [], [], self.c["near_tip"], ""
        try:
            self._stop_if(watch)
            self._go("scan", self.way(), watch)
            time.sleep(self.c["scan"]["settle_s"])
            self._stop_if(watch)
            keep()
            try:
                legs = self.plan()
            except RuntimeError as e:                        # NoWay, 카메라가 끊긴 것: 집지 않고 홈으로
                legs, why = None, str(e)
            self._stop_if(watch)
            if legs and upto != "scan":
                self._go("above", legs["above"], watch)
                time.sleep(self.c["scan"]["settle_s"])
                self._stop_if(watch)
                try:
                    legs = self.plan(again=True) if self.near else legs
                    if self.near:
                        self._go("above", legs["above"], watch)
                except Halted:
                    raise
                except RuntimeError as e:
                    legs, why = None, f"과자 위에서 다시 재지 못했어요: {e}"
            if legs and upto == "pick":
                self._go("down", legs["down"], watch, slow)
                if hasattr(self.arm, "g"):                       # 시간 제한이 없으니 닫는 동안에도 멈춤을 본다
                    self.arm.g.on_width = lambda w: self._stop_if(watch)
                self.arm.close_gripper()
                w, (low, high) = self.arm.width(), self.c["snack"]["hold"]
                print(f"닫은 폭 {w * 1000:.1f}mm (과자로 보는 폭 {low * 1000:.0f}~{high * 1000:.0f}mm)", flush=True)
                if low <= w <= high:
                    self._go("up", legs["up"], watch, slow)
                    self._holding()
                    print("들었어요. 제자리에 내려놓을게요", flush=True)
                else:
                    why = f"과자를 쥐지 못했어요 (닫은 폭 {w * 1000:.1f}mm)"
            self._back(watch)
        except Halted as e:
            return "halted", f"{e} (단계: {self.leg})"
        except RobotError as e:                              # 그리퍼 오류. 프로그램이 끝나지 않고 돌아갈지 묻는다
            self.arm.stop()
            return "halted", f"{e} (단계: {self.leg})"
        finally:
            if hasattr(self.arm, "g"):
                self.arm.g.on_width = None
        return ("missed", why) if why else ("ok", {"scan": "재고 홈으로 왔어요", "hover": "과자 위까지 갔다가 홈으로 왔어요"}.get(upto, "집어 들었다가 내려놓고 홈으로 왔어요"))


def keep(cam, arm) -> None:
    """스캔 자리의 사진, 깊이, 관절각을 남긴다 (찾기 기준을 맞출 때). 못 남겨도 시험은 이어 간다."""
    try:
        img, mm, _ = cam.read()
        SCANS.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(SCANS / f"{time.strftime('%Y%m%d_%H%M%S')}.npz", img=img, mm=mm, k=np.array(cam.depth()[1]), joints=arm.joints())
    except Exception as e:
        print(f"스캔 사진을 남기지 못했어요: {e}", flush=True)


def save(upto: str, res: str, msg: str, f) -> None:
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a") as out:
        out.write(json.dumps({"at": time.strftime("%F %T"), "upto": upto, "result": res, "message": msg, "grip_at": f.c["grip_at"], "az_deg": f.c["snack"]["az_deg"], "legs": f.trace}, ensure_ascii=False) + "\n")


def mock() -> int:
    from bedside_robot.act_mock import MockJointArm
    c = path.settings(ROOT)
    arm = MockJointArm(c["start_joints"], held_width=c["snack"]["thick"], fast=20.0)
    for s in (c["speed"], c["speed"]["low"]):
        s["tip_max"] = 1e9                                   # 가짜 팔은 빨리 움직인다
    f = PickTrial(arm, c, None, mock=True, find=lambda: (0.44, -0.01, 10.0, {"at": [0.44, -0.01], "radius": 0.09, "top": 0.0}))
    res = f.trial(lambda: "")
    print(*res, arm.grips)
    return 0 if res[0] == "ok" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--check", "--home", "--scan", "--hover", "--mock"):
        ap.add_argument(k, action="store_true")
    a = ap.parse_args()
    if a.mock:
        return mock()
    import real_trial as rt
    from bedside_robot.feeding import camera
    from fetch_server import zones
    cfg, real = zones(load_config(config_path(ROOT, "act.yaml")), "real"), load_config(config_path(ROOT, "real.yaml"))
    rt.warn_zones()
    cam = rt.topic_camera()
    if cam is None:
        raise SystemExit("카메라 토픽이 꺼져 있어요. 다른 터미널에서 tools/robot/camera_topic.sh를 켜 주세요")
    try:
        c = path.settings(ROOT, cfg)
        for k in (cfg["speed"], cfg["speed"]["low"]):       # 홈으로 갈 때도 먹여주기 속도로 느리게
            k.update({n: min(k[n], c["speed"][n]) for n in ("joint", "tip", "tip_max") if n in k})
        arm = rt.connect(cfg, real)
        arm.g.g["force_n"], arm.speed = c["snack"]["force_n"], c["speed"]
        arm.g.g["close_still_s"] = c["snack"]["close_still_s"]
        off = np.degrees(np.abs(arm.joints() - c["start_joints"]).max())
        print(f"연결됨: 홈과 차이 {off:.1f}도, 그리퍼 {arm.width() * 1000:.0f}mm, 힘 {np.round(arm.force(), 1).tolist()}N, 손끝 속도 {c['speed']['tip'] * 1000:.0f}mm/s, 쥐는 힘 {c['snack']['force_n']}N", flush=True)
        f = PickTrial(arm, c, None, find=camera.finder(ROOT, arm, cam, c["limits"]["links"], c["plate"], c["snack"]))
        r = c["scan"]["near_m"]
        f.near = lambda at: camera.finder(ROOT, arm, cam, c["limits"]["links"], {**c["plate"], "area": {"min": [at[0] - r, at[1] - r], "max": [at[0] + r, at[1] + r]}}, c["snack"])()
        watch = rt.Watch(cam)
        if a.check:
            if not f._home():
                f.homeward()
                print("지금 자세에서 홈까지 길 검사 통과")
            f.way()
            print("스캔 자리까지 길 검사 통과. 로봇은 움직이지 않았어요")
            return 0
        if arm.width() < c["gripper"]["open_min"]:
            print("그리퍼가 닫혀 있어요. 빈손인지 보고 tools/act/real_trial.py --open으로 연 뒤 다시 해 주세요")
            return 1
        if not f._home():
            f.homeward()                                     # 갈 수 있는지 먼저 본다
            if not rt.ask("홈 자세가 아닙니다. 비상정지 옆에 있고 테이블 근처에 아무도 없고, 그리퍼가 과자나 접시에 걸려 있지 않습니까? 똑바로 위로 올라간 뒤 홈으로 갑니다"):
                return 1
            with watch:
                why = f.go_home(watch)
            print("홈에 왔습니다" if not why else f"홈으로 가지 못함: {why}. 로봇은 그 자리에 있습니다", flush=True)
            save("home", "halted" if why else "ok", why, f)
            if why or a.home:
                return 1 if why else 0
        elif a.home:
            print("이미 홈입니다")
            return 0
        f.way()
        upto = "scan" if a.scan else "hover" if a.hover else "pick"
        m = load_config(path.FILE)["limits"]
        print(f"관절 범위(아직 사람 승인 전): {m['joint_min_deg']} ~ {m['joint_max_deg']}도, 손끝은 {m['low_min_z'] * 100:.0f}cm까지 내려갈 수 있음")
        if not rt.ask(f"이 범위로 움직여도 되고, 비상정지 옆에 있고, 테이블 근처에 아무도 없고, 다른 PC의 로봇 서버를 껐습니까? { {'scan': '위에서 재기만 합니다', 'hover': '재고 과자 위까지만 갑니다', 'pick': '재고 바로 과자를 집습니다'}[upto] }"):
            return 1
        with watch:
            res, msg = f.trial(watch, upto, lambda: keep(cam, arm))
        print(res, msg, flush=True)
        save(upto, res, msg, f)
        if res == "halted":
            print("로봇은 그 자리에 있어요. 왜 멈췄는지 먼저 보세요")
            again = rt.Watch(cam)
            with again:
                f.trace = []
                back = f.recover(rt.ask, again)
            save("recover", "ok" if back else "halted", "", f)
        return 0 if res == "ok" else 1
    except path.NoWay as e:
        print(f"출발하지 않음: {e}")
        return 1
    finally:
        cam.close()


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)                                           # 통신 스레드가 남아 끝날 때 Aborted가 나는 것을 막는다. 팔은 이미 서 있다
