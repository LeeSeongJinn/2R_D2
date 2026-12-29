"""⚠ 이 프로그램은 로봇과 그리퍼를 움직이고 --feed는 사람 쪽으로 간다 (--check, --mock 제외). 사람이 비상정지 버튼 옆에서 직접 실행한다.

먹여주기 동작만: 과자 위로 가서 재기 → 홈 → 얼굴 재기 → 집기 → 얼굴 다시 재기 → 입 쪽으로 가며 계속 재기 → 입 앞 18cm에서 기다리기 → 물고 당기면 놓기 → 홈.
동작은 로봇 서버(fetch_server.py --real)와 같은 bedside_robot/feeding/run.py Feeder.run이고 설정도 같다. 다르면 안 된다 (2026-12-28 사용자.
tools/tests/test_feed_motion.py가 두 프로그램의 이동 명령·한계를 비교한다). 음성, 환자 카드, 알레르기 검사는 없다 (2026-12-28 사용자: 동작만).
그래서 --feed에는 과자 성분을 알고 먹어도 되는 시험자 본인만 앉는다. 환자에게 쓰지 않는다. 고정 카메라의 사람 감시도 없다.
feeding.yaml approved가 true일 때만 실제 팔이 출발한다. 힘 한계도 서버와 같다 (feeding.yaml force_n, empty).

  python tools/act/feed_motion.py --mock                   가짜 팔 (장비를 안 움직임)
  tools/robot/arm_run.sh tools/act/feed_motion.py --check  로봇을 움직이지 않는다: 연결, 스캔 자리까지의 길, 승인 여부
  tools/robot/arm_run.sh tools/act/feed_motion.py --empty  사람 없이 전체 동작. 입 자리는 지어낸 값(feeding.yaml mock.mouth). 40초 기다렸다가 과자를 도로 둔다
  tools/robot/arm_run.sh tools/act/feed_motion.py --feed   사람에게. 얼굴을 재며 간다. 얼굴 사진은 저장하지 않는다
창에 얼굴 인식(초록 점: 찾음, 빨간 점: 못 잼, 노란 십자: 입)과 과자에서 입까지의 거리를 그린다. 로봇 서버와 같은 그림(feeding/view.py)이고 팔을 움직이는 데는 쓰지 않는다.
움직이는 동안 멈추기: 비상정지, Ctrl+C, 카메라 창에서 스페이스나 글자 키.
"""
import argparse
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

import feed_pick_trial as pick
from feed_pick_trial import ROOT, config_path, load_config, path


class NoOne:
    """run()의 hold: 고정 카메라의 사람 감시도, '다 먹었어'도 없다 (wait_s가 지나면 과자를 도로 둔다)."""

    def begin(self, feeding=False, settle=0.0) -> None:
        pass

    def finished(self) -> bool:
        return False

    def __call__(self) -> str:
        return ""


class FeedMotion(pick.PickTrial):
    """Feeder.run 그대로 돌리고 구간마다의 힘만 적는다."""
    view = None                                              # 얼굴 인식을 그리는 FeedView (show)
    blind = staticmethod(lambda: "")                       # 손목 카메라가 끊겼으면 이유

    def feed(self, watch) -> tuple:
        """(결과, 글). handed: 건네고 홈. missed: 과자를 도로 두고 홈. refused: 출발 안 함. halted·gone: 그 자리에 섬."""
        self.trace, self.leg, now = [], "", ["working"]

        def stop() -> str:                                   # 서버처럼, 입 앞에 서기 전까지는 손목 카메라가 끊겨도 멈춘다
            return watch() or (self.blind() if now[0] == "working" else "")
        try:
            res, msg = self.run(stop, self.tell, lambda state: now.__setitem__(0, state), NoOne())
        except RuntimeError as e:                            # 그리퍼 오류, 카메라가 끊긴 것
            self.arm.stop()
            res, msg = "halted", str(e)
        return res, f"{msg} (단계: {self.leg})" if res in ("halted", "gone") else msg


    def tell(self, text: str) -> None:
        print(text, flush=True)
        if self.view:
            self.view.say(text)


BAR = 40                                                     # 그림 위에 붙이는 검은 띠 [화소]. 여기에 Watch가 'SPACE = STOP'을 쓴다


class Screen:
    """rt.Watch에 넘기는 카메라. 얼굴 인식을 그린 사진이 있으면 그것을, 없으면 카메라 사진을 준다."""

    def __init__(self, cam, view):
        self.cam, self.view = cam, view

    def __call__(self) -> tuple:
        import cv2
        img, t = self.cam()[:2]
        jpg = self.view.jpg() if self.view else None
        if jpg:
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        return (None if img is None else cv2.copyMakeBorder(img, BAR, 0, 0, 0, cv2.BORDER_CONSTANT)), t


def show(f: FeedMotion, cam) -> Screen:
    """얼굴 인식 그림을 켠다 (fetch_server.py와 같은 FeedView). 안 되면 카메라 사진만 보인다. 먹여주기는 그대로 한다."""
    from bedside_robot.feeding import camera
    try:
        c = f.c
        f.view = camera.viewer(ROOT, f.arm, cam, c["limits"]["links"], c["stick"], c["stop"]["gap"])
        f.view.start()
    except Exception as e:
        print(f"얼굴 화면을 켜지 못했어요: {e}", flush=True)
        f.view = None
    measure, view = f.measure, f.view

    def checked():
        m = measure()
        if view:
            view.checked(m)
        return m
    f.measure = checked
    return Screen(cam, view)


class Refresh:
    """입을 재는 몇 초 동안에도 창이 멈추지 않게, 사진을 읽을 때마다 draw()를 부르는 카메라."""

    def __init__(self, cam):
        self.cam, self.draw = cam, lambda: None

    def read(self):
        self.draw()
        return self.cam.read()

    def depth(self):
        return self.cam.depth()


def made_up(c: dict):
    """사람 없이 돌릴 때의 입 (feeding.yaml mock)."""
    a = np.radians(c["mock"]["face_deg"])
    m = SimpleNamespace(point=np.array(c["mock"]["mouth"], float), facing=np.array([np.cos(a), np.sin(a), 0.0]))
    return lambda: m


class Pretend:
    """--empty: 지어낸 입이 늘 그 자리에 보이는 Follow. 사람에게 갈 때와 같은 동작이 되게."""

    def __init__(self, mouth):
        self.mouth = mouth

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def recent(self) -> list:
        return [(time.monotonic(), self.mouth().point)] * 3


def build(arm, cam, c: dict, cfg: dict, mouth=None) -> FeedMotion:
    """fetch_server.py RealBackend._snack과 같은 준비. mouth: 지어낸 입 (없으면 손목 카메라로 잰다)."""
    from bedside_robot.feeding import camera
    links, f_cam = c["limits"]["links"], Refresh(cam)
    arm.g.g["force_n"], arm.speed = c["snack"]["force_n"], c["speed"]
    arm.g.g["close_still_s"] = c["snack"]["close_still_s"]
    f = FeedMotion(arm, c, mouth or camera.measurer(ROOT, arm, f_cam, links), scan=True, find=camera.finder(ROOT, arm, cam, links, c["plate"], c["snack"]))
    if mouth is None:                                        # 지어낸 입이면 카메라로 확인할 얼굴이 없으므로 늘 '있다'고 본다 (Pretend)
        try:
            f.follow = camera.follower(ROOT, arm, cam, links)
        except Exception as e:
            print(f"움직이며 얼굴 재기를 켜지 못했어요: {e}", flush=True)
    else:
        f.follow = Pretend(mouth)
    f.eyes = f_cam
    f.blind = lambda: "손목 카메라가 끊겼어요" if time.monotonic() - cam()[1] > cfg["fetch"]["camera_lost_s"] else ""
    return f


def mock() -> int:
    from bedside_robot.act_mock import MockJointArm
    c = path.settings(ROOT)
    for s in (c["speed"], c["speed"]["low"]):
        s["tip_max"] = 1e9                                   # 가짜 팔은 빨리 움직인다
    arm = MockJointArm(c["start_joints"], held_width=c["snack"]["thick"], fast=20.0)
    f = FeedMotion(arm, c, made_up(c), mock=True, scan=True, follow=Pretend(made_up(c)), bite=lambda t: t > 0.5,
                   find=lambda: (0.44, -0.01, 10.0, {"at": [0.44, -0.01], "radius": 0.09, "top": 0.0}))
    res, msg = f.feed(lambda: "")
    print(res, msg, arm.grips)
    return 0 if res == "handed" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    for k in ("--mock", "--check", "--empty", "--feed"):
        g.add_argument(k, action="store_true")
    a = ap.parse_args()
    if a.mock:
        return mock()
    import real_trial as rt
    from fetch_server import zones
    cfg, real = zones(load_config(config_path(ROOT, "act.yaml")), "real"), load_config(config_path(ROOT, "real.yaml"))
    c = path.settings(ROOT, cfg)
    if not a.check and c["approved"] is not True:
        print("출발하지 않음: 먹여주기는 아직 승인 전이에요 (feeding.yaml approved)")
        return 1
    rt.warn_zones()
    cam = rt.topic_camera()
    if cam is None:
        print("카메라 토픽이 꺼져 있어요. 다른 터미널에서 tools/robot/camera_topic.sh를 켜 주세요")
        return 1
    try:
        arm = rt.connect(cfg, real)
        f = build(arm, cam, c, cfg, made_up(c) if a.empty else None)
        if a.check:
            f.way()
            print(f"연결과 얼굴 모델, 스캔 자리까지 길 검사 통과. 홈: {'예' if f._home() else '아니오'}, 승인(approved): {c['approved']}. 로봇은 움직이지 않았어요")
            return 0
        if not f._home() or arm.width() < c["gripper"]["open_min"]:
            print("홈이 아니거나 그리퍼가 닫혀 있어요. 사람 없이 tools/act/feed_pick_trial.py --home을 먼저 해 주세요")
            return 1
        who = ("앉은 사람이 과자 성분을 알고 먹어도 되는 시험자 본인이고, 다른 사람이 비상정지 옆에 있습니까? ⚠ 과자를 집어 입 앞 18cm까지 갑니다" if a.feed
               else "비상정지 옆에 있고, 테이블 근처와 사람 앉는 자리에 아무도 없습니까? ⚠ 과자를 집어 사람 앉는 자리 앞까지 갑니다")
        if not rt.ask(f"다른 PC의 로봇 서버를 껐고, {who}"):
            return 1
        watch = rt.Watch(show(f, cam))
        f.eyes.draw = watch                                  # 키를 누르면 다음 확인 때 멈춘다
        try:
            with watch:
                res, msg = f.feed(watch)
        finally:
            f.eyes.draw = lambda: None
            if f.view:
                f.view.stop()
        print(res, msg, flush=True)
        kind = "feed" if a.feed else "empty"
        pick.save(kind, res, msg, f)
        if res in ("halted", "gone"):
            print("로봇은 그 자리에 있어요. 왜 멈췄는지 먼저 보고, 앉은 사람은 비켜 주세요")
            again = rt.Watch(cam)
            with again:
                f.trace = []
                back = f.recover(rt.ask, again)
            pick.save("recover", "ok" if back else "halted", "", f)
        return 0 if res == "handed" or (a.empty and res == "missed") else 1
    except path.NoWay as e:
        print(f"출발하지 않음: {e}")
        return 1


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)                                           # 통신 스레드가 남아 끝날 때 Aborted가 나는 것을 막는다. 팔은 이미 서 있다
