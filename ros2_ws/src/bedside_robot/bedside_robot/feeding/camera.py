"""손목 카메라로 입 자리를 재고(bedside_perception/mouth.py) 접시의 과자를 찾는다(bedside_perception/snack.py). 로봇에 명령하지 않는다. 사진은 저장하지 않는다."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from bedside_core.config import config_path, load_config
from bedside_core.safety import joint_path

from .path import NoWay

STILL = 0.001            # 사진을 받는 동안 관절이 이보다 돌면 움직이는 중 [rad]


def measurer(root, arm, cam, links):
    """부르면 입을 재서 Mouth를 돌려주는 함수. 못 재면 NoWay(이유). cam: tools/act/cam.py TopicCamera (사진과 깊이를 같은 순간으로 준다)."""
    from bedside_perception import mouth
    c = load_config(config_path(root, "perception.yaml"))["mouth"]
    hand, tcp = np.load(config_path(root, "perception.yaml").parent / "flange_to_cam.npy"), load_config(config_path(root, "real.yaml"))["arm"]["tcp_length"]
    faces = mouth.Faces(Path(load_config(config_path(root, "common.yaml"))["human"]["models"]).expanduser())

    def shot():
        before = arm.joints()
        img, mm, _ = cam.read()
        now = arm.joints()
        if np.abs(now - before).max() > STILL:
            raise mouth.NotSeen("팔이 움직이는 중이라 재지 않아요")
        fx, fy, cx, cy = cam.depth()[1]
        return mouth.measure(faces(img), mm * 0.001, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), joint_path.camera(now, links, hand, tcp), c)

    def measure():
        try:
            return mouth.find(shot, c)
        except mouth.NotSeen as e:
            raise NoWay(str(e)) from e
    return measure


def finder(root, arm, cam, links, plate: dict, snack: dict, seen=None):
    """부르면 홈 자세의 손목 카메라 깊이로 접시를 찾고 그 위에 세운 과자를 찾아 (x, y, 쥘 방향[도], 접시)를 돌려주는 함수 (bedside_perception/snack.py). 못 찾으면 NoWay(이유).
    자리와 방향은 늘 깊이로 잰다. 깊이는 과자인지 다른 물건인지 구별하지 못하고, 높이와 꼭대기 크기로만 거른다.
    seen(사진, 홈인지) → (과자 윤곽들, 다른 물건 윤곽들): 학습한 모델 (tools/act/eyes.py snack_check). 있으면 모델이 과자라고 한 곳만 재고, 잰 자리에 모델도 과자를 봐야 한다. 못 보거나 모델이 답하지 않으면 NoWay."""
    from bedside_perception import snack as finding
    c = load_config(config_path(root, "perception.yaml"))["snack"]
    hand, tcp = np.load(config_path(root, "perception.yaml").parent / "flange_to_cam.npy"), load_config(config_path(root, "real.yaml"))["arm"]["tcp_length"]
    home = np.asarray(load_config(config_path(root, "act.yaml"))["start_joints"], float)

    def ask(img, q):
        try:
            return seen(img, bool(np.abs(q - home).max() < 0.02))
        except RuntimeError as e:
            raise NoWay(f"과자를 알아보는 모델이 답하지 않아요 ({e})") from e

    def shot():
        before = arm.joints()
        img, mm, _ = cam.read()
        now = arm.joints()
        if np.abs(now - before).max() > STILL:
            raise finding.NotSeen("팔이 움직이는 중이라 찾지 않아요")
        fx, fy, cx, cy = cam.depth()[1]
        return finding.look(mm * 0.001, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), joint_path.camera(now, links, hand, tcp), plate, snack, c,
                            None if seen is None else ask(img, now))

    def find():
        try:
            s = finding.find(shot, c)
        except finding.NotSeen as e:
            raise NoWay(str(e)) from e
        if seen is not None and not agreed(s):
            raise NoWay("선 것이 과자로 보이지 않아요")
        return s.x, s.y, s.yaw, s.plate.as_dict()

    def agreed(s) -> bool:
        """깊이로 찾은 자리를 모델도 과자로 보는지. 한 장에서 놓칠 수 있어 frames장까지 본다."""
        for _ in range(c["frames"]):
            before = arm.joints()
            img, _, _ = cam.read()
            q = arm.joints()
            if np.abs(q - before).max() > STILL:
                continue
            fx, fy, cx, cy = cam.depth()[1]
            T = joint_path.camera(q, links, hand, tcp)
            p = (np.array([s.x, s.y, s.top - c["seen_below_m"]]) - T[:3, 3]) @ T[:3, :3]
            u, v, r = int(round(fx * p[0] / p[2] + cx)), int(round(fy * p[1] / p[2] + cy)), c["seen_px"]
            masks, _ = ask(img, q)
            if any(np.asarray(m)[max(v - r, 0):v + r + 1, max(u - r, 0):u + r + 1].any() for m in masks):
                return True
        return False
    return find


def follower(root, arm, cam, links):
    """움직이는 동안 입을 계속 재는 Follow (follow.py). 얼굴 모델을 따로 하나 만든다 (한 모델을 두 스레드가 같이 부르면 안 된다)."""
    from bedside_perception import mouth

    from .follow import Follow
    c = load_config(config_path(root, "perception.yaml"))["mouth"]
    hand, tcp = np.load(config_path(root, "perception.yaml").parent / "flange_to_cam.npy"), load_config(config_path(root, "real.yaml"))["arm"]["tcp_length"]
    faces = mouth.Faces(Path(load_config(config_path(root, "common.yaml"))["human"]["models"]).expanduser())
    return Follow(cam, arm.heard, lambda q: joint_path.camera(q, links, hand, tcp), faces, c)


def viewer(root, arm, cam, links, stick: float, gap: float, faces=None):
    """먹여주기 동안 손목 카메라 사진에 얼굴 인식과 과자→입 거리를 그리는 FeedView (view.py). 그림만 하고 저장하지 않는다.
    faces: 앞에서 만든 mouth.Faces를 다시 쓴다 (없으면 만든다. 입 재기와 같은 것을 쓰면 두 스레드가 한 모델을 같이 부르게 되어 따로 둔다)."""
    from bedside_perception import mouth

    from .view import FeedView
    c = load_config(config_path(root, "perception.yaml"))["mouth"]
    hand, tcp = np.load(config_path(root, "perception.yaml").parent / "flange_to_cam.npy"), load_config(config_path(root, "real.yaml"))["arm"]["tcp_length"]
    faces = faces or mouth.Faces(Path(load_config(config_path(root, "common.yaml"))["human"]["models"]).expanduser())

    def joints():
        """그림은 다른 스레드가 그린다. 그때 두산 함수(arm.joints)를 부르면 일하는 스레드가 'Executor is already spinning'으로 죽는다 (실물 2026-12-28).
        그래서 토픽으로 받아 둔 마지막 관절값만 쓴다. 없거나 오래됐으면 그 장은 그리지 않는다."""
        if not hasattr(arm, "_last"):                        # 가짜 팔
            return arm.joints()
        last = arm._last
        if last is None or time.monotonic() - last[0] > 0.5:
            raise RuntimeError("관절값이 오지 않아요")
        return last[1]
    return FeedView(cam, joints, lambda q: joint_path.camera(q, links, hand, tcp), links, faces, c, stick, gap)
