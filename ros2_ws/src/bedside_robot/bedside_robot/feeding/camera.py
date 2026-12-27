"""재는 자세에 선 팔의 손목 카메라로 입 자리를 잰다 (bedside_perception/mouth.py). 로봇에 명령하지 않는다. 사진은 저장하지 않는다."""
from __future__ import annotations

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
