"""고정 배치 인식 (StaticPerception) — 카메라 물체 검출이 안 될 때의 비상용.

- 물체 위치는 config/static_layout.yaml에서 읽는다 (tools/record_layout.py로 만들거나 손으로 쓴다).
- 로봇이 옮긴 결과는 on_executed()로 반영한다 → 다음 명령이 옛 위치를 잡으러 가지 않는다.
- 손 감지는 hands_fn이 있으면(카메라 + MediaPipe) 쓰고, 없으면 빈 목록이다.
  이때 게이트 3은 손을 볼 수 없어서 하드웨어 충돌 감지에만 기댄다 → hands_available=False로 알린다.
"""
from __future__ import annotations

import copy
import time
from typing import Callable, Optional

import yaml

from ..types import Scene, SceneObject


def save_layout(scene: Scene, path: str) -> None:
    items = []
    for o in scene.objects:
        it = {"label": o.label, "pos": [round(float(v), 1) for v in o.pos], "yaw": round(float(o.yaw), 1)}
        if o.tip_dir is not None:
            it["tip_dir"] = [round(float(v), 4) for v in o.tip_dir]
        items.append(it)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump({"objects": items}, f, allow_unicode=True, sort_keys=False)


def load_layout(cfg: dict, path: str) -> list:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    objs, counts = [], {}
    for i, it in enumerate(data.get("objects", [])):
        label = it.get("label")
        if label not in cfg["objects"]:
            raise ValueError(f"{path} {i}번: 모르는 물체 '{label}'")
        oc = cfg["objects"][label]
        n = counts.get(label, 0)
        counts[label] = n + 1
        objs.append(SceneObject(id=f"{label}_{n}", label=label, pos=[float(v) for v in it["pos"]],
                                attrs=list(oc["attrs"]), height=float(oc["height"]),
                                footprint_r=float(oc["footprint_r"]), yaw=float(it.get("yaw", 0.0)),
                                tip_dir=it.get("tip_dir")))
    return objs


class StaticPerception:
    def __init__(self, cfg: dict, objects: list, hands_fn: Optional[Callable[[], list]] = None):
        self.cfg = cfg
        self.objects = objects
        self.hands_fn = hands_fn
        self.hands_available = hands_fn is not None

    def sense(self) -> Scene:
        hands, ok = [], True
        if self.hands_fn is not None:
            try:
                hands = self.hands_fn()
            except Exception:
                ok = False                         # 손을 못 보면 게이트 3이 정지시킨다 (fail-closed)
        return Scene(objects=copy.deepcopy(self.objects), hands=hands, stamp=time.time(),
                     near_mm=float(self.cfg["scene"]["relation_near_mm"]), ok=ok)

    def on_executed(self, steps: list) -> None:
        """실행이 끝난 계획의 단계대로 물체 위치를 갱신한다."""
        for st in steps:
            oid = st["args"]["object"] if isinstance(st, dict) else st.args["object"]
            skill = st["skill"] if isinstance(st, dict) else st.skill
            args = st["args"] if isinstance(st, dict) else st.args
            o = next((x for x in self.objects if x.id == oid), None)
            if o is None:
                continue
            if skill == "place":
                z = self.cfg["zones"][args["zone"]]
                o.pos = [float(z[0]), float(z[1]), float(z[2])]
            elif skill == "handover":
                self.objects.remove(o)
