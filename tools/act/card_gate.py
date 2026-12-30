"""로봇 서버의 환자 카드 검사. 시선 화면처럼 manager·robot 노드를 거치지 않고 온 요청도 같은 규칙(bedside_core/safety/patient.py)으로 막는다."""
from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime

from bedside_core.safety.patient import check_delivery


class CardGate:
    def __init__(self, store, max_age_h: float, every_s: float, labels: dict, backend: str = ""):
        """labels: 서버의 물건(bottle…) → 환자 쪽 이름(water…). backend: 간호사 화면 서버 주소."""
        self.store, self.max_age_h, self.every_s, self.labels, self.backend = store, max_age_h, every_s, labels, backend
        self.checked, self.why = 0.0, ""

    def item(self, task: str):
        """환자 쪽 물건 정보. 모르면 None."""
        return self.store.items().get(self.labels.get(task))

    def refuse(self, task: str) -> str:
        """주면 안 되는 이유. 없으면 ""."""
        item, now = self.item(task), datetime.now()
        if item is None:
            return "환자에게 주어도 되는지 모르는 물건이에요"
        return check_delivery(self.store.card(), item, self.store.used_ml(now), now, self.max_age_h).reason

    def changed(self, task: str) -> str:
        """가는 동안 카드가 바뀌었는지 every_s마다 본다. 카드를 못 읽은 것은 출발할 때 확인했으므로 여기서는 멈추지 않는다 (robot 노드와 같다)."""
        if time.monotonic() - self.checked >= self.every_s:
            self.checked = time.monotonic()
            self.why = self.refuse(task) if self.store.card() is not None else ""
        return f"환자 상태가 바뀌었어요: {self.why}" if self.why else ""

    def handed(self, task: str) -> None:
        item = self.store.items().get(self.labels[task])
        if item and item.intake == "drink":
            self.store.record_intake(item.label, item.ml, datetime.now())

    def tell(self, reason: str) -> bool:
        """간호사 화면에 알린다. 꺼져 있으면 False."""
        if not self.backend:
            return False
        try:
            body = json.dumps({"kind": "거부", "reason": reason}).encode()
            with urllib.request.urlopen(urllib.request.Request(self.backend + "/alerts", body, {"Content-Type": "application/json"}), timeout=0.5) as r:
                return r.status == 200
        except OSError:
            return False


def make_gate(root, mode: str, act: dict, kind: str = "file", patient_id: str = "") -> CardGate:
    """root: 카드와 기록을 둔 저장소 최상위. mode: mock | real."""
    from bedside_core.config import config_path, load_config
    from bedside_core.store import make_store
    cfg = load_config(config_path(root, "common.yaml"), config_path(root, f"{mode}.yaml"))
    b = cfg["backend"]
    host = "127.0.0.1" if b["host"] == "0.0.0.0" else b["host"]
    return CardGate(make_store(cfg, root, kind, patient_id), cfg["card_max_age_h"], cfg["card_recheck_s"],
                    {act["fetch"]["items"][name]: label for d in (cfg["fetch_link"], cfg["fetch_link"]["closer"]) for label, name in d["items"].items()} | {"pour": "water"}, f"http://{host}:{b['port']}")
