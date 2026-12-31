"""고른 환자의 카드로 가져다줘도 되는지 본다. 규칙은 로봇 노드, 로봇 서버와 같다 (bedside_core/safety/patient.py). 로봇을 움직이지 않는다.

환자는 화면에서 고른 사람(data/patient/who.json)이고, 카드와 마신 양은 config.yaml의 card.store(neo4j | file)에서 읽는다. DB에 연결되지 않으면 이 PC에 저장한 것을 쓴다 (2026-12-31 사용자 결정). 그것도 없으면 가져다주지 않는다.
"""
from __future__ import annotations

import time
from dataclasses import replace
from datetime import datetime

from card_gate import CardGate

from .settings import C

LABELS = {"휴지": "tissue", "컵": "cup", "물": "water", "충전기": "charger", "과자": "snack"}         # 할 일 → 환자 쪽 물건 이름 (items.yaml, DB의 Product)
WAIT_S, WRITE_S = C["card"]["wait_s"], C["card"]["write_s"]
UNCHECKED_OK = C["card"]["unchecked_ok"]


class Card(CardGate):
    spare: dict = {}                                              # DB에 없는 물건을 찾을 items.yaml의 목록 (UNCHECKED_OK만)

    def _known(self, task: str):
        """성분을 적힌 그대로 둔 물건 정보."""
        return super().item(task) or (self.spare.get(LABELS[task]) if task in UNCHECKED_OK else None)

    def item(self, task: str):
        item = self._known(task)
        return replace(item, ingredients=()) if item and item.ingredients is None and task in UNCHECKED_OK else item

    def note(self, task: str) -> str:
        """성분을 모른 채 주는 것이면 옆 사람에게 보일 말. 아니면 ""."""
        item, card = self._known(task), self.store.card()
        if task not in UNCHECKED_OK or item is None or item.ingredients is not None or card is None:
            return ""
        avoid = ", ".join(dict.fromkeys([*(card.allergies or ()), *card.forbidden]))
        return f" {task}의 성분은 확인하지 않았습니다. 드실 분이 피해야 하는 성분: {avoid or '카드에 없음'}"

    def name(self) -> str:
        """고른 환자의 이름. 아무도 안 골랐거나 모르면 ""."""
        who = getattr(self.store, "who", None)
        return (who.name() or "") if who else ""

    def refuse(self, task: str) -> str:
        """주면 안 되는 이유. 없으면 "". 와이파이가 잠깐 느린 것이면 WAIT_S까지 다시 읽어 보고 정한다."""
        end = time.monotonic() + WAIT_S
        while (self.store.card() is None or self.store.used_ml(datetime.now()) is None or not self.store.items()) and time.monotonic() < end:
            time.sleep(0.05)
        return super().refuse(task)

    def patient(self):
        """고른 환자. 아무도 안 골랐으면 "", 알 수 없으면 None."""
        who = getattr(self.store, "who", None)
        return who.id() if who else ""

    def record(self, task: str, whose) -> str:
        """건넨 마실 것을 whose의 오늘 마신 양에 적는다. 적지 못한 이유, 없으면 ""."""
        item = self.store.items().get(LABELS[task])
        if item is None or item.intake != "drink":
            return ""
        if self.patient() != whose:                               # 저장소는 지금 고른 환자에게 적는다. 다른 사람에게 적지 않는다
            return "가져다주는 사이에 환자가 바뀌었어요"
        try:
            self.handed(task)
        except OSError as e:
            return str(e)
        end = time.monotonic() + WRITE_S                          # DB에는 뒤에서 적는다. 다 적혀야 합을 다시 읽을 수 있다
        while self.store.used_ml(datetime.now()) is None:
            if time.monotonic() > end:
                return "DB에 적혔는지 확인하지 못했어요"
            time.sleep(0.05)
        return ""


def given(result: str, why: str) -> bool:
    """환자가 물건을 받았는지. 놓은 뒤에 멈춘 것도 받은 것이다."""
    return result == "done" or (result == "poured" and "건네지 못함" not in why) or (result == "halted" and "놓음" in why)


def open_card(root) -> Card:
    from bedside_core.config import config_path, load_config
    from bedside_core.store import make_store
    cfg = load_config(config_path(root, "common.yaml"), config_path(root, "real.yaml"))
    card = Card(make_store(cfg, root, C["card"]["store"], local=True), cfg["card_max_age_h"], cfg["card_recheck_s"], LABELS)
    card.spare = make_store(cfg, root, "file").items()
    return card
