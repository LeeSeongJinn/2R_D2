"""환자 고르기. 고른 것은 파일 하나에 적고 (bedside_core/store/who.py) 음성·manager·robot이 읽는다. ROS를 모른다."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from bedside_core.safety.patient import check_delivery, too_old

# 거절 이유의 일부 → 물건 칸에 쓰는 짧은 말 (bedside_core/safety/patient.py). 앞의 것이 먼저
SHORT = (("금식 중", "금식 중"), ("삼키기 어려운", "삼키기 어려움"), ("넘게 돼요", "오늘 한도 넘음"), ("알레르기가 있는", "알레르기"), ("드시면 안 되는", "먹으면 안 됨"))


class Patients:
    def __init__(self, who, store, voices, max_age_h: float | None, clock=datetime.now):
        """store: 지금 환자의 카드를 읽는 것 (bedside_core.store). voices: 등록한 목소리 파일 (없어도 된다)."""
        self.who, self.store, self.voices, self.max_age_h, self.clock = who, store, Path(voices), max_age_h, clock
        self._seen, self._enrolled = None, []

    def enrolled(self) -> list:
        """목소리를 등록한 이름들. 파일이 바뀌었을 때만 다시 읽는다."""
        try:
            at = self.voices.stat().st_mtime_ns
            if at != self._seen:
                import numpy as np
                with np.load(self.voices) as saved:
                    self._enrolled = sorted({str(n) for n in saved["names"]})
                self._seen = at
        except (OSError, ValueError, KeyError):
            self._seen, self._enrolled = None, []
        return self._enrolled

    def cannot(self, card) -> dict:
        """{물건: 지금 줄 수 없는 짧은 이유}. 화면에 보이기만 한다. 막는 것은 manager와 robot이다."""
        now, out = self.clock(), {}
        used = self.store.used_ml(now)
        for label, item in self.store.items().items():
            why = check_delivery(card, item, used, now, self.max_age_h).reason
            if why:
                out[label] = next((short for part, short in SHORT if part in why), "확인 필요")
        return out

    def view(self) -> dict:
        """화면에 그릴 것. problem: 고른 환자에게 빠진 것. cannot: 받을 수 없는 물건."""
        now, voices = self.who.id(), self.enrolled()
        people = [{"id": i, "name": n, "voice": n in voices} for i, n in self.who.names.items()]
        if not now:
            return {"id": "", "name": "", "people": people, "problem": "" if now == "" else "지금 환자를 알 수 없어요. 다시 골라 주세요"}
        name, card, missing = self.who.names[now], self.store.card(), []
        if card is None or too_old(card, self.clock(), self.max_age_h):
            missing.append("환자 카드가 없어서 가져다 드릴 수 없어요" if card is None else "환자 카드가 오래돼서 가져다 드릴 수 없어요")
        if name not in voices:
            missing.append("목소리가 등록되지 않아 말로 시킬 수 없어요")
        return {"id": now, "name": name, "people": people, "problem": " · ".join(missing), "cannot": self.cannot(card) if card else {}}

    def choose(self, patient_id, free: bool) -> int:
        """HTTP 상태 코드. free: 로봇이 쉬고 있나."""
        if not isinstance(patient_id, str) or patient_id not in self.who.names:
            return 400
        if not free:
            return 409
        try:
            self.who.choose(patient_id)
        except OSError:
            return 500
        return 200
