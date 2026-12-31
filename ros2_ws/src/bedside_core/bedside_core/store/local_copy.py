"""DB에 연결되지 않으면 이 PC에 저장한 환자 데이터를 쓴다 (2026-12-31 사용자 결정. 통합 프로그램과 그 화면만. 전에는 거절했다).

DB를 읽을 때마다 바뀐 것을 data/patient/<id>/db_copy.json에 남긴다. 끊기면 그것을, 없으면 card.yaml(FileStore)을 쓴다.
DB가 답했는데 카드가 없거나 잘못된 것은 연결 문제가 아니므로 전처럼 None이다 (거절).
마신 양은 DB에서 마지막으로 읽은 합에, 그 뒤 이 PC에서 적은 것을 더한다. 끊긴 동안 DB에서 바뀐 금식, 알레르기는 모른다.
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..safety.patient import Card

log = logging.getLogger(__name__)


class LocalCopy:
    def __init__(self, db, files):
        """db: Neo4jStore. files: 같은 환자를 보는 FileStore."""
        self.db, self.files, self.who, self._told = db, files, db.who, False

    @property
    def patient_id(self) -> Optional[str]:
        return self.db.patient_id

    def close(self) -> None:
        self.db.close()

    def _down(self, read: tuple) -> bool:
        """read: (조회를 시작한 시각, 환자, …). 요즘 성공한 조회가 없으면 끊긴 것이다. 환자를 막 바꿔 아직 새로 읽지 않은 것은 아니다."""
        down = read[1] is None or time.monotonic() - read[0] > self.db.timeout_s
        if down and not self._told:
            log.warning("DB에 연결되지 않아 이 PC에 저장한 환자 데이터를 씁니다")
        self._told = down
        return down

    def _path(self) -> Optional[Path]:
        return Path(self.files.by_patient.format(id=self.patient_id)) / "db_copy.json" if self.files.by_patient and self.patient_id else None

    def _read(self) -> dict:
        try:
            d = json.loads(self._path().read_text(encoding="utf-8"))
            return d if d["patient"] == self.patient_id else {}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return {}

    def _keep(self, whose: str, **new) -> None:
        """whose의 것을 남긴다. 바뀐 것이 없으면 쓰지 않는다."""
        old, path = self._read(), self._path()
        if path is None or whose != self.patient_id or all(old.get(k) == v for k, v in new.items()):
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")            # 화면과 통합 프로그램이 같이 쓴다. 반쯤 쓴 것을 보지 않게 바꿔 끼운다
            tmp.write_text(json.dumps({**old, "patient": whose, **new}, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
        except OSError as e:
            log.warning("환자 데이터를 이 PC에 남기지 못했어요: %s", type(e).__name__)

    def card(self) -> Optional[Card]:
        read, card = self.db._card, self.db.card()
        if card is not None:
            if card.updated_at is not None:
                self._keep(card.patient, card={**card.__dict__, "allergies": None if card.allergies is None else list(card.allergies),
                                               "forbidden": list(card.forbidden), "updated_at": card.updated_at.isoformat()})
            return card
        if not self._down(read):
            return None
        try:
            d = self._read()["card"]
            return Card(**{**d, "allergies": None if d["allergies"] is None else tuple(d["allergies"]), "forbidden": tuple(d["forbidden"]),
                           "updated_at": datetime.fromisoformat(d["updated_at"])})
        except (KeyError, TypeError, ValueError):
            card = self.files.card()
            return card if card and card.patient == self.patient_id else None

    def items(self) -> dict:
        return self.db.items() or self.files.items()

    def used_ml(self, now: datetime) -> Optional[float]:
        read, total = self.db._used, self.db.used_ml(now)
        if total is not None:
            old = self._read().get("used") or {}
            if (old.get("day"), old.get("ml")) != (now.date().isoformat(), total):
                self._keep(self.patient_id, used={"day": now.date().isoformat(), "ml": total, "at": now.isoformat()})
            return total
        if not self._down(read):
            return None
        kept = self._read().get("used") or {}
        if kept.get("day") != now.date().isoformat():
            return self.files.used_ml(now)
        try:
            rows = [json.loads(x) for x in self.files._paths()[2].read_text(encoding="utf-8").splitlines() if x]
            return kept["ml"] + sum(r["ml"] for r in rows if r["ts"] > kept["at"] and r["ts"][:10] == kept["day"])
        except FileNotFoundError:
            return kept["ml"]
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def record_intake(self, label: str, ml: float, now: datetime) -> None:
        self.files.record_intake(label, ml, now)                       # 이 PC에 먼저. DB에는 뒤에서 적고, 끊겼으면 이어질 때까지 다시 해 본다
        self.db.record_intake(label, ml, now)
