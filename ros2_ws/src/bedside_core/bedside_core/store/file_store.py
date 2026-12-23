"""파일 저장소 (mock용). robot과 manager가 같은 파일을 읽는다. PostgreSQL은 같은 메서드로 바꿔 넣는다."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml

from ..safety.patient import Card, Item


class FileStore:
    def __init__(self, card_path, items_path, intake_path):
        self.card_path, self.items_path, self.intake_path = map(Path, (card_path, items_path, intake_path))

    def card(self) -> Optional[Card]:
        """매번 다시 읽는다. 못 읽으면 None."""
        try:
            d = yaml.safe_load(self.card_path.read_text(encoding="utf-8"))
            at = d["updated_at"]
            if not isinstance(at, datetime):
                at = datetime.fromisoformat(at)
            allergies = d.get("allergies")
            return Card(str(d["patient"]), d.get("npo"), d.get("swallow"), d.get("head_up"),
                        d.get("fluid_limit_ml"),
                        tuple(allergies) if isinstance(allergies, list) else None,
                        at.replace(tzinfo=None))
        except Exception:
            return None

    def items(self) -> dict:
        d = yaml.safe_load(self.items_path.read_text(encoding="utf-8"))
        return {k: Item(k, tuple(v["names"]), v["intake"], v["ml"], tuple(v["ingredients"])) for k, v in d.items()}

    def used_ml(self, now: datetime) -> Optional[float]:
        """오늘 전달한 마실 것의 양. 기록을 못 읽으면 None."""
        if not self.intake_path.exists():
            return 0
        try:
            rows = [json.loads(x) for x in self.intake_path.read_text(encoding="utf-8").splitlines() if x]
            return sum(r["ml"] for r in rows if r["ts"][:10] == now.date().isoformat())
        except Exception:
            return None

    def record_intake(self, label: str, ml: float, now: datetime) -> None:
        self.intake_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.intake_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "ml": ml, "ts": now.isoformat()}, ensure_ascii=False) + "\n")
