"""파일 저장소 (mock용). robot과 manager가 같은 파일을 읽는다. PostgreSQL은 같은 메서드로 바꿔 넣는다."""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml

from ..safety.patient import Card, Item


class FileStore:
    def __init__(self, card_path, items_path, intake_path, who=None, by_patient: str = ""):
        """who: 지금 환자 (who.Who). 고른 환자가 있으면 by_patient("…/{id}") 폴더의 card.yaml과 intakes.jsonl을 쓴다."""
        self.card_path, self.items_path, self.intake_path = map(Path, (card_path, items_path, intake_path))
        self.who, self.by_patient = who, by_patient

    def _paths(self):
        """(고른 환자 또는 "", 카드, 섭취 기록). 지금 환자를 알 수 없으면 None."""
        chosen = self.who.id() if self.who else ""
        if chosen is None:
            return None
        if not chosen:
            return "", self.card_path, self.intake_path
        folder = Path(self.by_patient.format(id=chosen))
        return chosen, folder / "card.yaml", folder / "intakes.jsonl"

    def card(self) -> Optional[Card]:
        """매번 다시 읽는다. 못 읽으면 None."""
        try:
            chosen, path, _ = self._paths()
            d = yaml.safe_load(path.read_text(encoding="utf-8"))
            if chosen and d["patient"] != chosen:          # 다른 환자의 카드를 잘못 옮겨 둔 것
                return None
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
        """못 읽으면 빈 목록. 대화는 "물건 정보를 확인할 수 없어요"로 거절하고 간호사를 부른다."""
        try:
            d = yaml.safe_load(self.items_path.read_text(encoding="utf-8"))
            return {k: Item(k, tuple(v["names"]), v["intake"], v["ml"], None if v["ingredients"] is None else tuple(v["ingredients"]))      # None: 확인 안 됨. 그 물건만 거부된다
                    for k, v in d.items()}
        except Exception as e:
            logging.getLogger(__name__).error("물건 정보를 못 읽음: %s", type(e).__name__)
            return {}

    def used_ml(self, now: datetime) -> Optional[float]:
        """오늘 전달한 마실 것의 양. 기록을 못 읽으면 None."""
        paths = self._paths()
        if paths is None:
            return None
        if not paths[2].exists():
            return 0
        try:
            rows = [json.loads(x) for x in paths[2].read_text(encoding="utf-8").splitlines() if x]
            return sum(r["ml"] for r in rows if r["ts"][:10] == now.date().isoformat())
        except Exception:
            return None

    def record_intake(self, label: str, ml: float, now: datetime) -> None:
        paths = self._paths()
        if paths is None:
            raise OSError("지금 환자를 알 수 없어 섭취를 적지 못했어요")
        paths[2].parent.mkdir(parents=True, exist_ok=True)
        with open(paths[2], "a", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "ml": ml, "ts": now.isoformat()}, ensure_ascii=False) + "\n")
