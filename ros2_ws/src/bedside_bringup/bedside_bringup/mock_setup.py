"""mock용 환자 카드를 새로 만든다. 카드의 updated_at이 오래되면 거부되므로 실행할 때마다 채운다."""
from datetime import datetime
from pathlib import Path

import yaml

from bedside_core.config import config_path, load_config


def prepare_mock(root) -> Path:
    root = Path(root)
    cfg = load_config(config_path(root, "common.yaml"), config_path(root, "mock.yaml"))
    f = cfg["files"]
    card = yaml.safe_load((root / cfg["mock"]["card_template"]).read_text(encoding="utf-8"))
    card["updated_at"] = datetime.now().replace(microsecond=0)
    out = root / f["card"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(card, allow_unicode=True), encoding="utf-8")
    (root / f["intakes"]).unlink(missing_ok=True)
    (root / f["who"]).unlink(missing_ok=True)              # 처음에는 아무도 안 고른 것으로
    for p in cfg["patients"]:
        folder = root / f["by_patient"].format(id=p["id"])
        folder.mkdir(parents=True, exist_ok=True)
        mine = {**card, **cfg["mock"]["patients"][p["id"]], "patient": p["id"]}
        (folder / "card.yaml").write_text(yaml.safe_dump(mine, allow_unicode=True), encoding="utf-8")
        (folder / "intakes.jsonl").unlink(missing_ok=True)
    return out
