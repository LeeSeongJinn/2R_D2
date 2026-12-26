import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import patient_card  # noqa: E402

FULL = ["--by", "A", "--patient", "demo-01", "--npo", "no", "--swallow", "normal", "--head-up", "yes", "--fluid-limit", "1500", "--allergies", ""]


def test_card_is_written_and_unnamed_fields_are_kept(tmp_path, capsys):
    assert patient_card.main([], tmp_path) == 0 and "카드가 없어요" in capsys.readouterr().out
    assert patient_card.main(FULL, tmp_path) == 0
    card = tmp_path / "data/patient/card.yaml"
    assert "npo: false" in card.read_text(encoding="utf-8")
    import time
    time.sleep(1.1)                                       # 같은 초의 두 저장은 거부한다
    assert patient_card.main(["--by", "A", "--npo", "yes"], tmp_path) == 0
    text = card.read_text(encoding="utf-8")
    assert "npo: true" in text and "patient: demo-01" in text and "fluid_limit_ml: 1500" in text
