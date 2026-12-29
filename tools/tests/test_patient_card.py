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


def test_each_patient_has_their_own_card(tmp_path, capsys):
    import json
    import pytest
    mine = [x for x in FULL if x not in ("--patient", "demo-01")]
    assert patient_card.main(["--for", "demo-02", *mine], tmp_path) == 0
    assert "patient: demo-02" in (tmp_path / "data/patient/demo-02/card.yaml").read_text(encoding="utf-8")
    assert not (tmp_path / "data/patient/card.yaml").exists()
    for bad in (["--for", "demo-09"], ["--for", "demo-02", *FULL]):       # 모르는 환자, 이름이 다른 카드
        with pytest.raises(SystemExit):
            patient_card.main(bad, tmp_path)
    (tmp_path / "data/patient/who.json").write_text(json.dumps({"id": "demo-02"}), encoding="utf-8")
    capsys.readouterr()
    assert patient_card.main([], tmp_path) == 0 and "demo-02" in capsys.readouterr().out      # 안 적으면 지금 고른 환자
