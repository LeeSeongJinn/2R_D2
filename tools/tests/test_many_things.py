"""여러 물건을 모델 하나에: 설정끼리 맞는지, 데이터 모으기, 이어 배울 모델 고르기. LeRobot 없이 돈다."""
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/act"))
import convert  # noqa: E402
import train_smolvla as ts  # noqa: E402

ROBOT = ROOT / "ros2_ws/src/bedside_robot/config"
read = lambda p: yaml.safe_load(Path(p).read_text(encoding="utf-8"))  # noqa: E731


def test_the_robot_says_exactly_the_sentence_the_model_learned():
    c, act, things = read(ROOT / "tools/config/act.yaml"), read(ROBOT / "act.yaml"), {}
    for f in ("side.yaml", "top.yaml"):
        things |= read(ROBOT / f)["things"]
    many = c["many"]["things"]
    assert many["pour"]["task"] == read(ROBOT / "side.yaml")["record"]["pour"]["task"]      # 붓기는 물건이 아니라 따로 본다 (pour_record.py)
    assert set(many) - {"tissue", "pour"} == {k for k, v in things.items() if v.get("task", "").startswith("pick up") and "label" not in v}      # 녹화할 수 있는 물건은 모두 학습에 들어간다. label이 있는 것(누운 병)은 같은 물건을 규칙으로 잡는 다른 방법이다
    assert many["tissue"]["task"] == c["task"] == act["smolvla"]["task"] and set(act["smolvla"]["knows"]) <= set(many)
    assert {k: v["task"] for k, v in many.items() if k not in ("tissue", "pour")} == {k: things[k]["task"] for k in many if k not in ("tissue", "pour")}
    assert len({v["task"] for v in many.values()}) == len(many)
    assert all(v["raw"] == f"{read(ROBOT / 'side.yaml')['record']['dir']}/{k}" for k, v in many.items() if k != "tissue")      # record_pick.py가 저장하는 곳


def _recording(root, name, x, **meta):
    d = root / name
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"xy": [x, 0], **meta}), encoding="utf-8")
    return d


@pytest.fixture
def two(tmp_path, monkeypatch):
    monkeypatch.setattr(convert, "usable", lambda root: sorted(p for p in Path(root).iterdir()))
    one = lambda n: {"raw": str(tmp_path / n), "since": "", "task": f"pick up the {n}"}  # noqa: E731
    c = {"val_every": 3, "many": {"least": 3, "things": {"cup": one("cup"), "bottle": one("bottle"), "charger": one("charger")}}}
    for n, k in (("cup", 6), ("bottle", 3), ("charger", 2)):
        for i in range(k):
            _recording(tmp_path / n, f"{i:02d}", 300 + 10 * i, object=n, task=f"pick up the {n}")
    return tmp_path, c


def test_few_recordings_are_left_out_and_held_out_ones_come_from_every_thing(two):
    eps, val, skipped = convert.gather(two[1])
    assert [t for t, _, _ in eps] == ["cup"] * 6 + ["bottle"] * 3 and [eps[i][0] for i in val] == ["cup", "cup", "bottle"]
    assert len(skipped) == 1 and "charger: 쓸 수 있는 녹화 2회" in skipped[0]


def test_wrong_sentence_and_synthetic_pictures_stop_the_merge(two):
    root, c = two
    d = _recording(root / "cup", "99", 400, object="cup", task="pick up the bottle")
    with pytest.raises(SystemExit, match="할 일 글"):
        convert.gather(c)
    (d / "meta.json").write_text(json.dumps({"xy": [1, 1], "object": "cup", "task": "pick up the cup", "synthetic": True}), encoding="utf-8")
    with pytest.raises(SystemExit, match="만들어 낸"):
        convert.gather(c)
    assert len(convert.gather(c, synthetic=True)[0]) == 10


def test_continues_only_from_the_model_the_robot_uses(tmp_path):
    for n, b in (("a", b"one"), ("b", b"two")):
        (tmp_path / n).mkdir()
        (tmp_path / n / "model.safetensors").write_bytes(b)
    assert ts.find_model(ts.sha(tmp_path / "b"), [tmp_path / "none", tmp_path]) == tmp_path / "b" and ts.find_model("0" * 64, [tmp_path]) is None


def test_starting_point_keeps_the_tokenizer_and_drops_old_settings(tmp_path):
    old = tmp_path / "old"
    (old / "tokenizer").mkdir(parents=True)
    for n in ("model.safetensors", "train_config.json", "policy_preprocessor.json"):
        (old / n).write_text("{}")
    (old / "config.json").write_text(json.dumps({"type": "smolvla", "input_features": {"x": 1}, "output_features": {}}))
    to = ts.start({"image_wh": [424, 240]}, old, tmp_path / "new")
    ts.start({"image_wh": [424, 240]}, old, tmp_path / "new")                 # 두 번 해도 같다
    assert sorted(p.name for p in to.iterdir()) == ["config.json", "model.safetensors", "policy_preprocessor.json", "tokenizer"] and (to / "tokenizer").is_dir()
    conf = json.loads((to / "config.json").read_text())
    assert conf["output_features"]["action"]["shape"] == [7] and conf["input_features"]["observation.images.wrist"]["shape"] == [3, 240, 424]
    assert json.loads((old / "config.json").read_text())["input_features"] == {"x": 1}         # 원본은 그대로
