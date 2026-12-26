"""실제 로봇용 launch와 준비 점검. launch는 만들어 보기만 하고 실행하지 않는다."""
import importlib.util
import json
import re
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import yaml

launch = pytest.importorskip("launch")
from bedside_bringup import ready                                       # noqa: E402
from bedside_core.config import config_path, load_config               # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
IDLE = {"mode": "real", "state": "idle"}


def plan(**args):
    """real.launch.py가 켤 것들의 명령."""
    spec = importlib.util.spec_from_file_location("real_launch", ROOT / "ros2_ws/src/bedside_bringup/launch/real.launch.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ld, ctx = m.generate_launch_description(), launch.LaunchContext()
    ctx.launch_configurations.update({k: d for k, (d, _) in m.ARGS.items()} | args)
    env = [e for e in ld.entities if isinstance(e, launch.actions.SetEnvironmentVariable)]
    assert launch.utilities.perform_substitutions(ctx, env[0].value) == "60"
    fn = next(e for e in ld.entities if isinstance(e, launch.actions.OpaqueFunction))
    return fn.execute(ctx)


def names(actions):
    from launch_ros.actions import Node
    return sorted(a.node_package if isinstance(a, Node) else launch.utilities.perform_substitutions(launch.LaunchContext(), a.cmd[2]) for a in actions)


def test_real_launch_starts_everything_the_robot_waits_for(monkeypatch):
    monkeypatch.chdir(ROOT)
    assert names(plan(camera="2")) == ["backend.app.nurse_main", "bedside_gaze", "bedside_gaze.human_node", "bedside_manager", "bedside_perception.perception_node",
                                       "bedside_robot", "bedside_voice.voice_node"]
    assert names(plan(human="false", voice="false", perception="false", backend="false")) == ["bedside_gaze", "bedside_manager", "bedside_robot"]


@pytest.mark.parametrize("args", [{}, {"camera": "2", "arm": "mock"}, {"camera": "2", "arm": "fetch"}])
def test_real_launch_refuses(monkeypatch, args):
    monkeypatch.chdir(ROOT)
    with pytest.raises(SystemExit):
        plan(**args)


@pytest.fixture
def root(tmp_path, monkeypatch):
    for n in ("common.yaml", "real.yaml"):
        shutil.copytree(config_path(ROOT, n).parent, config_path(tmp_path, n).parent)
    monkeypatch.delenv("NURSE_PASSWORD", raising=False)
    return tmp_path


def missing(rows):
    return [what for ok, what, _ in rows if ok is False]


def test_nothing_is_measured_yet(root):
    p = config_path(root, "common.yaml")          # 실제 설정값이 채워져도 시험이 바뀌지 않게 비워 놓고 본다
    d = yaml.safe_load(p.read_text())
    d["workspace"]["min"] = None
    p.write_text(yaml.safe_dump(d, allow_unicode=True))
    bad = missing(ready.check(root, lambda url: None))
    assert "common.yaml workspace.min" in bad and "고정 카메라 자리" in bad and "환자 카드" in bad and "로봇 서버" in bad


def test_all_filled_in(root, monkeypatch):
    p = config_path(root, "common.yaml")
    d = yaml.safe_load(p.read_text())
    d["workspace"], d["forbidden_boxes"], d["motion"]["vel"] = {"min": [0, -.5, 0], "max": [.9, .5, .6]}, [], 0.2
    d["safety"].update(head_radius=0.12, body_radius=0.2)
    p.write_text(yaml.safe_dump(d, allow_unicode=True))
    monkeypatch.setenv("NURSE_PASSWORD", "x")
    (root / d["human"]["file"]).parent.mkdir(parents=True)
    (root / d["human"]["file"]).write_text("{}")
    card = root / d["files"]["card"]
    card.parent.mkdir(parents=True)
    t = yaml.safe_load(config_path(ROOT, "mock.yaml").parent.joinpath("mock/card.yaml").read_text())
    t["updated_at"] = datetime.now()
    card.write_text(yaml.safe_dump(t, allow_unicode=True))
    assert missing(ready.check(root, lambda url: IDLE)) == []
    assert missing(ready.check(root, lambda url: {**IDLE, "mode": "mock"})) == ["로봇 서버"]
    t["updated_at"] = datetime.now() - timedelta(hours=13)
    card.write_text(yaml.safe_dump(t, allow_unicode=True))
    assert missing(ready.check(root, lambda url: IDLE)) == ["환자 카드"]


def test_every_null_that_blocks_delivery_is_on_the_list():
    """robot 노드가 '설정값이 없어요'로 거부할 값이 점검표에 다 있다 (로봇 서버로 전달할 때)."""
    cfg = load_config(config_path(ROOT, "common.yaml"), config_path(ROOT, "real.yaml"))
    text = json.dumps([".".join(k) for k in ready.VALUES])
    nulls = {f"{a}.{b}" for a in ("workspace", "motion", "safety") for b, v in cfg[a].items() if v is None} | ({"forbidden_boxes"} if cfg["forbidden_boxes"] is None else set())
    assert {n for n in nulls if n not in ("motion.travel_z", "motion.approach_dz")} <= set(re.findall(r"[\w.]+", text))
