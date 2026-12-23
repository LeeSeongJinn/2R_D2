"""patches/core_gates_message.patch 적용 뒤: 물컵이 처음부터 노트북 위험 반경 안이면 '도착 지점' 대신 실제 이유를 말한다."""
from leash_arm.config import load_config
from leash_arm.gates import ActionGate
from leash_arm.llm import MockLLM
from leash_arm.perception import MockPerception
from leash_arm.planner import Planner
from leash_arm.types import Decision
from leash_arm.world import MockWorld


def test_liquid_starts_inside_radius_message():
    cfg = load_config()
    layout = [{"label": "water_cup", "pos": [500, 360, 0]}, {"label": "laptop", "pos": [500, 170, 0]}]
    w = MockWorld(cfg, layout)
    s = MockPerception(w).sense()
    a = ActionGate(cfg).check(Planner(cfg, MockLLM(cfg)).make_plan("물컵 A로 옮겨", s), s)
    assert a.decision == Decision.REFUSE
    assert any("물컵이 처음부터 노트북과 너무 가까워" in r and "들어 올리는 것부터" in r for r in a.reasons), a.reasons
