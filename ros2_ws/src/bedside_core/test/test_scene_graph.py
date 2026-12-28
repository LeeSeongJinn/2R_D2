"""장면 그래프 (scene/graph.py). 환자는 로봇과 마주 앉아 -x 쪽을 본다: 환자의 왼쪽은 -y, 가까운 쪽은 +x."""
import json
import math

import pytest

from bedside_core.scene.graph import Node, changes, describe, relation, relations

CFG = {"patient_yaw": math.pi, "near": 0.15, "on_tol": 0.02}


def node(i, x, y, z=0.05, label=None, size=(0.08, 0.08, 0.1)):
    return Node(i, label or i, {"cup": "컵", "water": "물통", "tissue": "휴지"}.get(label or i, i), (x, y, z), size)


CUP = node("cup", 0.6, 0.0)


@pytest.mark.parametrize("x, y, where", [(0.6, -0.15, "왼쪽"), (0.6, 0.15, "오른쪽"), (0.75, 0.0, "앞"), (0.45, 0.0, "뒤"), (0.6, 0.4, "")])
def test_sides_are_the_patients(x, y, where):
    assert relation(node("water", x, y), CUP, CFG) == where


@pytest.mark.parametrize("x, y, where", [(0.6, -0.15, "오른쪽"), (0.75, 0.0, "뒤")])
def test_sides_turn_with_the_patient(x, y, where):
    assert relation(node("water", x, y), CUP, {**CFG, "patient_yaw": 0.0}) == where


def test_on_top():
    box, up = node("tissue", 0.6, 0.0, 0.05, size=(0.2, 0.12, 0.1)), node("cup", 0.62, 0.0, 0.15)
    assert relation(up, box, CFG) == "위" and relation(box, up, CFG) != "위"


def test_every_side_has_its_opposite():
    import random
    rng, back = random.Random(1), {"왼쪽": "오른쪽", "오른쪽": "왼쪽", "앞": "뒤", "뒤": "앞"}
    for _ in range(500):
        a, b = (node(i, rng.uniform(.4, .8), rng.uniform(-.3, .3)) for i in "ab")
        assert back.get(relation(a, b, CFG), "") == relation(b, a, CFG)


def test_text_has_order_and_relations_but_no_numbers():
    scene, alias = describe([CUP, node("water", 0.61, -0.15), node("tissue", 0.7, 0.3)], CFG)
    assert [o["name"] for o in scene["objects"]] == ["물통", "컵", "휴지"] and scene["left_to_right"] == ["o1", "o2", "o3"]
    assert scene["near_to_far"] == ["o3", "o1", "o2"] and alias["o1"].label == "water"
    assert scene["relations"] == ["o1(물통) = o2(컵)의 왼쪽", "o2(컵) = o1(물통)의 오른쪽"]
    assert "0." not in json.dumps(scene)


def test_empty_table():
    assert describe([], CFG) == ({"objects": [], "relations": [], "left_to_right": [], "near_to_far": []}, {}) and relations([CUP], CFG) == []


def saved(label, x, y):
    return {"label": label, "name": {"cup": "컵", "bottle": "병"}[label], "x": x, "y": y, "z": 0.05, "length": 0.08, "width": 0.08, "height": 0.1}


def test_what_changed_since():
    before = [saved("bottle", 0.6, 0.0), saved("cup", 0.6, 0.2)]
    assert changes(before, before, 0.05) == []
    assert changes(before, [saved("bottle", 0.5, 0.3), saved("cup", 0.6, 0.22)], 0.05, "bottle") == []
    assert changes(before, [saved("cup", 0.6, 0.3)], 0.05, "bottle") == ["컵이 옮겨졌어요"]
    assert changes(before, [], 0.05, "bottle") == ["컵이 안 보여요"]
    assert changes(before[:1], before, 0.05, "bottle") == ["컵이 새로 있어요"]
    assert changes([{"label": "cup"}], [], 0.05) == []                       # 자리가 없는 옛 기록


def test_two_of_a_kind_are_only_counted():
    two = [saved("cup", 0.5, 0.0), saved("cup", 0.7, 0.0)]
    assert changes(two, [saved("cup", 0.5, 0.2), saved("cup", 0.7, 0.2)], 0.05) == [] and changes(two, two[:1], 0.05) == ["컵이 안 보여요"]
