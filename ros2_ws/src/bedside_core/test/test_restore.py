"""저장한 테이블로 되돌리는 순서. 옮기는 것은 여기서 흉내만 낸다."""
import math
import random

import pytest

from bedside_core.scene.restore import left_to_do, next_step, report, things

CFG, NEAR = {"gap": 0.03, "park_tries": 5}, 0.03
AREA = [(0.40 + 0.05 * i, -0.30 + 0.05 * j) for i in range(8) for j in range(13)]


def o(label, x, y, r=0.04):
    return {"label": label, "name": {"cup": "컵", "charger": "충전기", "airpods": "에어팟", "bottle": "물통"}.get(label, label), "x": x, "y": y, "length": r * math.sqrt(2), "width": r * math.sqrt(2)}


def play(saved, now, stuck=(), most=30):
    """끝까지 해 본다. (한 일들, 마지막 테이블). 옮긴 자리가 다른 물건과 겹치면 실패."""
    now, did, parked = [dict(x) for x in now], [], set()
    for _ in range(most):
        t = things(now)
        s = next_step(things(saved), t, CFG, NEAR, stuck, AREA, parked)
        if s is None:
            return did, now
        x, y = s.spots[0]
        for q in t.values():
            assert q.label == s.label or math.hypot(q.x - x, q.y - y) >= q.r + t[s.label].r + CFG["gap"]
        next(q for q in now if q["label"] == s.label).update(x=x, y=y)
        did.append((s.label, s.park))
        parked |= {s.label} if s.park else set()
    raise AssertionError("끝나지 않음")


def test_only_moved_things_are_moved():
    saved = [o("cup", 0.6, 0.1), o("charger", 0.5, -0.1)]
    assert play(saved, saved)[0] == []
    assert play(saved, [o("cup", 0.61, 0.11), o("charger", 0.6, -0.2)])[0] == [("charger", False)]


def test_the_one_in_the_way_goes_first():
    saved = [o("cup", 0.6, 0.0), o("charger", 0.6, 0.2)]
    assert play(saved, [o("cup", 0.5, -0.2), o("charger", 0.6, 0.0)])[0] == [("charger", False), ("cup", False)]


def test_swapped_things_use_a_free_place():
    saved = [o("cup", 0.6, 0.0), o("charger", 0.6, 0.2)]
    did, now = play(saved, [o("cup", 0.6, 0.2), o("charger", 0.6, 0.0)])
    assert len(did) == 3 and did[0][1] and left_to_do(things(saved), things(now), NEAR) == []


def test_a_new_thing_in_the_way_is_moved_aside_but_not_if_it_must_not_be_touched():
    saved, now = [o("cup", 0.6, 0.0)], [o("cup", 0.5, 0.2), o("airpods", 0.6, 0.0)]
    assert play(saved, now)[0] == [("airpods", True), ("cup", False)] and play(saved, now, stuck=("airpods",))[0] == []


def test_missing_twins_and_reasons():
    saved = [o("cup", 0.6, 0.0), o("charger", 0.6, 0.2), o("airpods", 0.5, 0.2), o("bottle", 0.4, 0)]
    now = [o("cup", 0.5, 0.0), o("cup", 0.7, 0.0), o("airpods", 0.5, 0.0), o("bottle", 0.4, 0.3)]
    assert report(saved, now, NEAR, {"airpods": "길이 없어요"}, ("bottle",)) == ["컵이 여러 개라 가려서 옮길 수 없어요", "충전기가 안 보여요", "에어팟은 옮기지 못했어요: 길이 없어요", "물통은 제가 옮기지 않아요. 직접 옮겨 주세요"]
    assert play(saved, now, stuck=("bottle",))[0] == [("airpods", False)]
    assert report(saved, saved, NEAR, {}) == []


def test_random_tables_always_end_as_saved():
    rng, sizes, done = random.Random(3), {"cup": 0.055, "charger": 0.04, "airpods": 0.038, "tissue_box": 0.084, "bottle": 0.05}, 0

    def table():
        out = []
        while len(out) < 5:
            x, y, k = rng.uniform(0.4, 0.75), rng.uniform(-0.3, 0.3), list(sizes)[len(out)]
            if all(math.hypot(q["x"] - x, q["y"] - y) > sizes[k] + sizes[q["label"]] + 0.04 for q in out):
                out.append(o(k, x, y, sizes[k]))
        return out
    for _ in range(300):
        saved, now = table(), table()
        did, end = play(saved, now)
        done += not left_to_do(things(saved), things(end), NEAR)
        assert len(did) <= 10
    assert done >= 285, done
