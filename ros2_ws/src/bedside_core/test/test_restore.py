"""저장한 테이블로 되돌리는 순서. 옮기는 것은 여기서 흉내만 낸다."""
import math
import random


from bedside_core.scene.restore import left_to_do, next_step, report, things

CFG, NEAR = {"gap": 0.03, "park_tries": 5}, 0.03
AREA = [(0.40 + 0.05 * i, -0.30 + 0.05 * j) for i in range(8) for j in range(13)]


def o(label, x, y, r=0.04):
    return {"label": label, "name": {"cup": "컵", "charger": "충전기", "tissue_box": "휴지", "bottle": "물통"}.get(label, label), "x": x, "y": y, "length": r * math.sqrt(2), "width": r * math.sqrt(2)}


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
    saved, now = [o("cup", 0.6, 0.0)], [o("cup", 0.5, 0.2), o("tissue_box", 0.6, 0.0)]
    assert play(saved, now)[0] == [("tissue_box", True), ("cup", False)] and play(saved, now, stuck=("tissue_box",))[0] == []


def test_missing_twins_and_reasons():
    saved = [o("cup", 0.6, 0.0), o("charger", 0.6, 0.2), o("tissue_box", 0.5, 0.2), o("bottle", 0.4, 0)]
    now = [o("cup", 0.5, 0.0), o("cup", 0.7, 0.0), o("tissue_box", 0.5, 0.0), o("bottle", 0.4, 0.3)]
    assert report(saved, now, NEAR, {"tissue_box": "길이 없어요"}, ("bottle",)) == ["컵이 여러 개라 가려서 옮길 수 없어요", "충전기가 안 보여요", "휴지는 옮기지 못했어요: 길이 없어요", "물통은 제가 옮기지 않아요. 직접 옮겨 주세요"]
    assert play(saved, now, stuck=("bottle",))[0] == [("tissue_box", False)]
    assert report(saved, saved, NEAR, {}) == []


def test_random_tables_always_end_as_saved():
    rng, sizes, done = random.Random(3), {"cup": 0.055, "charger": 0.04, "tissue_box": 0.084, "bottle": 0.05}, 0

    def table():
        out = []
        while len(out) < 4:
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


def test_a_blocker_is_set_aside_far_from_the_way():
    from bedside_core.scene.restore import aside
    saved, now = things([o("cup", 0.6, 0.2), o("charger", 0.46, 0.1)]), things([o("cup", 0.5, 0.2), o("charger", 0.46, 0.1)])
    cfg = {"gap": 0.03, "park_tries": 2, "hand": 0.45, "apart": 0.09}
    s = aside("charger", "cup", saved, now, cfg, [(0.46, 0.15), (0.5, 0.0), (0.5, -0.2)])
    assert s.label == "charger" and s.park and s.spots == ((0.5, -0.2), (0.5, 0.0))
    assert aside("charger", "cup", saved, now, cfg, [(0.6, 0.2)]) is None
    near_wrist, far = (0.46, 0.00), (0.40, -0.25)               # 앞의 곳은 컵에서 손목이 들어오는 선 위에 있다. 선에서 먼 곳을 먼저 고른다
    assert aside("charger", "cup", saved, now, cfg, [near_wrist, far], turn=1.0).spots[0] == far


def test_a_blocker_is_not_parked_next_to_where_it_is():
    from bedside_core.scene.restore import aside
    saved, now = things([o("cup", 0.6, 0.2), o("tissue_box", 0.66, 0.0)]), things([o("cup", 0.5, 0.2), o("tissue_box", 0.66, 0.0)])
    s = aside("tissue_box", "cup", saved, now, {"gap": 0.03, "park_tries": 2, "hand": 0.45, "apart": 0.09}, [(0.70, 0.0), (0.72, 0.30)])
    assert s is not None and s.spots == ((0.72, 0.30),)              # 0.04m 옆은 여전히 길을 막는다
