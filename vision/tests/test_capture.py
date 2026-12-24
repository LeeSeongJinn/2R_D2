"""수집 도구 시험. 카메라·ROS·로봇 없이 가짜 입력으로만 돈다."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from vision.capture.shoot import ShotError, hand_eye, take_shot
from vision.capture.sources import pair_nearest, parse_posx, ros_image
from vision.dataset import scene_io as io
from vision.settings import load_config

CAP = load_config()["capture"]
SPECS = io.scene_specs(CAP)
K = np.array([[600.0, 0, 424], [0, 600.0, 240], [0, 0, 1]])
H, W = 48, 64


class FakeCam:
    """평면 z=400mm. scale 0.001 → 원본 400. holes: 매 프레임 같은 자리(위쪽 행)가 비어 있음 (반사 등)."""
    kind = "fake"

    def __init__(self, z_raw=400, holes=0.0, scale=0.001):
        self.n, self.z, self.holes, self.scale = 0, z_raw, holes, scale

    def read(self):
        self.n += 1
        d = np.full((H, W), self.z, np.uint16)
        d[: int(H * self.holes)] = 0
        return np.full((H, W, 3), 80, np.uint8), d

    def camera(self):
        return {"source": "fake", "K": np.array([[60.0, 0, 32], [0, 60.0, 24], [0, 0, 1]]), "dist": [0] * 5,
                "depth_scale_m": self.scale}


class FakePose:
    def __init__(self, poses):
        self.poses = list(poses)

    def read(self):
        p = self.poses.pop(0) if len(self.poses) > 1 else self.poses[0]
        return {"flange_posx": p, "tcp_posx": p, "unit": "mm, deg (ZYZ)"}


def test_configured_scenes_match_the_plan():
    """사용자 계획: 본 수집 8종 23세트 + 시험 촬영(자갈 물통, 충전기) 3종 10세트. 물체는 모두 목록에 있다."""
    trial = {"gravel_standing": 3, "gravel_lying": 4, "charger_single": 3}
    assert {k: SPECS[k]["shots"] for k in trial} == trial
    assert len(SPECS) - len(trial) == 8
    assert sum(s["shots"] for k, s in SPECS.items() if k not in trial) == 23
    assert SPECS["bottle_lying"]["objects"] == [{"name": "bottle", "posture": "lying"}]


@pytest.mark.parametrize("bad", [
    {"scenes": [{"id": "a", "shots": 1}, {"id": "a", "shots": 1}]},
    {"scenes": [{"id": "a", "shots": 1, "objects": ["airpods"]}]},
    {"scenes": [{"id": "a", "shots": 1, "objects": ["cup:upside"]}]},
    {"scenes": [{"id": "a/b", "shots": 1}]},
    {"scenes": [{"id": "a", "shots": 0}]},
])
def test_bad_scene_config_is_rejected(bad):
    with pytest.raises(ValueError):
        io.scene_specs({"objects": CAP["objects"], **bad})


def test_adding_a_scene_is_one_entry():
    cap = {**CAP, "objects": {**CAP["objects"], "charger": {"desc": "충전기"}},
           "scenes": [*CAP["scenes"], {"id": "charger_cable", "shots": 3, "objects": ["charger"]}]}
    assert io.scene_specs(cap)["charger_cable"]["objects"][0]["name"] == "charger"


def test_median_fills_random_holes_but_not_fixed_ones():
    rng = np.random.default_rng(0)
    f = np.full((10, H, W), 400, np.uint16)
    f[rng.random(f.shape) < 0.3] = 0          # 프레임마다 다른 곳이 빔 → 중앙값으로 채워짐
    f[:, 0] = 0                               # 늘 비는 곳 → 그대로 0
    assert io.valid_ratio(io.median_depth(f)) == pytest.approx(1 - 1 / H)


def test_median_ignores_missing_depth():
    f = np.array([[[0, 400]], [[410, 0]], [[420, 0]]], np.uint16)
    assert io.median_depth(f).tolist() == [[415, 400]]
    assert io.median_depth(np.zeros((3, 2, 2), np.uint16)).sum() == 0


def test_zyz_is_rz_ry_rz():
    def rot(axis, deg):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]] if axis == "z" else [[c, 0, s], [0, 1, 0], [-s, 0, c]])
    for a, b, c in ([0, 0, 0], [30, 120, -45], [-170, 179, 90]):
        assert np.allclose(io.zyz_to_R([a, b, c]), rot("z", a) @ rot("y", b) @ rot("z", c))


def test_pose_moved():
    p = [400, 0, 300, 10, 180, 0]
    assert io.pose_moved(p, p) == pytest.approx((0, 0), abs=1e-6)
    d, deg = io.pose_moved(p, [400, 3, 304, 10, 180, 0])
    assert d == pytest.approx(5)


def test_deproject_flat_plane():
    z = np.full((480, 848), 500.0)
    p = io.deproject(z, K, step=8)
    assert np.allclose(p[:, 2], 500)
    # 주점에서 x=y=0, 오른쪽 끝 x = (847-424)*500/600
    assert np.isclose(p[:, 0].max(), (840 - 424) * 500 / 600)
    mask = np.zeros((480, 848), np.uint8)
    mask[240, 424] = 1
    assert np.allclose(io.deproject(z, K, mask), [[0, 0, 500]])


def test_shot_roundtrip(tmp_path):
    he_file = tmp_path / "he.npy"
    np.save(he_file, np.eye(4))
    spec = SPECS["cup_single"]
    pose = FakePose([[400, 0, 300, 0, 180, 0]])
    out, warns = take_shot(FakeCam(holes=0.1), CAP, spec, tmp_path, "s1", pose=pose, he=hand_eye(he_file))
    assert out.name == "01" and warns == []
    c = io.load_capture(out)
    assert c.depth_raw.dtype == np.uint16 and c.frames().shape == (CAP["frames"], H, W)
    assert np.allclose(c.depth_mm[c.depth_raw > 0], 400)
    m = c.meta
    assert m["scene"] == "cup_single" and m["objects"][0]["desc"] == "빨간색 플라스틱 컵"
    assert m["hand_eye"]["sha256"] and m["pose"]["source"] == "dsr"
    # 카메라를 아래로 향한 자세(B=180): 카메라 z 400 → 베이스 z 300-400 = -100
    assert np.allclose(c.points(step=8, frame="base")[:, 2], -100)
    # 다음 촬영은 02, 진행 상황에 반영
    out2, _ = take_shot(FakeCam(), CAP, spec, tmp_path, "s1", pose=pose, he=None)
    assert out2.name == "02"
    assert ("cup_single", 2, 5, "컵 단독") in io.progress(tmp_path, "s1", SPECS)
    assert len(list(io.iter_captures(tmp_path, "s1"))) == 2


def test_depth_scale_other_than_mm(tmp_path):
    """직접 연 D435i는 depth_scale이 0.001이 아닐 수 있다. 원본은 그대로, mm는 scale로."""
    out, _ = take_shot(FakeCam(z_raw=4000, scale=0.0001), CAP, SPECS["empty_table"], tmp_path, "s",
                       manual_posx=[0, 0, 0, 0, 0, 0])
    c = io.load_capture(out)
    assert int(c.depth_raw.max()) == 4000 and np.allclose(c.depth_mm.max(), 400)
    assert c.meta["pose"]["source"] == "manual"


def test_moving_robot_is_not_saved(tmp_path):
    pose = FakePose([[400, 0, 300, 0, 180, 0], [401, 0, 300, 0, 180, 0]])
    with pytest.raises(ShotError, match="움직였음"):
        take_shot(FakeCam(), CAP, SPECS["cup_single"], tmp_path, "s", pose=pose)
    assert io.progress(tmp_path, "s", SPECS)[1][1] == 0


def test_missing_inputs_are_warned_not_hidden(tmp_path):
    out, warns = take_shot(FakeCam(holes=0.5), CAP, SPECS["empty_table"], tmp_path, "s")
    joined = " ".join(warns)
    assert "유효 깊이" in joined and "hand-eye" in joined and "자세" in joined
    assert json.loads((out / "meta.json").read_text(encoding="utf-8"))["warnings"] == warns
    with pytest.raises(ValueError, match="베이스"):
        io.load_capture(out).points(frame="base")


def test_existing_or_half_written_shot_is_not_overwritten(tmp_path):
    (tmp_path / "s" / "cup_single" / "01").mkdir(parents=True)   # meta.json 없는 끊긴 폴더
    assert io.progress(tmp_path, "s", SPECS)[1][1] == 0
    out, _ = take_shot(FakeCam(), CAP, SPECS["cup_single"], tmp_path, "s")
    assert out.name == "02"
    with pytest.raises(FileExistsError):
        io.save_capture(out, *FakeCam().read()[:1], np.zeros((1, H, W), np.uint16), FakeCam().camera(), {})


def test_unaligned_or_converted_depth_is_rejected(tmp_path):
    color = np.zeros((H, W, 3), np.uint8)
    with pytest.raises(ValueError, match="uint16"):
        io.save_capture(tmp_path / "a", color, np.zeros((1, H, W), np.float32), FakeCam().camera(), {})
    with pytest.raises(ValueError, match="크기"):
        io.save_capture(tmp_path / "b", color, np.zeros((1, H + 1, W), np.uint16), FakeCam().camera(), {})


def test_ros_helpers():
    colors = {10.00: "a", 10.04: "b"}
    assert pair_nearest(colors, 10.03, 0.05) == "b"
    assert pair_nearest(colors, 10.20, 0.05) is None
    # 행 끝 채우기(step)가 있는 16UC1
    data = np.arange(2 * 5, dtype=np.uint16).reshape(2, 5)
    msg = SimpleNamespace(height=2, width=4, step=10, data=data.tobytes())
    assert ros_image(msg, 1, np.uint16).tolist() == data[:, :4].tolist()
    assert parse_posx("1, 2,3,4,5,6") == [1, 2, 3, 4, 5, 6]
    with pytest.raises(ValueError):
        parse_posx("1,2,3")


def test_table_height_ignores_floor_and_neighbour_desk():
    """2026-12-23 실물: 옆 책상·바닥이 같이 보여 전체 점의 5% 값이 -247mm로 나왔다. 테이블은 -1.2mm."""
    from vision.dataset.scene_io import table_z
    r = np.random.default_rng(0)
    xy = lambda n, x, y: np.c_[r.uniform(*x, n), r.uniform(*y, n)]  # noqa: E731
    table = np.c_[xy(6000, (150, 750), (-250, 350)), r.normal(-1.2, 1.5, 6000)]
    box = np.c_[xy(1500, (350, 460), (0, 110)), np.full(1500, 118.0)]
    desk = np.c_[xy(9000, (150, 750), (400, 900)), np.full(9000, -250.0)]
    p = np.vstack([table, box, desk])
    assert abs(table_z(p, [150, -250, 750, 350]) + 1.2) < 0.5 and np.percentile(p[:, 2], 5) < -200


def test_table_height_is_none_without_points_in_the_area():
    from vision.dataset.scene_io import table_z
    assert table_z(np.zeros((1000, 3)), [150, -250, 750, 350]) is None
