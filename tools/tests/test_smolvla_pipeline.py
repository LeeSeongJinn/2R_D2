"""합성 녹화 → 합치기 → 아주 작은 SmolVLA 이어 배우기 → 채점 → 모델 서버 → 로봇 쪽 연결까지 실제로 돌려 본다. 로봇을 움직이지 않는다.

venvs/smolvla가 있어야 돈다 (없으면 건너뜀). CPU로 약 2분. 모델은 배운 것이 거의 없어 점수는 보지 않고, 끊기지 않는지와 모양·단위만 본다.
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/act"), str(ROOT / "ros2_ws/src/bedside_vla")]
PY = ROOT / "venvs/smolvla/bin/python"
pytestmark = pytest.mark.skipif(not PY.exists(), reason="venvs/smolvla가 없음")


def run(env, *cmd, ok=True):
    r = subprocess.run([str(PY), *map(str, cmd)], env=env, cwd=ROOT, capture_output=True, text=True, timeout=400)
    assert (r.returncode == 0) == ok, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout + r.stderr


def _make(a):
    import fake_episodes as fe
    return len(fe.make(*a))


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """물건 셋의 합성 녹화, 합친 데이터, 두 번 이어 배운 작은 모델."""
    t = tmp_path_factory.mktemp("smolvla")
    c = yaml.safe_load((ROOT / "tools/config/act.yaml").read_text(encoding="utf-8"))
    things = {k: {**v, "raw": str(t / "raw" / k)} for k, v in c["many"]["things"].items() if k not in ("tissue", "pour")}      # 붓기는 합성 녹화를 만들 수 없다 (fake_episodes.py)
    c.update(runs=str(t / "runs"), val_every=3)
    c["many"].update(out=str(t / "many"), least=3, save_every=4, things={**things, "tissue": {**c["many"]["things"]["tissue"], "raw": str(t / "none")}})
    (t / "act.yaml").write_text(yaml.safe_dump(c, allow_unicode=True), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"ACT_CONFIG": str(t / "act.yaml"), "HF_HUB_OFFLINE": "1", "HF_HOME": str(t / "hf"), "CUDA_VISIBLE_DEVICES": ""}
    with ProcessPoolExecutor(3) as pool:
        assert list(pool.map(_make, [(t / "raw", k, 3, (212, 120), i, 4) for i, k in enumerate(things)])) == [3] * len(things)
    refuse = run(env, "tools/act/convert.py", "--many", ok=False)
    said = run(env, "tools/act/convert.py", "--many", "--allow-synthetic")
    run(env, "tools/act/tiny_smolvla.py", t / "tiny")
    shown = run(env, "tools/act/train_smolvla.py", "--many", "--name", "a", "--begin", t / "tiny/base", "--device", "cpu", "--steps", 4, "--batch", 2, "--show")
    first = run(env, "tools/act/train_smolvla.py", "--many", "--name", "a", "--begin", t / "tiny/base", "--device", "cpu", "--steps", 4, "--batch", 2)
    a = t / "runs/a/checkpoints/last/pretrained_model"
    again = run(env, "tools/act/train_smolvla.py", "--many", "--name", "b", "--begin", a, "--device", "cpu", "--steps", 4, "--batch", 2)
    return {"t": t, "c": c, "env": env, "refuse": refuse, "said": said, "shown": shown, "first": first, "again": again, "a": a, "b": t / "runs/b/checkpoints/last/pretrained_model"}


def test_synthetic_pictures_are_not_mixed_in_by_accident(made):
    assert "만들어 낸 그림입니다" in made["refuse"]


READ = """
import glob, json, sys
import numpy as np, pandas as pd
from safetensors.numpy import load_file
many, zero, one, two = sys.argv[1:]
t = pd.concat(pd.read_parquet(f) for f in glob.glob(many + "/meta/tasks*.parquet"))
name = {int(v): k for k, v in t["task_index"].items()} if "task" not in t else {int(i): k for i, k in zip(t["task_index"], t["task"])}
rows = pd.concat(pd.read_parquet(f, columns=["episode_index", "task_index"]) for f in glob.glob(many + "/data/**/*.parquet", recursive=True))
said = {int(e): sorted({name[int(i)] for i in g["task_index"]}) for e, g in rows.groupby("episode_index")}
zero, one, two = (load_file(p + "/model.safetensors") for p in (zero, one, two))
frozen, k = [k for k in one if "vision_model" in k], next(k for k in one if k.endswith("action_out_proj.weight"))
norm = load_file(glob.glob(sys.argv[4] + "/*postprocessor*unnormalizer*.safetensors")[0])
print("READ" + json.dumps({"said": said, "frozen": [len(frozen), all(bool((zero[k] == one[k]).all()) for k in frozen)],
    "moved": [float(np.abs(one[k] - zero[k]).max()), float(np.abs(two[k] - one[k]).max())], "mean": next(v for k, v in norm.items() if "action" in k and "mean" in k).tolist()}))
"""


@pytest.fixture(scope="module")
def inside(made):
    out = run(made["env"], "-c", READ, made["t"] / "many", made["t"] / "tiny/base", made["a"], made["b"])
    return json.loads(out.split("READ", 1)[1].splitlines()[0])


def test_every_thing_keeps_its_own_sentence_and_held_out_episode(made, inside):
    sp = json.loads((made["t"] / "many/split.json").read_text(encoding="utf-8"))
    assert "뺀 물건 tissue: 쓸 수 있는 녹화 0회" in made["said"]
    assert sorted(sp["source"][i]["thing"] for i in sp["val"]) == ["airpods", "bottle", "charger", "cup"] and not set(sp["val"]) & set(sp["train"])
    assert inside["said"] == {str(i): [s["task"]] for i, s in enumerate(sp["source"])}


def test_training_starts_from_the_given_model_and_learns_seven_values(made, inside):
    assert "--policy.path=" in made["shown"] and "배움 2회/확인 1회" in made["shown"]
    conf = json.loads((made["b"] / "config.json").read_text(encoding="utf-8"))
    assert conf["output_features"]["action"]["shape"] == [7] and list(k for k, v in conf["input_features"].items() if v["type"] == "VISUAL") == ["observation.images.wrist"]
    assert inside["frozen"][0] and inside["frozen"][1]                                   # 그림 보는 부분은 그대로
    assert all(0 < d < 1e-2 for d in inside["moved"])                                    # 시작점에서 조금씩만 움직였다 (새로 만든 것이 아니다)
    assert len(inside["mean"]) == 7 and 20 < inside["mean"][2] < 120                     # 3번 관절의 평균(도). 공개 모델의 0이 아니라 우리 데이터 것


def test_every_thing_gets_a_score(made):
    said = run(made["env"], "tools/act/score_things.py", "--every", 12, "--out", made["t"] / "score.json", made["b"])
    out = json.loads((made["t"] / "score.json").read_text(encoding="utf-8"))["things"]
    assert set(out) == {"airpods", "bottle", "cup", "charger"} and all(d["scenes"] >= 1 and d["word"]["n"] for d in out.values()) and "다른말mm" in said
    assert all(d["path_ok"] < 50 for d in out.values())                                  # 배운 것이 없는 모델이 좋은 점수를 받으면 자가 잘못된 것이다


def test_robot_side_talks_to_the_real_server(made):
    """진짜 policy_server.py를 켜고 로봇 쪽 PolicyClient로 묻는다. sha256이 다르면 거부한다."""
    import socket

    from bedside_vla.client import PolicyClient, PolicyError
    with socket.create_server(("127.0.0.1", 0)) as s:
        port = s.getsockname()[1]
    p = subprocess.Popen([str(PY), "ros2_ws/src/bedside_vla/bedside_vla/policy_server.py", "--model", str(made["b"]), "--port", str(port)], env=made["env"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        end, line = time.monotonic() + 120, ""
        while not line.startswith("준비됨") and time.monotonic() < end and p.poll() is None:
            line = p.stdout.readline()
        assert line.startswith(f"준비됨 {port}")
        import hashlib
        m = {"host": "127.0.0.1", "port": port, "timeout_s": 30, "sha256": hashlib.sha256((made["b"] / "model.safetensors").read_bytes()).hexdigest(), "chunk": 50, "task": "pick up the cup"}
        img = np.full((480, 848, 3), 90, np.uint8)
        link = PolicyClient(m)
        (path, grip), (same, _) = link.ask(img, [0.0] * 6, 0.1), link.ask(img, [0.0] * 6, 0.1)
        assert path.shape == (50, 6) and grip.shape == (50,) and np.isfinite(path).all() and np.array_equal(path, same)
        assert np.abs(path).max() < 2 * np.pi                                            # 도가 아니라 rad
        link.close() if hasattr(link, "close") else None
        with pytest.raises(PolicyError):
            PolicyClient({**m, "sha256": "0" * 64, "timeout_s": 5})
    finally:
        p.terminate()
        p.wait(10)
