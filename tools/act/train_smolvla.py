"""SmolVLA 튜닝: 공개 모델이나 이미 배운 모델에서 이어 배운다. 이 스크립트는 로봇을 움직이지 않고, 데이터를 밖으로 보내지 않는다.
  venvs/smolvla/bin/python tools/act/train_smolvla.py --name smolvla_smoke --steps 150   시험용 (티슈, 공개 모델에서)
  venvs/smolvla/bin/python tools/act/train_smolvla.py --many --name many_v1              여러 물건 (convert.py --many로 합친 것). 지금 로봇이 쓰는 티슈 모델에서 이어 배운다
     --begin <pretrained_model 폴더>  다른 모델에서 이어 배운다      --begin base  공개 모델에서 새로 배운다
     --show  학습하지 않고, 무엇으로 배울지와 명령만 보여 준다
데이터와 나누기는 convert.py가 만든 것이다. 할 일 글(task)도 데이터에 들어 있다.
학습은 tools/train_register.py로 감싸 실행하면 끝난 뒤 MLflow에 올라간다 (docs/IMITATION_LEARNING.md 9절).
이어 배울 때 관절·폭의 평균과 폭은 새 데이터 것으로 바뀐다 (LeRobot 0.7.1). 그래서 처음 몇백 번은 티슈도 다시 맞춰 간다.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert import ROOT, settings  # noqa: E402

SKIP = ("config.json", "train_config.json")       # 시작점에 가져가지 않는 것: config.json은 고쳐서 새로 쓰고, train_config.json은 옛 학습의 설정이다


def start(c: dict, base: Path, to: Path, size: int = 7, more: tuple = ()) -> Path:
    """시작할 모델의 입력·출력 모양을 우리 것으로 바꾼 시작점. 공개 모델은 값 6개, 카메라 3대라 그대로 두면 그리퍼 값이 빠질 수 있다."""
    to.mkdir(parents=True, exist_ok=True)
    for f in to.iterdir():
        if f.is_symlink():
            f.unlink()                                                 # 지난번에 다른 모델을 가리켰을 수 있다
    for f in base.iterdir():
        if f.name not in SKIP:                                         # tokenizer 같은 폴더도 함께 (배운 모델에는 있고, 없으면 LeRobot이 시작하지 못한다)
            (to / f.name).symlink_to(f.resolve())
    conf = json.loads((base / "config.json").read_text(encoding="utf-8"))
    w, h = c["image_wh"]
    conf["input_features"] = {"observation.state": {"type": "STATE", "shape": [size]}, "observation.images.wrist": {"type": "VISUAL", "shape": [3, h, w]}}
    conf["input_features"].update({k: {"type": "VISUAL", "shape": [3, h, w]} for k in more})      # 둘째 사진 (RF-DETR 표시, spotlight.py)
    conf["output_features"] = {"action": {"type": "ACTION", "shape": [7]}}
    (to / "config.json").write_text(json.dumps(conf, indent=2), encoding="utf-8")
    return to


def data(c: dict, many: bool) -> Path:
    return ROOT / (c["many"]["out"] if many else c["out"])


def command(c: dict, name: str, steps: int, begin: Path, batch: int, many: bool = False, device: str = "cuda") -> list:
    t, out = c["train"], data(c, many)
    every = c["many" if many else "smolvla"]["save_every"]
    train = json.loads((out / "split.json").read_text(encoding="utf-8"))["train"]
    return [str(Path(sys.executable).parent / "lerobot-train"), f"--dataset.repo_id=local/{'many' if many else 'tissue'}", f"--dataset.root={out}",
            f"--dataset.episodes={json.dumps(train)}", "--dataset.image_transforms.enable=true",
            f"--dataset.image_transforms.tfs={json.dumps(t['image_transforms'])}",
            f"--policy.path={begin}", f"--policy.device={device}", "--policy.push_to_hub=false",
            f"--policy.chunk_size={t['chunk']}", f"--policy.n_action_steps={t['chunk']}",
            f"--policy.scheduler_decay_steps={steps}", f"--policy.scheduler_warmup_steps={min(500, steps // 10)}",
            f"--batch_size={batch}", f"--steps={steps}", f"--save_freq={min(every, steps)}", "--log_freq=50", "--env_eval_freq=0", "--trackio.enable=false",
            f"--output_dir={ROOT / c['runs'] / name}", f"--job_name={name}"]


def sha(folder: Path) -> str:
    h = hashlib.sha256()
    with (folder / "model.safetensors").open("rb") as f:
        while part := f.read(1 << 24):
            h.update(part)
    return h.hexdigest()


def find_model(want: str, places: list) -> Path | None:
    """배운 모델 폴더들 중 파일이 want(sha256)와 같은 것."""
    for top in places:
        for f in sorted(Path(top).glob("**/model.safetensors")):
            if sha(f.parent) == want:
                return f.parent
    return None


def robot_model(c: dict) -> Path:
    """지금 로봇 설정(bedside_robot/config/act.yaml smolvla)에 적힌 바로 그 모델. 없으면 멈춘다: 엉뚱한 모델에서 이어 배우지 않게."""
    import yaml
    m = yaml.safe_load((ROOT / "ros2_ws/src/bedside_robot/config/act.yaml").read_text(encoding="utf-8"))["smolvla"]
    got = find_model(m["sha256"], [ROOT / c["runs"], ROOT / "vision/models", ROOT / "data/models"])
    if got is None:
        raise SystemExit(f"{m['name']} v{m['version']}의 모델 파일을 못 찾았습니다 ({c['runs']}). --begin으로 폴더를 적거나, 새로 배우려면 --begin base")
    print(f"이어 배울 모델: {m['name']} v{m['version']} ({got})")
    return got


def describe(c: dict, many: bool) -> str:
    sp = json.loads((data(c, many) / "split.json").read_text(encoding="utf-8"))
    count = lambda ids: Counter(sp["source"][i].get("thing", "tissue") for i in ids if i < len(sp["source"]))  # noqa: E731
    learn, held = count(sp["train"]), count(sp["val"])
    return ", ".join(f"{t} 배움 {learn[t]}회/확인 {held[t]}회" for t in learn)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--many", action="store_true")
    ap.add_argument("--begin", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--show", action="store_true")
    a, c = ap.parse_args(), settings()
    if not (data(c, a.many) / "split.json").exists():
        raise SystemExit(f"데이터가 없습니다: {data(c, a.many)}. 먼저 convert.py{' --many' if a.many else ''}")
    print("데이터: " + describe(c, a.many), flush=True)
    os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false")
    if a.begin == "base" or not (a.begin or a.many):
        from huggingface_hub import snapshot_download
        base = Path(snapshot_download(c["smolvla"]["base"], local_files_only=True))
    else:
        base = Path(a.begin).expanduser() if a.begin else robot_model(c)
        if not (base / "model.safetensors").is_file():
            raise SystemExit(f"모델 폴더가 아닙니다 (model.safetensors가 없음): {base}")
    has = json.loads((data(c, a.many) / "meta/info.json").read_text(encoding="utf-8"))["features"]
    more, size = tuple(k for k in has if k.startswith("observation.images.") and k != "observation.images.wrist"), has["observation.state"]["shape"][0]      # 7, 물건 자리도 넣으면 10
    begin = start(c, base, ROOT / c["runs"] / f"start_{a.name}", size, more)
    cmd = command(c, a.name, a.steps or c["many" if a.many else "smolvla"]["steps"], begin, a.batch or c["smolvla"]["batch"], a.many, a.device)
    if a.show:
        print("\n".join(cmd))
        return 0
    sys.stdout.flush()
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    sys.exit(main())
