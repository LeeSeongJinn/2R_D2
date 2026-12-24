"""SmolVLA 튜닝: 공개 모델에서 이어 배운다. 이 스크립트는 로봇을 움직이지 않고, 데이터를 밖으로 보내지 않는다.
  venvs/smolvla/bin/python tools/act/train_smolvla.py --name smolvla_smoke --steps 150   시험용
데이터와 나누기는 ACT v1과 같다 (tools/act/convert.py가 만든 것). 할 일 글(task)도 데이터에 들어 있다.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert import ROOT, settings  # noqa: E402


def start(c: dict, base: Path, to: Path) -> Path:
    """공개 모델의 입력·출력 모양을 우리 것으로 바꾼 시작점. 공개 모델은 값 6개, 카메라 3대라 그대로 두면 그리퍼 값이 빠질 수 있다."""
    to.mkdir(parents=True, exist_ok=True)
    for f in base.iterdir():
        if f.suffix in (".json", ".safetensors") and f.name != "config.json" and not (to / f.name).exists():
            (to / f.name).symlink_to(f.resolve())
    conf = json.loads((base / "config.json").read_text(encoding="utf-8"))
    w, h = c["image_wh"]
    conf["input_features"] = {"observation.state": {"type": "STATE", "shape": [7]}, "observation.images.wrist": {"type": "VISUAL", "shape": [3, h, w]}}
    conf["output_features"] = {"action": {"type": "ACTION", "shape": [7]}}
    (to / "config.json").write_text(json.dumps(conf, indent=2), encoding="utf-8")
    return to


def command(c: dict, name: str, steps: int, begin: Path, batch: int) -> list:
    t, s, out = c["train"], c["smolvla"], ROOT / c["out"]
    train = json.loads((out / "split.json").read_text(encoding="utf-8"))["train"]
    return [str(Path(sys.executable).parent / "lerobot-train"), "--dataset.repo_id=local/tissue", f"--dataset.root={out}",
            f"--dataset.episodes={json.dumps(train)}", "--dataset.image_transforms.enable=true",
            f"--dataset.image_transforms.tfs={json.dumps(t['image_transforms'])}",
            f"--policy.path={begin}", "--policy.device=cuda", "--policy.push_to_hub=false",
            f"--policy.chunk_size={t['chunk']}", f"--policy.n_action_steps={t['chunk']}",
            f"--policy.scheduler_decay_steps={steps}", f"--policy.scheduler_warmup_steps={min(500, steps // 10)}",
            f"--batch_size={batch}", f"--steps={steps}", f"--save_freq={min(s['save_every'], steps)}", "--log_freq=50", "--env_eval_freq=0", "--trackio.enable=false",
            f"--output_dir={ROOT / c['runs'] / name}", f"--job_name={name}"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch", type=int)
    a, conf = ap.parse_args(), settings()
    os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false")
    from huggingface_hub import snapshot_download
    begin = start(conf, Path(snapshot_download(conf["smolvla"]["base"], local_files_only=True)), ROOT / conf["runs"] / "smolvla_start")
    cmd = command(conf, a.name, a.steps or conf["smolvla"]["steps"], begin, a.batch or conf["smolvla"]["batch"])
    os.execv(cmd[0], cmd)
