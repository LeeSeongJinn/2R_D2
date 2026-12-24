"""ACT 학습 (LeRobot의 학습 프로그램을 우리 설정으로 부른다). 이 스크립트는 로봇을 움직이지 않고, 데이터를 밖으로 보내지 않는다.
  python3 tools/train_register.py --name tissue-act --change "..." --data "..." --output-dir ros2_ws/src/bedside_robot/handover/data/act/runs/<이름> \\
      -- venvs/act/bin/python tools/act/train.py --name <이름>      끝나면 팀 서버에 올라간다
  venvs/act/bin/python tools/act/train.py --name smoke --steps 200   시험용
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert import ROOT, settings  # noqa: E402


def command(c: dict, name: str, steps: int, view: str = "out", start: str = "") -> list:
    t, out = c["train"], ROOT / c[view]
    train = json.loads((out / "split.json").read_text(encoding="utf-8"))["train"]
    save = t["tune_save_every"] if start else t["save_every"]
    return [str(Path(sys.executable).parent / "lerobot-train"), "--dataset.repo_id=local/tissue", f"--dataset.root={out}",
            f"--dataset.episodes={json.dumps(train)}", "--dataset.image_transforms.enable=true",
            f"--dataset.image_transforms.tfs={json.dumps(t['image_transforms'])}",
            f"--policy.path={start}" if start else "--policy.type=act", "--policy.device=cuda", "--policy.push_to_hub=false",
            f"--policy.chunk_size={t['chunk']}", f"--policy.n_action_steps={t['chunk']}",
            f"--policy.optimizer_lr={t['lr']}", f"--policy.optimizer_lr_backbone={t['lr']}",
            f"--batch_size={t['batch']}", f"--steps={steps}", f"--save_freq={save}", "--log_freq=100", "--env_eval_freq=0", "--trackio.enable=false",
            f"--output_dir={ROOT / c['runs'] / name}", f"--job_name={name}"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--view", action="store_const", const="out_view", default="out", help="convert.py --view로 바꾼 것으로 학습")
    ap.add_argument("--fix", action="store_const", const="out_fix", dest="view", help="convert.py --fix로 바꾼 것으로 학습")
    ap.add_argument("--from", dest="start", default="", help="이 폴더의 모델에서 이어 배운다 (tune_start.py)")
    a, conf = ap.parse_args(), settings()
    os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled")
    cmd = command(conf, a.name, a.steps or conf["train"]["tune_steps" if a.start else "steps"], a.view, a.start)
    os.execv(cmd[0], cmd)
