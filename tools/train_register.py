#!/usr/bin/env python3
"""학습 명령을 실행하고, 성공하면 결과 모델을 MLflow에 올린다. 로봇을 움직이지 않는다.

  python3 tools/train_register.py --name tissue-act \\
      --change "녹화 50회 추가" --data "vla/tissue/20261224, 100회" --output-dir outputs/tissue_v2 \\
      -- lerobot-train ... --output_dir=outputs/tissue_v2

"--" 뒤는 평소에 쓰던 학습 명령 그대로다. 올리기는 venvs/mlflow로 한다.
"""
import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_register import ROOT, text   # noqa: E402


def main() -> int:
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="물건-act (예: tissue-act)")
    ap.add_argument("--change", required=True, type=text, help="이전 버전과 무엇이 달라졌는지")
    ap.add_argument("--data", required=True, type=text, help="어떤 데이터로 학습했는지")
    ap.add_argument("--output-dir", required=True, type=Path, help="학습 명령의 출력 폴더")
    a = ap.parse_args(argv[:cut])
    train = argv[cut + 1:]
    if not train:
        ap.error('"--" 뒤에 학습 명령을 적어 주세요')

    model = a.output_dir / "checkpoints" / "last" / "pretrained_model"   # LeRobot 저장 위치
    if model.exists():
        ap.error(f"이미 학습 결과가 있습니다. 새 출력 폴더를 쓰세요: {a.output_dir}")
    # 학습에 몇 시간이 걸리므로, 올릴 수 없는 상태면 시작 전에 알린다.
    python = ROOT / "venvs" / "mlflow" / "bin" / "python"
    register = [str(python), str(ROOT / "tools" / "model_register.py")]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    try:
        ready = subprocess.run(register + ["list", "--name", a.name], env=env, timeout=60,
                               capture_output=True).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        ready = False
    if not ready:
        print("경고: 지금은 MLflow에 올릴 수 없습니다 (venvs/mlflow 또는 서버). 학습 뒤 아래 명령으로 올리세요.")

    add = register + ["add", "--name", a.name, "--dir", str(model), "--change", a.change, "--data", a.data]
    code = subprocess.run(train).returncode
    if code != 0:
        print(f"학습이 실패해 올리지 않습니다 (종료 코드 {code}).")
        return code
    if not model.is_dir():
        print(f"모델 폴더가 없어 올리지 않았습니다: {model}")
        return 1
    try:
        done = subprocess.run(add, env=env).returncode == 0
    except OSError:
        done = False
    if not done:
        print("올리기 실패. 서버를 확인한 뒤 다시 실행하세요:\n  " + shlex.join(add))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
