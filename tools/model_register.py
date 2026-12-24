#!/usr/bin/env python3
"""모델을 MLflow에 버전으로 올린다. 무엇이 달라졌는지 적지 않으면 올리지 않는다. 로봇을 움직이지 않는다.

  venvs/mlflow/bin/python tools/model_register.py add --name tissue-act --dir <모델 폴더> \\
      --change "녹화 50회 추가" --data "20261224 녹화 100회"
  venvs/mlflow/bin/python tools/model_register.py approve --name tissue-act --version 2 --result "17/20, 위험 정지 0"
  venvs/mlflow/bin/python tools/model_register.py list --name tissue-act
"""
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "docs" / "MODELS.md"
HEAD = "# 모델 변경 기록\n\n`tools/model_register.py`가 적는다. 손으로 고치지 않는다.\n\n| 시각 | 모델 | 버전 | 구분 | 내용 | 데이터 |\n|---|---|---|---|---|---|\n"


def text(value: str) -> str:
    value = " ".join(value.split()).replace("|", "/")
    if len(value) < 5:
        raise argparse.ArgumentTypeError("5자 이상으로 적어 주세요")
    return value


def write_history(name, version, kind, content, data="") -> None:
    if not HISTORY.exists():
        HISTORY.write_text(HEAD, encoding="utf-8")
    with HISTORY.open("a", encoding="utf-8") as f:
        f.write(f"| {datetime.now():%Y-%m-%d %H:%M} | {name} | {version} | {kind} | {content} | {data} |\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default=os.environ.get("MLFLOW_TRACKING_URI", "http://192.168.1.5:5500"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add")
    add.add_argument("--dir", required=True, type=Path)
    add.add_argument("--change", required=True, type=text, help="이전 버전과 무엇이 달라졌는지")
    add.add_argument("--data", required=True, type=text, help="어떤 데이터로 학습했는지")
    ok = sub.add_parser("approve")
    ok.add_argument("--version", required=True)
    ok.add_argument("--result", required=True, type=text, help="실물 평가 결과")
    for p in (add, ok, sub.add_parser("list")):
        p.add_argument("--name", required=True)
    a = ap.parse_args()

    import mlflow
    from mlflow import MlflowClient
    mlflow.set_tracking_uri(a.server)
    client = MlflowClient()
    exists = any(m.name == a.name for m in client.search_registered_models())

    if a.cmd == "list":
        versions = sorted(client.search_model_versions(f"name='{a.name}'"), key=lambda v: int(v.version)) if exists else []
        approved = client.get_registered_model(a.name).aliases.get("robot") if exists else None
        for v in versions:
            print(f"v{v.version}{'  [로봇 사용]' if str(v.version) == str(approved) else ''}  {v.description}")
        if not versions:
            print("등록된 버전이 없습니다.")
        return 0
    if a.cmd == "approve":
        client.set_registered_model_alias(a.name, "robot", a.version)
        client.set_model_version_tag(a.name, a.version, "eval_result", a.result)
        write_history(a.name, a.version, "로봇 사용 승인", a.result)
        print(f"{a.name} v{a.version}을 로봇 사용 버전으로 지정했습니다.")
        return 0
    if not a.dir.is_dir() or not any(a.dir.iterdir()):
        print(f"모델 폴더가 없거나 비었습니다: {a.dir}")
        return 1
    if not exists:
        client.create_registered_model(a.name)
    old = client.get_experiment_by_name(a.name)
    if old and old.lifecycle_stage == "deleted":   # 지운 실험은 이름이 남아 있어 되살려 쓴다
        client.restore_experiment(old.experiment_id)
    mlflow.set_experiment(a.name)
    with mlflow.start_run(run_name=a.change[:60]) as run:
        mlflow.set_tags({"change": a.change, "data": a.data})
        mlflow.log_artifacts(str(a.dir), artifact_path="model")
        source = f"{run.info.artifact_uri}/model"
    v = client.create_model_version(a.name, source, run.info.run_id, description=a.change)
    write_history(a.name, v.version, "새 버전", a.change, a.data)
    print(f"{a.name} v{v.version} 등록. 로봇에서 쓰려면 평가 뒤 approve 하세요.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
