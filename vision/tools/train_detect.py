"""검출기를 학습하고, 같은 방법으로 채점하고, MLflow에 올린다. GPU PC용. 로봇을 움직이지 않는다.

  cd vision                    # venvs/detect 환경 (README "검출기 학습")
  P="env -u PYTHONPATH ../venvs/detect/bin/python"
  $P tools/train_detect.py yolo   --data desk4_v1 --smoke      # 처음 한 번: 1바퀴만 돌려 끝까지 되는지 (올리지 않음)
  $P tools/train_detect.py yolo   --data desk4_v1 --change "첫 버전. ..." --note "촬영 20261224_train 210장"
  $P tools/train_detect.py rfdetr --data desk4_v1 --change "첫 버전. ..." --note "촬영 20261224_train 210장"
  $P tools/train_detect.py score  --run runs/detect/<폴더>     # 학습 없이 채점만 다시
  $P tools/train_detect.py score  --run models/objects-yolo_v1 models/objects-rfdetr_v1 --data desk4_v2 --device cpu
                                                               # 만들어 둔 모델을 새 검증 사진으로 비교 (노트북 CPU도 됨)

결과: runs/detect/<데이터>_<모델>_<시각>/model/ (가중치, info.json, score.json) 와 val/ (확인용 사진에 그린 결과)
score에 --data를 주면 모델 폴더는 그대로 두고 runs/detect/score_<데이터>/<모델 폴더>/ 에 쓴다
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vision.settings import ROOT, load_config

REPO = ROOT.parent
NAMES = {"yolo": "objects-yolo", "rfdetr": "objects-rfdetr"}     # MLflow 모델 이름


def text(value: str) -> str:
    if len(value.split()) < 2 or len(value) < 5:
        raise argparse.ArgumentTypeError("무엇인지 알 수 있게 적어 주세요")
    return value


# ---------------------------------------------------------------- 학습: 가장 좋았던 가중치 파일을 돌려준다
def train_yolo(data: Path, out: Path, t: dict, device: str) -> Path:
    from ultralytics import YOLO
    weights = ROOT / "models" / t["weights"]
    weights.parent.mkdir(exist_ok=True)
    # data.yaml에 절대 경로를 넣어 준다. ultralytics는 상대 경로를 자기 설정 폴더에서 찾기도 한다
    y = out / "data.yaml"
    y.write_text(f"path: {json.dumps(str(data / 'yolo'), ensure_ascii=False)}\n"
                 + (data / "yolo/data.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    m = YOLO(str(weights))
    m.train(data=str(y), epochs=t["epochs"], batch=t["batch"], imgsz=t["imgsz"], device=device, project=str(out), name="train",
            seed=0, **t["args"])
    return Path(m.trainer.best)


def train_rfdetr(data: Path, out: Path, t: dict, device: str) -> Path:
    import rfdetr
    m = getattr(rfdetr, t["weights"])(device=device)
    m.train(dataset_dir=str(data / "coco"), output_dir=str(out / "train"), epochs=t["epochs"], batch_size=t["batch"],
            resolution=tuple(t["imgsz"]), device=device, aug_config=t["aug"], seed=0, tensorboard=False, **t["args"])
    return out / "train/checkpoint_best_total.pth"


# ---------------------------------------------------------------- 채점: 사진 → [(클래스, 점수, 마스크)]
def predictor(kind: str, weights: Path, info: dict, device: str):
    import numpy as np
    low = 0.05
    if kind == "yolo":
        from ultralytics import YOLO
        m = YOLO(str(weights))

        def run(img):
            r = m.predict(img, imgsz=info["train"]["imgsz"], conf=low, device=device, retina_masks=True, verbose=False)[0]
            if r.masks is None:
                return []
            return list(zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist(), r.masks.data.cpu().numpy() > 0.5))
        return run
    import rfdetr
    m = getattr(rfdetr, info["train"]["weights"]).from_checkpoint(str(weights), device=device)
    if list(m.class_names) != info["dataset"]["classes"]:
        raise SystemExit(f"모델의 물건 목록이 데이터와 다름: {m.class_names}")

    def run(img):
        d = m.predict(img[:, :, ::-1].copy(), threshold=low, include_source_image=False)
        if d.mask is None:
            return []
        n = len(info["dataset"]["classes"])
        return [(int(c), float(s), np.asarray(k) > 0.5) for c, s, k in zip(d.class_id, d.confidence, d.mask) if 0 <= c < n]
    return run


def score(kind: str, model: Path, data: Path, info: dict, device: str, conf: dict, out: Path, save: Path) -> dict:
    """model: 가중치와 info.json이 있는 폴더. 그림은 out/val, 점수는 save에 쓴다."""
    import cv2
    import numpy as np
    from pycocotools import mask as M
    from vision.dataset import score as S
    classes = info["dataset"]["classes"]
    note = json.loads((data / "info.json").read_text(encoding="utf-8"))["val_note"]
    doc = json.loads((data / "coco/valid/_annotations.coco.json").read_text(encoding="utf-8"))
    truth = {}
    for a in doc["annotations"]:
        h, w = a["segmentation"]["size"]
        m = M.decode(M.frPyObjects(a["segmentation"], h, w)) > 0
        truth.setdefault(a["image_id"], []).append((a["category_id"] - 1, m))
    run = predictor(kind, model / info["weights"], info, device)
    shots = out / "val"
    shutil.rmtree(shots, ignore_errors=True)
    shots.mkdir(parents=True)
    colors = [(0, 255, 255), (0, 0, 255), (0, 200, 0), (255, 0, 255)]
    results, ms = [], []
    for i, im in enumerate(doc["images"]):
        img = cv2.imread(str(data / "coco/valid" / im["file_name"]))
        if i == 0:
            run(img)                        # 첫 번째는 준비 시간이 섞인다
        t0 = time.perf_counter()
        preds = run(img)
        ms.append((time.perf_counter() - t0) * 1000)
        results.append((im["file_name"], truth.get(im["id"], []), preds))
        for c, s, m in preds:
            if s >= conf["conf"]:
                col = colors[c % 4]
                cs = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                cv2.drawContours(img, cs, -1, col, 2)
                if cs:
                    cv2.putText(img, f"{classes[c]} {s:.2f}", tuple(int(v) for v in cs[0][0][0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        cv2.imwrite(str(shots / im["file_name"].replace(".png", ".jpg")), img)
    s = S.summarize(results, classes, conf["conf"], conf["iou"])
    s.update(ms_per_photo=round(float(np.median(ms)), 1), photos=len(results), device=device, note=note,
             by_conf={c: {n: [r["found"], r["total"], r["wrong"]] for n, r in S.summarize(results, classes, c, conf["iou"])["classes"].items()}
                      for c in (0.25, 0.5, 0.75)})
    save.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n" + S.table(s))
    print(f"사진 한 장 {s['ms_per_photo']}ms ({device}), 확인용 {len(results)}장")
    if s["note"]:
        print("주의:", s["note"])
    for n, why in s["bad"].items():
        print("  틀림", n, ", ".join(why))
    print("그림:", shots)
    return s


def rescore(runs, data_name, device: str, conf: dict) -> None:
    import cv2
    import numpy as np
    from vision.dataset import score as S
    jobs = []
    for r in runs:                          # 채점 전에 모두 확인한다
        r = r.resolve()
        model = r / "model" if (r / "model/info.json").exists() else r      # 학습 결과 폴더 또는 MLflow에서 받은 폴더
        info = json.loads((model / "info.json").read_text(encoding="utf-8"))
        data = ROOT / conf["export"] / (data_name or info["dataset"]["name"])
        why = S.unfair(info["dataset"], json.loads((data / "info.json").read_text(encoding="utf-8")))
        if why:
            raise SystemExit(f"{r.name}을 {data.name}으로 채점할 수 없다: {why}")
        out = ROOT / conf["output"] / f"score_{data_name}" / r.name if data_name else r
        jobs.append((info, model, data, out))
    if len({j[3] for j in jobs}) < len(jobs):
        raise SystemExit("모델 폴더 이름이 같으면 결과가 겹친다")
    for info, model, data, out in jobs:
        print(f"\n=== {model.parent.name if model.name == 'model' else model.name} ({info['kind']}) / {data.name}")
        score(info["kind"], model, data, info, device, conf["score"], out, (out if data_name else model) / "score.json")
    if data_name and len(jobs) > 1:
        side = jobs[0][3].parent / "side"   # --run 순서대로 왼쪽부터
        shutil.rmtree(side, ignore_errors=True)
        side.mkdir()
        for f in sorted((jobs[0][3] / "val").glob("*.jpg")):
            cv2.imwrite(str(side / f.name), np.hstack([cv2.imread(str(j[3] / "val" / f.name)) for j in jobs]))
        print("\n나란히 놓은 그림:", side)


# ---------------------------------------------------------------- MLflow
def register_cmd(kind, model: Path, change: str, note: str) -> list:
    return [str(REPO / "venvs/mlflow/bin/python"), str(REPO / "tools/model_register.py"), "add", "--name", NAMES[kind],
            "--dir", str(model), "--change", change, "--data", note]


def mlflow_env(url: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.setdefault("MLFLOW_TRACKING_URI", url)
    env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    return env


def can_register(kind: str, env: dict) -> bool:
    cmd = register_cmd(kind, Path("."), "", "")[:2] + ["list", "--name", NAMES[kind]]
    try:
        return subprocess.run(cmd, env=env, timeout=60, capture_output=True, check=False).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["yolo", "rfdetr", "score"])
    ap.add_argument("--data", help="datasets/export/ 안의 데이터셋 이름. score에서 빼면 학습한 데이터셋")
    ap.add_argument("--change", type=text, help="이전 버전과 무엇이 달라졌는지 (MLflow, docs/MODELS.md에 남음)")
    ap.add_argument("--note", type=text, help="어떤 데이터인지 한 줄")
    ap.add_argument("--smoke", action="store_true", help="1바퀴만. 끝까지 되는지 확인용이고 올리지 않는다")
    ap.add_argument("--run", type=Path, nargs="+", help="score: 학습 결과 폴더나 받은 모델 폴더. 여러 개면 비교")
    ap.add_argument("--device", default=None, help="기본 cuda. 시험은 cpu도 됨")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int, help="메모리가 모자라면 줄인다")
    a = ap.parse_args()
    conf = load_config()["train"]

    import torch
    device = a.device or "cuda"
    if device.startswith("cuda") and not torch.cuda.is_available():
        ap.error("이 PC에서 GPU를 쓸 수 없다 (nvidia-smi와 torch 설치 확인). 시험만 하려면 --smoke --device cpu")

    if a.kind == "score":
        if not a.run:
            ap.error("score에는 --run이 필요하다")
        rescore(a.run, a.data, device, conf)
        return 0

    if not a.data:
        ap.error("--data가 필요하다")
    data = ROOT / conf["export"] / a.data
    if not (data / "info.json").exists():
        ap.error(f"데이터셋이 없음: {data} (노트북에서 내보낸 폴더를 여기로 복사)")
    if not a.smoke and not (a.change and a.note):
        ap.error("--change와 --note가 필요하다 (팀 규칙: 적지 않으면 MLflow에 올리지 않는다)")
    env = mlflow_env(conf["mlflow"])
    if not a.smoke and not can_register(a.kind, env):
        print(f"경고: 지금은 MLflow에 올릴 수 없다 (venvs/mlflow 또는 {env['MLFLOW_TRACKING_URI']}). 학습은 하고, 끝나면 올리는 명령을 알려 준다.")

    dataset = json.loads((data / "info.json").read_text(encoding="utf-8"))
    t = {**conf[a.kind]}
    t["epochs"] = a.epochs or (1 if a.smoke else t["epochs"])
    t["batch"] = a.batch or t["batch"]
    run_dir = ROOT / conf["output"] / f"{a.data}_{a.kind}_{datetime.now():%m%d_%H%M%S}{'_smoke' if a.smoke else ''}"
    (run_dir / "model").mkdir(parents=True)
    t0 = time.time()
    best = {"yolo": train_yolo, "rfdetr": train_rfdetr}[a.kind](data, run_dir, t, device)
    if not best.is_file():
        print(f"학습 결과 파일이 없음: {best}")
        return 1
    shutil.copy2(best, run_dir / "model" / best.name)
    import importlib.metadata as md
    info = {"kind": a.kind, "weights": best.name, "train": t, "dataset": dataset, "minutes": round((time.time() - t0) / 60, 1),
            "device": torch.cuda.get_device_name() if device.startswith("cuda") else device,
            "versions": {p: md.version(p) for p in ("torch", "ultralytics", "rfdetr")}}
    (run_dir / "model/info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    score(a.kind, run_dir / "model", data, info, device, conf["score"], run_dir, run_dir / "model/score.json")
    print(f"모델: {run_dir / 'model'} (학습 {info['minutes']}분)")
    if a.smoke:
        print("시험이라 MLflow에 올리지 않았다.")
        return 0
    cmd = register_cmd(a.kind, run_dir / "model", a.change, f"{a.note} (데이터셋 {a.data}, sha256 {dataset['sha256'][:12]})")
    try:
        done = subprocess.run(cmd, env=env, check=False).returncode == 0
    except OSError:
        done = False
    if not done:
        print("MLflow에 올리지 못했다. 올리기 전에는 학습이 끝난 것이 아니다. 저장소 루트에서:\n  "
              f"MLFLOW_TRACKING_URI={env['MLFLOW_TRACKING_URI']} " + shlex.join(cmd))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
