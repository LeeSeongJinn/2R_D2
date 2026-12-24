"""이미 배운 모델에서 이어 배울 출발점을 만든다. 이 스크립트는 로봇을 움직이지 않는다.
  venvs/act/bin/python tools/act/tune_start.py <배운 모델 폴더> <새 형식으로 짧게 학습한 폴더> <만들 폴더>
모양이 같은 가중치는 배운 모델 것을 쓰고, 입력·답의 뜻이 바뀐 층(상태 입력, 마지막 답)만 새 형식 것을 쓴다.
"""
import shutil
import sys
from pathlib import Path

NEW = ("action_head", "vae_encoder_action_input_proj")      # 모양은 같지만 뜻이 바뀐 층 (관절각 → 손끝 움직임)


def main(old: str, new: str, out: str) -> int:
    from safetensors.torch import load_file, save_file
    a, b = (load_file(f"{p}/model.safetensors") for p in (old, new))
    if a.keys() != b.keys():
        raise SystemExit("모델 구조가 달라 이어 배울 수 없습니다")
    fresh = [k for k in b if a[k].shape != b[k].shape or any(n in k for n in NEW)]
    shutil.copytree(new, out)
    (Path(out) / "train_config.json").unlink()
    save_file({k: (b if k in fresh else a)[k].contiguous() for k in b}, f"{out}/model.safetensors", metadata={"format": "pt"})
    print(f"가중치 {len(b)}개 중 {len(b) - len(fresh)}개를 이어받음. 새로 배울 것: {fresh}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
