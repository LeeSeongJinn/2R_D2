"""아주 작은 SmolVLA(약 1MB, 무작위 값)를 만든다. 인터넷도 그래픽카드도 필요 없다. 이 스크립트는 로봇을 움직이지 않는다.
  venvs/smolvla/bin/python tools/act/tiny_smolvla.py <빈 폴더>      → <폴더>/base (공개 모델 대신 쓸 시작점)

학습·채점·서버의 코드가 이어지는지 보는 시험용이다. 구조와 입력·출력 모양만 진짜와 같고, 배운 것이 없다. MLflow에 올리지 않는다.
"""
import json
import sys
from pathlib import Path

WORDS = "pull a tissue out of the box pick up bottle cup charger earbuds case".split()


def backbone(to: Path) -> Path:
    """SmolVLM 자리에 들어갈 작은 언어·그림 모델의 설정과 낱말 사전."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, SmolVLMConfig, SmolVLMImageProcessor, SmolVLMProcessor, SmolVLMVideoProcessor
    special = ["<pad>", "<unk>", "<image>", "<fake_token_around_image>", "<global-img>", "<end_of_utterance>", "\n"]
    vocab = {w: i for i, w in enumerate([*special, *dict.fromkeys(WORDS)])}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>", eos_token="<end_of_utterance>", extra_special_tokens={
        "image_token": "<image>", "fake_image_token": "<fake_token_around_image>", "global_image_token": "<global-img>", "end_of_utterance_token": "<end_of_utterance>"})
    size = {"longest_edge": 512}
    SmolVLMProcessor(SmolVLMImageProcessor(size=size, max_image_size=size), fast, SmolVLMVideoProcessor(size=size), image_seq_len=64).save_pretrained(to)
    SmolVLMConfig(image_token_id=2, scale_factor=4,
                  vision_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2, "image_size": 512, "patch_size": 32},
                  text_config={"model_type": "llama", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
                               "vocab_size": len(vocab), "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 5, "max_position_embeddings": 512}).save_pretrained(to)
    return to


def base(to: Path) -> Path:
    """공개 모델과 같은 입력·출력(값 6개, 카메라 3대)을 가진 작은 SmolVLA."""
    import torch
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    six = lambda t: PolicyFeature(type=t, shape=(6,))  # noqa: E731
    c = SmolVLAConfig(vlm_model_name=str(backbone(to / "vlm")), num_vlm_layers=4, device="cpu", push_to_hub=False,
                      input_features={"observation.state": six(FeatureType.STATE), **{f"observation.images.camera{i}": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)) for i in (1, 2, 3)}},
                      output_features={"action": six(FeatureType.ACTION)})
    torch.manual_seed(0)
    out = to / "base"
    SmolVLAPolicy(c).save_pretrained(out)
    stats = {k: {"mean": torch.zeros(6), "std": torch.ones(6), "min": -torch.ones(6), "max": torch.ones(6)} for k in ("observation.state", "action")}
    for p in make_pre_post_processors(c, dataset_stats=stats):
        p.save_pretrained(out)
    return out


if __name__ == "__main__":
    print(base(Path(sys.argv[1]).resolve()))
    print(json.dumps(sorted(p.name for p in (Path(sys.argv[1]) / "base").iterdir())))
