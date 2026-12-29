"""등록한 사람(여러 명 가능)의 목소리인지 확인한다. 정지·긴급·도움 말은 여기를 거치지 않는다 (voice_node.py). 노트북 스피커 소리를 듣는 speaker.py와는 다른 것이다.

견본(숫자 묶음)은 tools/voice_id/enroll.py가 만든다. 소리는 저장하지 않는다. 보안 장치가 아니다 (녹음 재생은 통과할 수 있다).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .vad import CHUNK, SR, SileroVAD


def speech_only(audio: np.ndarray, prob, threshold: float = 0.5):
    """앞뒤 침묵을 잘라 낸 소리와 그 길이(초). 말이 없으면 빈 배열과 0."""
    voiced = [i for i in range(len(audio) // CHUNK) if prob(audio[i * CHUNK:(i + 1) * CHUNK]) >= threshold]
    if not voiced:
        return audio[:0], 0.0
    cut = audio[voiced[0] * CHUNK:(voiced[-1] + 1) * CHUNK]
    return cut, len(cut) / SR


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n else v


def voiceprint(embeddings: list) -> np.ndarray:
    return unit(np.mean([unit(e) for e in embeddings], axis=0))


class Embedder:
    def __init__(self, path: Path):
        import sherpa_onnx
        self.name = Path(path).stem
        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(path), num_threads=1, provider="cpu")
        self.model = sherpa_onnx.SpeakerEmbeddingExtractor(config)

    def __call__(self, audio: np.ndarray):
        """너무 짧아 계산할 수 없으면 None."""
        stream = self.model.create_stream()
        stream.accept_waveform(sample_rate=SR, waveform=audio)
        stream.input_finished()
        return np.array(self.model.compute(stream)) if self.model.is_ready(stream) else None


class VoiceID:
    def __init__(self, embed, prob_factory, prints: list, min_score: float, short_min_score: float, names: list | None = None):
        """prob_factory: 새로 시작한 말소리 감지기. 듣는 쪽 감지기와 상태를 같이 쓰지 않는다. prints: 견본들 (긴 말, 짧은 명령). names: 견본마다의 주인."""
        self.embed, self.prob_factory, self.prints = embed, prob_factory, [unit(v) for v in prints]
        self.min_score, self.short_min_score = min_score, short_min_score
        self.names = names or ["나"] * len(prints)

    def check(self, audio: np.ndarray, short: bool, only: str = ""):
        """(받을지, 점수). 말소리가 없거나 너무 짧아 잴 수 없으면 (False, None).
        only: 이 사람의 말만 받는다. 기준을 넘고, 등록한 사람 중 이 사람과 가장 비슷해야 한다. 점수는 이 사람과의 것."""
        cut, seconds = speech_only(audio, self.prob_factory())
        embedding = self.embed(cut) if seconds else None
        if embedding is None:
            return False, None
        scores = [float(np.dot(v, unit(embedding))) for v in self.prints]
        mine = [s for s, n in zip(scores, self.names) if n == only] if only else scores
        if not mine:                                      # 등록하지 않은 사람
            return False, None
        score = round(max(mine), 3)
        return max(mine) == max(scores) and score >= (self.short_min_score if short else self.min_score), score


def save(path, prints: list, model: str, names: list | None = None) -> None:
    """names: 견본마다의 주인."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, prints=np.stack(prints), model=model, names=np.array(names or ["나"] * len(prints)))


def _rows(path):
    """(견본마다의 (이름, 견본), 모델). 파일이 없으면 ([], None)."""
    if not Path(path).exists():
        return [], None
    with np.load(path) as saved:
        prints = list(saved["prints"])
        names = [str(n) for n in saved["names"]] if "names" in saved.files else ["나"] * len(prints)
        return list(zip(names, prints)), str(saved["model"])


def people(path) -> list:
    return list(dict.fromkeys(name for name, _ in _rows(path)[0]))


def save_person(path, name: str, prints: list, model: str) -> None:
    """name의 견본만 새로 넣는다. 다른 사람 것은 그대로 둔다."""
    rows, made_with = _rows(path)
    if rows and made_with != model:
        raise ValueError(f"기존 견본을 만든 모델({made_with})이 다릅니다. --delete로 모두 지운 뒤 다시 등록해 주세요")
    rows = [r for r in rows if r[0] != name] + [(name, p) for p in prints]
    save(path, [p for _, p in rows], model, [n for n, _ in rows])


def remove_person(path, name: str) -> bool:
    rows, model = _rows(path)
    left = [r for r in rows if r[0] != name]
    if len(left) == len(rows):
        return False
    if left:
        save(path, [p for _, p in left], model, [n for n, _ in left])
    else:
        Path(path).unlink()
    return True


def load_voice_id(cfg: dict, warn=print):
    """쓸 수 없으면 이유를 알리고 None (누구 말이든 받는다). 경로는 저장소 최상위 기준."""
    if not cfg.get("enabled"):
        return None
    try:
        model = Path(cfg["model"])
        with np.load(cfg["voiceprint"]) as saved:
            made_with = str(saved["model"])
        rows, _ = _rows(cfg["voiceprint"])
        if made_with != model.name:
            raise ValueError(f"견본을 만든 모델({made_with})이 설정의 모델과 다릅니다. 다시 등록해 주세요")
        embed, vad = Embedder(model), SileroVAD()

        def fresh():
            vad.reset()
            return vad
        return VoiceID(embed, fresh, [p for _, p in rows], cfg["min_score"], cfg["short_min_score"], [n for n, _ in rows])
    except Exception as e:
        warn(f"화자 확인을 쓸 수 없어 누구 목소리든 받습니다: {type(e).__name__}: {e}")
        return None
