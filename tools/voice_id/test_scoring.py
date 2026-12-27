import numpy as np

from scoring import CHUNK, rank, score, speech_only, summarize, too_long, voiceprint


def test_speech_only_cuts_silence():
    audio = np.concatenate([np.zeros(CHUNK * 3), np.ones(CHUNK * 2), np.zeros(CHUNK * 5)]).astype(np.float32)
    cut, seconds = speech_only(audio, lambda c: float(c.max()))
    assert len(cut) == CHUNK * 2 and seconds == CHUNK * 2 / 16000


def test_speech_only_silent():
    assert speech_only(np.zeros(CHUNK * 3, np.float32), lambda c: 0.0)[1] == 0.0


def test_voiceprint_and_score():
    p = voiceprint([[2.0, 0.0], [4.0, 0.0]])
    assert score(p, [5.0, 0.0]) == 1.0 and score(p, [0.0, 3.0]) == 0.0


def test_summary_counts_false_reject_and_accept():
    base = {"model": "m", "target": "가", "seconds": 0.5}
    rows = [{**base, "speaker": "가", "score": 0.45}, {**base, "speaker": "가", "score": None},
            {**base, "speaker": "나", "score": 0.55}]
    text = "\n".join(summarize(rows))
    assert "기준 0.4: 본인 거부 1/2, 타인 통과 1/1" in text
    assert "기준 0.6: 본인 거부 2/2, 타인 통과 0/1" in text


def test_too_long():
    assert too_long("응", 7.9) and too_long("물 줘", 8.0)
    assert not too_long("응", 0.5) and not too_long("귀요미 충전기 갖다 줘", 3.2)


def test_rank_puts_better_separation_first():
    def rows(model, own, other):
        return ([{"model": model, "target": "가", "speaker": "가", "score": s} for s in own]
                + [{"model": model, "target": "가", "speaker": "나", "score": s} for s in other])
    got = rank(rows("겹침", [0.3, 0.6], [0.5, 0.1]) + rows("갈림", [0.6, 0.7], [0.2, 0.1]))
    assert [t["model"] for t in got] == ["갈림", "겹침"]
    assert (got[0]["rejected"], got[1]["rejected"], got[1]["bar"]) == (0, 1, 0.5)
