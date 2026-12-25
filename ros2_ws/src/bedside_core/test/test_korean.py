from bedside_core.korean import josa


def test_particle_follows_the_final_consonant():
    assert [josa(w, "을를") for w in ("병", "컵", "충전기", "에어팟", "RG2")] == ["병을", "컵을", "충전기를", "에어팟을", "RG2를"]
    assert josa("충전기", "이가") == "충전기가" and josa("", "은는") == "는"
