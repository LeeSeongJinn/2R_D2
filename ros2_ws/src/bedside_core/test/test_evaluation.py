import pytest

from bedside_core.evaluation.trials import Trial, append, load, plan, summary, wilson


def t(method="rule", position="A", success=True, failure="", seconds=10.0, new=False):
    return Trial("2026-12-23T18:00:00", method, position, new, success, failure, seconds, "")


def test_wilson_interval_matches_known_values():
    lo, hi = wilson(7, 10)
    assert (round(lo, 2), round(hi, 2)) == (0.40, 0.89)
    assert wilson(0, 0) == (0.0, 0.0)


def test_csv_round_trip(tmp_path):
    f = tmp_path / "a" / "trials.csv"
    rows = [t(), t(success=False, failure="놓침", seconds=12.5, new=True)]
    for r in rows:
        append(f, r)
    assert load(f) == rows
    assert load(tmp_path / "none.csv") == []


def test_plan_skips_what_is_already_done_for_that_method():
    done = [t(position="A"), t(position="A"), t(method="act-v1", position="B")]
    assert plan(["A", "B"], 2, done, "rule") == ["B", "B"]
    assert plan(["A", "B"], 2, done, "act-v1") == ["A", "A", "B"]


def test_summary_counts_new_position_and_unsafe_separately():
    s = summary([t(), t(position="E", new=True, success=False, failure="위험정지"), t(method="act-v1")])
    assert s["rule"]["n"] == 2 and s["rule"]["ok"] == 1
    assert s["rule"]["new_n"] == 1 and s["rule"]["new_ok"] == 0
    assert s["rule"]["unsafe"] == 1 and s["rule"]["failures"] == {"위험정지": 1}
    assert s["act-v1"]["ok"] == 1


@pytest.mark.parametrize("bad", [dict(success=True, failure="놓침"), dict(success=False, failure=""),
                                 dict(success=False, failure="아무거나")])
def test_contradicting_result_is_refused(bad):
    with pytest.raises(ValueError):
        t(**bad)
