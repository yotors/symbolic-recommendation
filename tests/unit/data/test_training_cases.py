from datetime import datetime, timedelta, timezone

import pytest

from recommendation.core.training_cases import Exposure, Slate, chronological_split, comparable_pairs, label_slate

T = datetime(2026, 1, 1, tzinfo=timezone.utc)
H = timedelta(hours=1)


def slate(exposures, *, at=T, snapshot=T, ident="s1"):
    return Slate(ident, "user", at, snapshot, ("old-post",), tuple(exposures))


def card(post, *, visible=T, opens=(), version="v1", captured=T):
    return Exposure(post, visible, version, captured, tuple(opens))


def test_only_visible_certified_cases_form_pairs():
    value = slate([card("opened", opens=(T + H,)), card("negative"),
                   card("unseen", visible=None), card("missing", version=None)])
    result = label_slate(value, as_of=T + 25*H, coverage_from=T,
                         coverage_through=T + 25*H)
    assert [c.label for c in result.cases] == ["opened", "not_opened", "unknown", "unknown"]
    assert comparable_pairs(result) == (("opened", "negative"),)


def test_missing_coverage_or_unsettled_window_does_not_invent_negatives():
    value = slate([card("positive", opens=(T + H,)), card("unknown")])
    for through in (None, T + 2*H):
        result = label_slate(value, as_of=T + 2*H,
                             coverage_from=T if through else None, coverage_through=through)
        assert [c.label for c in result.cases] == ["opened", "unknown"]
        assert comparable_pairs(result) == ()


def test_split_freezes_events_and_labels_before_boundaries():
    value = slate([card("late-open", opens=(T + 26*H,)), card("pending")])
    result = chronological_split([value], train_end=T + 12*H,
                                 calibration_end=T + 36*H, test_end=T + 60*H,
                                 coverage_from=T, coverage_through=T + 60*H)
    assert [c.label for c in result["train"][0].cases] == ["unknown", "unknown"]
    assert not result["calibration"] and not result["test"]


def test_context_must_precede_exposure_and_ids_must_be_unique():
    with pytest.raises(ValueError, match="pre-display"):
        label_slate(slate([card("p")], snapshot=T + H), as_of=T + 25*H,
                    coverage_from=T, coverage_through=T + 25*H)
    with pytest.raises(ValueError, match="content snapshot"):
        label_slate(slate([card("p", captured=T + H)]), as_of=T + 25*H,
                    coverage_from=T, coverage_through=T + 25*H)
    with pytest.raises(ValueError, match="unique"):
        label_slate(slate([card("p"), card("p")]), as_of=T + 25*H,
                    coverage_from=T, coverage_through=T + 25*H)


def test_boundary_open_is_not_within_window():
    value = slate([card("p", opens=(T + 24*H,))])
    result = label_slate(value, as_of=T + 25*H, coverage_from=T,
                         coverage_through=T + 25*H)
    assert result.cases[0].label == "not_opened"
