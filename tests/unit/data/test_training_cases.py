from datetime import datetime, timedelta, timezone

import pytest

from recommendation.core.training_cases import (
    Coverage, Exposure, OpenEvent, Slate, chronological_split, comparable_pairs, label_slate,
)

T = datetime(2026, 1, 1, tzinfo=timezone.utc)
H = timedelta(hours=1)


def slate(exposures, *, at=T, snapshot=T, ident="s1"):
    return Slate(ident, "user", at, snapshot, ("old-post",), tuple(exposures))


def card(post, *, visible=T, opens=(), version="v1", captured=T):
    return Exposure(post, visible, version, captured, tuple(opens), visible)


def opened(at, recorded=None):
    return OpenEvent(at, recorded if recorded is not None else at)


def test_only_visible_certified_cases_form_pairs():
    value = slate([card("opened", opens=(opened(T + H),)), card("negative"),
                   card("unseen", visible=None), card("missing", version=None)])
    result = label_slate(value, as_of=T + 25*H, coverage=Coverage(T, T + 25*H, T + 25*H))
    assert [c.label for c in result.cases] == ["opened", "not_opened", "unknown", "unknown"]
    assert comparable_pairs(result) == (("opened", "negative"),)


def test_missing_coverage_or_unsettled_window_does_not_invent_negatives():
    value = slate([card("positive", opens=(opened(T + H),)), card("unknown")])
    for coverage in (None, Coverage(T, T + 2*H, T + 2*H)):
        result = label_slate(value, as_of=T + 2*H, coverage=coverage)
        assert [c.label for c in result.cases] == ["opened", "unknown"]
        assert comparable_pairs(result) == ()


def test_split_freezes_events_and_labels_before_boundaries():
    value = slate([card("late-open", opens=(opened(T + 26*H),)), card("pending")])
    result = chronological_split([value], train_end=T + 12*H,
                                 calibration_end=T + 36*H, test_end=T + 60*H,
                                 coverage=Coverage(T, T + 60*H, T + 60*H))
    assert [c.label for c in result["train"][0].cases] == ["unknown", "unknown"]
    assert not result["calibration"] and not result["test"]


def test_late_delivery_and_late_coverage_do_not_leak_into_split():
    value = slate([card("late", opens=(opened(T + H, T + 30*H),)), card("other")])
    coverage = Coverage(T, T + 24*H, T + 35*H)
    before = label_slate(value, as_of=T + 25*H, coverage=coverage)
    assert [c.label for c in before.cases] == ["unknown", "unknown"]
    after = label_slate(value, as_of=T + 36*H, coverage=coverage)
    assert [c.label for c in after.cases] == ["opened", "not_opened"]
    assert comparable_pairs(after) == (("late", "other"),)


def test_context_must_precede_exposure_and_ids_must_be_unique():
    coverage = Coverage(T, T + 25*H, T + 25*H)
    with pytest.raises(ValueError, match="pre-display"):
        label_slate(slate([card("p")], snapshot=T + H), as_of=T + 25*H, coverage=coverage)
    with pytest.raises(ValueError, match="content snapshot"):
        label_slate(slate([card("p", captured=T + H)]), as_of=T + 25*H, coverage=coverage)
    with pytest.raises(ValueError, match="unique"):
        label_slate(slate([card("p"), card("p")]), as_of=T + 25*H, coverage=coverage)


def test_boundary_open_is_not_within_window():
    value = slate([card("p", opens=(opened(T + 24*H),))])
    result = label_slate(value, as_of=T + 25*H, coverage=Coverage(T, T + 25*H, T + 25*H))
    assert result.cases[0].label == "not_opened"


def test_late_visibility_and_premature_coverage_cannot_label_a_case():
    late = Exposure("p", T, "v1", T, (opened(T + H),), T + 30*H)
    coverage = Coverage(T, T + 24*H, T + 24*H)
    assert label_slate(slate([late]), as_of=T + 25*H, coverage=coverage).cases[0].label == "unknown"
    assert label_slate(slate([late]), as_of=T + 31*H, coverage=coverage).cases[0].label == "opened"
    with pytest.raises(ValueError, match="coverage interval"):
        label_slate(slate([late]), as_of=T + 31*H, coverage=Coverage(T, T + 24*H, T + H))
