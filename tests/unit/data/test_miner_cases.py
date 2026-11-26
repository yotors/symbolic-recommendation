from datetime import datetime, timedelta, timezone

import pytest

from recommendation.core.miner_cases import miner_cases
from recommendation.core.training_cases import Coverage, Exposure, OpenEvent, Slate, label_slate

T = datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_only_final_same_slate_cases_reach_miner_with_versioned_articles():
    slate = Slate("slate-1", "reader", T, T, ("history",), (
        Exposure("a", T, "v1", T, (OpenEvent(T, T),), T),
        Exposure("b", T, "v2", T, (), T),
        Exposure("c", None, "v3", T),
    ))
    end = T + timedelta(days=1)
    labelled = label_slate(slate, as_of=end, coverage=Coverage(T, end, end))
    articles, events = miner_cases(labelled,
        article_versions={("a", "v1"): {"topic": "news", "format": "article"},
                          ("b", "v2"): {"topic": "sports", "format": "video"}},
        candidate_contexts={"a": {"recent_affinity": "high"}, "b": {}})
    assert [e["action"] for e in events] == ["click", "skip"]
    assert all(e["impression"] == "slate-1" and e["history"] == ["history"] for e in events)
    assert [e["article"] for e in events] == [a["id"] for a in articles]
    assert all(e["history_size_bucket"] == "unknown" for e in events)
    assert len({e["article"] for e in events}) == 2


def test_missing_or_outcome_bearing_snapshots_are_rejected():
    slate = Slate("slate-1", "reader", T, T, (), (Exposure("a", T, "v1", T, (OpenEvent(T, T),), T),))
    labelled = label_slate(slate, as_of=T, coverage=None)
    with pytest.raises(ValueError, match="snapshots"):
        miner_cases(labelled, article_versions={}, candidate_contexts={})
    with pytest.raises(ValueError, match="feature schema"):
        miner_cases(labelled, article_versions={("a", "v1"): {"topic": "news", "format": "article"}},
                    candidate_contexts={"a": {"clicked": "yes"}})
