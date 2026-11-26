from datetime import datetime, timedelta, timezone

from recommendation.app.server import Lab
from recommendation.core.miner_cases import miner_cases
from recommendation.core.training_cases import Coverage, Exposure, OpenEvent, Slate, label_slate


def test_projected_slate_feeds_existing_pair_builder_without_later_user_state():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    end = now + timedelta(days=1)
    slate = Slate("slate", "reader", now, now, (), (
        Exposure("positive", now, "v1", now, (OpenEvent(now, now),), now),
        Exposure("negative", now, "v1", now, (), now),
        Exposure("unseen", None, "v1", now),
    ))
    labelled = label_slate(slate, as_of=end, coverage=Coverage(now, end, end))
    articles, events = miner_cases(labelled,
        article_versions={("positive", "v1"): {"topic": "news", "format": "article"},
                          ("negative", "v1"): {"topic": "sport", "format": "article"}},
        candidate_contexts={"positive": {"recent_affinity": "high"}, "negative": {}})
    lab = object.__new__(Lab)
    lab.data = {"events": events}
    lab.config = {"pair_negative_ratio": 0, "relational_evidence_mode": "disabled"}
    lab._declared_context_features = ()
    lab._context_features = ("topic", "subcategory", "format", "recent_affinity", "history_size_bucket")
    by_id = {article["id"]: article for article in articles}
    lab.article = lambda identifier: by_id[identifier]
    lab.features = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("used later profile"))
    lab._pair_features = lambda left, right, *_: {"pair_topic": left["topic"] + ":" + right["topic"]}
    pairs = lab._pair_training_cases()
    assert len(pairs) == 2
    assert {pair["positive"] for pair in pairs} == {True, False}
    assert {pair["attrs"]["pair_topic"] for pair in pairs} == {"news:sport", "sport:news"}
    assert all(pair["impression"] == "slate" for pair in pairs)
    assert sum(pair["search_weight"] for pair in pairs) == 1.0
