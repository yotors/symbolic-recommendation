import threading

import pytest

from recommendation.app.batch_scoring import ScoringJob, score_batch


class Scorer:
    def __init__(self):
        self.lock = threading.RLock()
        self.version = 3
        self.calls = []

    def score(self, user, *, candidates, contexts, limit, cache_result):
        assert self.lock._is_owned()
        assert limit == 0 and not cache_result
        self.calls.append(user)
        if user == "broken":
            raise RuntimeError("sensitive details")
        return [{"article": {"id": item}, "ranking_score": n}
                for n, item in enumerate(reversed(candidates))]


def test_each_user_gets_a_complete_versioned_slate_even_if_another_fails():
    scorer = Scorer()
    jobs = [ScoringJob("j1", "alice", ("a", "b")),
            ScoringJob("j2", "broken", ("c",)),
            ScoringJob("j3", "bob", ("d",))]
    results = score_batch(scorer, jobs)
    assert scorer.calls == ["alice", "broken", "bob"]
    assert [row["article"]["id"] for row in results[0]["rows"]] == ["b", "a"]
    assert results[0]["model_version"] == results[2]["model_version"] == 3
    assert results[1]["error"] == "RuntimeError" and results[1]["rows"] is None
    assert "sensitive" not in str(results[1])


def test_invalid_batch_is_rejected_before_any_job_runs():
    scorer = Scorer()
    with pytest.raises(ValueError, match="duplicate job"):
        score_batch(scorer, [ScoringJob("j", "a", ("1",)), ScoringJob("j", "b", ("2",))])
    with pytest.raises(ValueError, match="candidate slate"):
        score_batch(scorer, [ScoringJob("j", "a", ("1", "1"))])
    with pytest.raises(ValueError, match="contexts"):
        score_batch(scorer, [ScoringJob("j", "a", ("1",), {"2": {}})])
    assert scorer.calls == []


def test_incomplete_slate_is_reported_as_failure():
    scorer = Scorer()
    scorer.score = lambda *args, **kwargs: []
    result = score_batch(scorer, [ScoringJob("j", "a", ("1",))])[0]
    assert result["error"] == "RuntimeError" and result["rows"] is None
