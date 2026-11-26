from recommendation.app.batch_scoring import ScoringJob, score_batch
from recommendation.app.server import Lab, fixture


def test_batch_scores_full_slates_with_real_chainer():
    lab = Lab(data=fixture())
    try:
        jobs = [ScoringJob("one", "u1", ("n1", "n2", "n3")),
                ScoringJob("two", "u2", ("n4", "n5", "n6"))]
        results = score_batch(lab, jobs)
        assert [result["error"] for result in results] == [None, None]
        assert [len(result["rows"]) for result in results] == [3, 3]
        assert all(result["model_version"] == lab.version for result in results)
        assert [set(row["article"]["id"] for row in result["rows"]) for result in results] == [
            set(job.candidates) for job in jobs]
    finally:
        lab.close()


def test_shared_batch_matches_sequential_full_rows():
    from recommendation.app.batch_scoring import score_batch_shared
    lab = Lab(data=fixture())
    try:
        jobs = [ScoringJob("one", "u1", ("n1", "n2", "n3")),
                ScoringJob("two", "u2", ("n4", "n5", "n6")),
                ScoringJob("missing", "not-a-user", ("n1",))]
        expected = score_batch(lab, jobs)
        actual = score_batch_shared(lab, jobs)
        assert actual == expected
    finally:
        lab.close()


def test_shared_batch_preserves_user_specific_skip_evidence():
    from recommendation.app.batch_scoring import score_batch_shared
    lab = Lab(data=fixture())
    try:
        lab.event("u1", "n1", "skip")
        jobs = [ScoringJob("one", "u1", ("n1", "n2", "n3")),
                ScoringJob("two", "u2", ("n1", "n2", "n3"))]
        expected = score_batch(lab, jobs)
        actual = score_batch_shared(lab, jobs)
        assert actual == expected
        first = next(row for row in actual[0]["rows"] if row["article"]["id"] == "n1")
        second = next(row for row in actual[1]["rows"] if row["article"]["id"] == "n1")
        assert first["feedback_evidence"]["rule_ids"]
        assert not second["feedback_evidence"]["rule_ids"]
    finally:
        lab.close()
