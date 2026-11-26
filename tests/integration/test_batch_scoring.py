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
