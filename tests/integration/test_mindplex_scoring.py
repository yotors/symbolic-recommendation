import json

from recommendation.app.server import Lab, fixture as lab_fixture
from recommendation.integrations.mindplex import MindplexScorer, project_hydration
from recommendation.tests.unit.integrations.test_mindplex import fixture


def test_backend_snapshot_scores_with_real_reasoner_and_isolates_requests():
    source = Lab(data=lab_fixture())
    try:
        model = json.loads(json.dumps(source.serving_model()))
    finally:
        source.close()
    payload = fixture()
    job = project_hydration(payload)
    reference = Lab(data={"articles": job["articles"],
                          "users": {job["user"]: {"history": job["history"], "negative_history": []}},
                          "events": [], "tests": []}, serving_model=model, serving_only=True)
    scorer = MindplexScorer(model)
    try:
        expected = reference.score(job["user"], job["candidates"], limit=0, cache_result=False)
        result = scorer.score(payload)
        assert result["recommendations"] == expected
        assert result["modelSha256"] == reference._serving_model_sha256
        assert not scorer.lab._articles and not scorer.lab.data["users"]
        payload["posts"][0]["title"] = "Updated title"
        updated = scorer.score(payload)
        row = next(row for row in updated["recommendations"] if row["article"]["id"] == "post:10")
        assert row["article"]["title"] == "Updated title"
        assert not scorer.lab._articles and not scorer.lab.data["users"]
    finally:
        reference.close()
        scorer.close()
