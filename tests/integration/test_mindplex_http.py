"""Opt-in end-to-end test against an isolated backend and scorer."""
import json
import os
import urllib.error
import urllib.request

import pytest


@pytest.mark.skipif(not os.environ.get("MINDPLEX_TEST_BACKEND"), reason="isolated services not configured")
def test_backend_scores_and_persists_real_reasoner_slates():
    psycopg = pytest.importorskip("psycopg")
    base = os.environ["MINDPLEX_TEST_BACKEND"].rstrip("/")
    token = os.environ["MINDPLEX_TEST_ADMIN_TOKEN"]
    users = [int(value) for value in os.environ["MINDPLEX_TEST_USERS"].split(",")]
    url = base + "/internal/symbolic-recommendation/score"
    request = urllib.request.Request(url, data=json.dumps({"userIds": users}).encode(), method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        results = json.load(response)["data"]["results"]
    assert [row["userId"] for row in results] == users
    for row in results:
        assert row["error"] is None and row["shadowRunId"]
        result = row["result"]
        assert result["ruleVersion"] > 0 and len(result["modelSha256"]) == 64
        candidates = result["snapshot"]["candidates"]["candidatePostIds"]
        actual = [int(item["article"]["id"].split(":")[1]) for item in result["recommendations"]]
        assert len(actual) == len(candidates) and set(actual) == set(candidates)
        assert all(item["engine"] == "PeTTaChainer" for item in result["recommendations"])
    with psycopg.connect(os.environ["MINDPLEX_TEST_DATABASE_URL"]) as db:
        for row in results:
            saved = db.execute("select user_id, rankings from symbolic_recommendation_runs where id = %s",
                               (row["shadowRunId"],)).fetchone()
            assert saved[0] == row["userId"]
            assert [item["postId"] for item in saved[1]] == [
                int(item["article"]["id"].split(":")[1]) for item in row["result"]["recommendations"]]


def test_worker_authenticates_before_reading_request():
    base = os.environ.get("MINDPLEX_TEST_SCORER")
    if not base:
        pytest.skip("isolated scorer not configured")
    request = urllib.request.Request(base.rstrip("/") + "/v1/batch", data=b'{"userIds":[1]}', method="POST")
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(request, timeout=5)
    assert error.value.code == 401
