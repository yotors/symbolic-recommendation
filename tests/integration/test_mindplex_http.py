"""Opt-in end-to-end test against an isolated backend and scorer."""
import json
import os
import urllib.error
import urllib.request
from uuid import uuid4
from urllib.parse import urlsplit

import pytest


@pytest.mark.skipif(not os.environ.get("MINDPLEX_TEST_BACKEND"), reason="isolated services not configured")
def test_backend_scores_and_persists_real_reasoner_slates():
    psycopg = pytest.importorskip("psycopg")
    database_url = os.environ["MINDPLEX_TEST_DATABASE_URL"]
    parsed = urlsplit(database_url)
    if parsed.hostname not in ("localhost", "127.0.0.1", "::1") or not parsed.path.endswith("_test"):
        pytest.fail("integration test requires an isolated loopback *_test database")
    base = os.environ["MINDPLEX_TEST_BACKEND"].rstrip("/") + "/internal/symbolic-recommendation"
    token = os.environ["MINDPLEX_TEST_ADMIN_TOKEN"]
    users = [int(value) for value in os.environ["MINDPLEX_TEST_USERS"].split(",")]
    def call(method, path, body=None):
        request = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None,
            method=method, headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)["data"]
    job = str(uuid4())
    assert call("POST", "/jobs", {"requestId": job, "userIds": users})["created"]
    assert call("POST", "/jobs/drain", {})["outcome"] == "succeeded"
    result = call("GET", "/jobs/" + job)
    assert result["status"] == "succeeded"
    assert [row["userId"] for row in result["results"]] == sorted(users)
    with psycopg.connect(database_url) as db:
        for row in result["results"]:
            saved = db.execute("select user_id, model_sha256, snapshot, rankings from symbolic_recommendation_runs where id = %s",
                               (row["runId"],)).fetchone()
            assert saved[0] == row["userId"] and len(saved[1]) == 64
            assert set(item["postId"] for item in saved[3]) == set(saved[2]["candidates"]["candidatePostIds"])
            assert [item["rank"] for item in saved[3]] == list(range(1, len(saved[3]) + 1))


def test_worker_authenticates_before_reading_request():
    base = os.environ.get("MINDPLEX_TEST_SCORER")
    if not base:
        pytest.skip("isolated scorer not configured")
    request = urllib.request.Request(base.rstrip("/") + "/v1/batch", data=b'{"userIds":[1]}', method="POST")
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(request, timeout=5)
    assert error.value.code == 401
