"""Opt-in durable job and promotion checks on an isolated Mindplex test stack."""
import json
import os
from urllib.parse import urlsplit
import urllib.error
import urllib.request
from uuid import uuid4

import pytest


@pytest.fixture
def stack():
    backend = os.getenv("MINDPLEX_TEST_BACKEND")
    if not backend:
        pytest.skip("isolated Mindplex services not configured")
    psycopg = pytest.importorskip("psycopg")
    main = os.environ["MINDPLEX_TEST_DATABASE_URL"]
    knowledge = os.environ["MINDPLEX_TEST_KNOWLEDGE_URL"]
    for url in (main, knowledge):
        parsed = urlsplit(url)
        if parsed.hostname not in ("localhost", "127.0.0.1", "::1") or not parsed.path.endswith("_test"):
            pytest.fail("durable integration tests require isolated loopback *_test databases")
    token = os.environ["MINDPLEX_TEST_ADMIN_TOKEN"]
    users = [int(item) for item in os.environ["MINDPLEX_TEST_USERS"].split(",")]
    if len(users) != 2 or users[0] == users[1]:
        pytest.fail("provide two distinct synthetic users")
    def call(method, path, data=None):
        request = urllib.request.Request(backend.rstrip("/") + "/internal/symbolic-recommendation" + path,
            data=json.dumps(data).encode() if data is not None else None, method=method,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            return error.code, json.load(error)
    return psycopg, main, knowledge, users, call


def test_idempotent_batch_and_freshness_checked_promotion(stack):
    psycopg, main, knowledge, users, call = stack
    status, health = call("GET", "/jobs/health")
    assert status == 200 and {"queued", "running", "failed", "dueRefresh"} <= health["data"].keys()
    job = str(uuid4())
    status, body = call("POST", "/jobs", {"requestId": job, "userIds": users})
    assert status == 202 and body["data"]["created"]
    status, body = call("POST", "/jobs", {"requestId": job, "userIds": users[::-1]})
    assert status == 202 and not body["data"]["created"]
    assert call("POST", "/jobs", {"requestId": job, "userIds": users[:1]})[0] == 409
    status, body = call("POST", "/jobs/drain", {})
    assert status == 200 and body["data"] == {"jobId": job, "outcome": "succeeded"}
    status, body = call("GET", "/jobs/" + job)
    assert status == 200 and body["data"]["status"] == "succeeded"
    run = next(row["runId"] for row in body["data"]["results"] if row["userId"] == users[0])
    assert call("POST", f"/runs/{run}/promote", {})[0] == 200
    assert call("POST", f"/runs/{run}/promote", {})[0] == 200
    assert call("GET", f"/users/{users[0]}/active")[0] == 200
    fact_id = int.from_bytes(uuid4().bytes[:6], "big")
    try:
        with psycopg.connect(knowledge, autocommit=True) as db:
            db.execute("""INSERT INTO knowledge.facts
                (id,namespace,link_type,subject,predicate,object,stv_strength,stv_confidence,source)
                OVERRIDING SYSTEM VALUE VALUES (%s,%s,'Evaluation',%s,'liked','post:999999',1,1,'integration-test')""",
                (fact_id, f"user:{users[0]}", f"user:{users[0]}"))
        assert call("GET", f"/users/{users[0]}/active")[0] == 409
    finally:
        with psycopg.connect(knowledge, autocommit=True) as db:
            db.execute("DELETE FROM knowledge.facts WHERE id=%s", (fact_id,))


def test_partial_batch_retry_preserves_successful_run(stack):
    psycopg, main, knowledge, users, call = stack
    job = str(uuid4())
    first = int.from_bytes(uuid4().bytes[:6], "big")
    try:
        with psycopg.connect(knowledge, autocommit=True) as db:
            db.execute("""INSERT INTO knowledge.facts
              (id,namespace,link_type,subject,predicate,object,stv_strength,stv_confidence,source)
              OVERRIDING SYSTEM VALUE SELECT %s+n,%s,'Evaluation',%s,'open_rate','topic:integration-'||(%s+n),0.5,0.4,'integration-test'
              FROM generate_series(1,501) n""", (first, f"user:{users[1]}", f"user:{users[1]}", first))
        assert call("POST", "/jobs", {"requestId": job, "userIds": users})[0] == 202
        assert call("POST", "/jobs/drain", {})[1]["data"]["outcome"] == "reader_scoring_failed"
        state = call("GET", "/jobs/" + job)[1]["data"]
        assert state["status"] == "queued" and [r["userId"] for r in state["results"]] == [users[0]]
        assert call("POST", f"/runs/{state['results'][0]['runId']}/promote", {})[0] == 409
        with psycopg.connect(knowledge, autocommit=True) as db:
            db.execute("DELETE FROM knowledge.facts WHERE source='integration-test' AND id > %s AND id <= %s", (first, first + 501))
        with psycopg.connect(main, autocommit=True) as db:
            db.execute("UPDATE symbolic_recommendation_jobs SET available_at=now() WHERE id=%s", (job,))
        assert call("POST", "/jobs/drain", {})[1]["data"]["outcome"] == "succeeded"
        with psycopg.connect(main) as db:
            rows = db.execute("SELECT user_id,count(*) FROM symbolic_recommendation_runs WHERE job_id=%s GROUP BY user_id ORDER BY user_id", (job,)).fetchall()
        assert rows == [(user, 1) for user in sorted(users)]
    finally:
        with psycopg.connect(knowledge, autocommit=True) as db:
            db.execute("DELETE FROM knowledge.facts WHERE source='integration-test' AND id > %s AND id <= %s", (first, first + 501))


def test_deleted_reader_invalidates_a_completed_job(stack):
    deleted = os.getenv("MINDPLEX_TEST_DELETE_USER")
    if not deleted:
        pytest.skip("no disposable test reader supplied")
    user_id = int(deleted)
    psycopg, main, _knowledge, _users, call = stack
    job = str(uuid4())
    assert call("POST", "/jobs", {"requestId": job, "userIds": [user_id]})[0] == 202
    assert call("POST", "/jobs/drain", {})[1]["data"]["outcome"] == "succeeded"
    with psycopg.connect(main, autocommit=True) as db:
        db.execute("DELETE FROM users WHERE id=%s", (user_id,))
        assert db.execute("SELECT count(*) FROM symbolic_recommendation_runs WHERE job_id=%s", (job,)).fetchone()[0] == 0
    state = call("GET", "/jobs/" + job)[1]["data"]
    assert state["status"] == "invalidated" and not state["results"]


def test_operator_can_retry_a_failed_job(stack):
    psycopg, main, _knowledge, users, call = stack
    job = str(uuid4())
    assert call("POST", "/jobs", {"requestId": job, "userIds": users[:1]})[0] == 202
    with psycopg.connect(main, autocommit=True) as db:
        db.execute("UPDATE symbolic_recommendation_jobs SET status='failed', attempts=3, last_error='scoring_failed', completed_at=now() WHERE id=%s", (job,))
    assert call("POST", f"/jobs/{job}/retry", {})[0] == 200
    state = call("GET", "/jobs/" + job)[1]["data"]
    assert state["status"] == "queued" and state["attempts"] == 0
    assert call("POST", "/jobs/drain", {})[1]["data"]["outcome"] == "succeeded"


def test_promotion_rejects_older_expired_and_unapproved_runs(stack):
    psycopg, main, _knowledge, users, call = stack
    def completed_run():
        job = str(uuid4())
        assert call("POST", "/jobs", {"requestId": job, "userIds": users[:1]})[0] == 202
        assert call("POST", "/jobs/drain", {})[1]["data"]["outcome"] == "succeeded"
        return call("GET", "/jobs/" + job)[1]["data"]["results"][0]["runId"]
    older, newer = completed_run(), completed_run()
    assert call("POST", f"/runs/{newer}/promote", {})[0] == 200
    assert call("POST", f"/runs/{older}/promote", {})[0] == 409
    with psycopg.connect(main, autocommit=True) as db:
        db.execute("UPDATE symbolic_recommendation_runs SET model_sha256=%s WHERE id=%s", ("0" * 64, newer))
    assert call("GET", f"/users/{users[0]}/active")[0] == 409
    with psycopg.connect(main, autocommit=True) as db:
        db.execute("UPDATE symbolic_recommendation_runs SET created_at=now()-interval '16 minutes' WHERE id=%s", (older,))
    assert call("POST", f"/runs/{older}/promote", {})[0] == 409
