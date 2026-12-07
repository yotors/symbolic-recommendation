import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo
import pytest

from recommendation.integrations.rule_hash import operation_hash
from recommendation.integrations.scoring_receipts import (
    LostLease, ReaderDeleted, ReceiptBusy, ReceiptConflict, ScoringReceipts, StoredFailure,
    run_isolated_scoring, run_scoring,
)

KEY = b"test-deletion-key-not-for-production"


def score_real_isolated(request):
    from recommendation.integrations.mindplex import MindplexScorer
    scorer = MindplexScorer(request["model"])
    try:
        return scorer.score(request["hydration"])
    finally:
        scorer.close()


def score_hangs(_request):
    time.sleep(60)


def score_hangs_mark(request):
    Path(request["marker"]).write_text("started")
    time.sleep(60)

@pytest.fixture
def store():
    dsn = os.environ.get("RECOMMENDATION_RECEIPT_TEST_DSN")
    if not dsn:
        pytest.skip("set RECOMMENDATION_RECEIPT_TEST_DSN to an isolated PostgreSQL test database")
    schema = "receipt_test_" + uuid4().hex
    with psycopg.connect(dsn, autocommit=True) as db:
        db.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    isolated = make_conninfo(dsn, options=f"-c search_path={schema}")
    receipts = ScoringReceipts(isolated, deletion_key=KEY)
    receipts.initialize()
    try:
        yield receipts
    finally:
        with psycopg.connect(dsn, autocommit=True) as db:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def reserve(store, run="run-1", digest="hash-1"):
    return store.reserve(owner="owner", run_id=run, user_id="reader", request_hash=digest,
                         lease_ms=5000, timeout_ms=10000)


def expire(store, field, run="run-1"):
    with psycopg.connect(store.dsn) as db:
        db.execute(sql.SQL("UPDATE scoring_receipts SET {} = clock_timestamp() - interval '1 second' WHERE run_id = %s")
                   .format(sql.Identifier(field)), (run,))


def test_concurrent_duplicates_conflicts_and_durable_replay(store):
    def attempt(_):
        try:
            return reserve(store)
        except ReceiptBusy:
            return None

    with ThreadPoolExecutor(max_workers=10) as pool:
        claims = list(pool.map(attempt, range(10)))
    winners = [claim for claim in claims if claim is not None]
    assert len(winners) == 1
    with pytest.raises(ReceiptConflict):
        reserve(store, digest="changed")
    store.finish(owner="owner", run_id="run-1", attempt=winners[0].attempt, response={"scores": [1, 2]})
    assert reserve(ScoringReceipts(store.dsn, deletion_key=KEY)).response == {"scores": [1, 2]}
    child = subprocess.run([sys.executable, "-c", """
import os
from recommendation.integrations.scoring_receipts import ScoringReceipts
receipt = ScoringReceipts(os.environ['RECEIPT_CHILD_DSN'], deletion_key=b'test-deletion-key-not-for-production').reserve(
    owner='owner', run_id='run-1', user_id='reader', request_hash='hash-1',
    lease_ms=5000, timeout_ms=10000)
assert receipt.response == {'scores': [1, 2]}
"""], cwd=Path(__file__).resolve().parents[3],
                           env={**os.environ, "RECEIPT_CHILD_DSN": store.dsn}, capture_output=True, text=True)
    assert child.returncode == 0, child.stderr


@pytest.mark.parametrize("field", ["lease_until", "deadline"])
def test_takeover_fences_stale_completion_and_heartbeat(store, field):
    first = reserve(store)
    expire(store, field)
    second = reserve(store)
    assert first.attempt != second.attempt
    with pytest.raises(LostLease):
        store.finish(owner="owner", run_id="run-1", attempt=first.attempt, response={"stale": True})
    with pytest.raises(LostLease):
        store.renew(owner="owner", run_id="run-1", attempt=first.attempt, lease_ms=1000)
    store.finish(owner="owner", run_id="run-1", attempt=second.attempt, response={"ok": True})
    assert reserve(store).response == {"ok": True}


def test_failure_retry_and_terminal_failure(store):
    first = reserve(store)
    store.finish(owner="owner", run_id="run-1", attempt=first.attempt,
                 failure={"code": "timeout"}, retryable=True)
    second = reserve(store)
    assert second.attempt != first.attempt
    store.finish(owner="owner", run_id="run-1", attempt=second.attempt,
                 failure={"code": "invalid"})
    assert reserve(store).failure == {"code": "invalid"}


def test_expired_lease_cannot_be_renewed(store):
    first = reserve(store)
    expire(store, "lease_until")
    with pytest.raises(LostLease):
        store.renew(owner="owner", run_id="run-1", attempt=first.attempt, lease_ms=1000)


def test_store_outage_fails_before_reservation():
    unavailable = ScoringReceipts("postgresql://unused:unused@127.0.0.1:1/unused?connect_timeout=1", deletion_key=KEY)
    with pytest.raises(psycopg.OperationalError):
        reserve(unavailable)


def test_scoring_replays_without_inference_and_rejects_incomplete_response(store):
    request = {"score_run_id": "run-1", "user_id": "reader", "candidates": ["1", "2"]}
    calls = []

    def score(data):
        calls.append(1)
        return {"results": data["candidates"]}

    def validate(data, response):
        if response.get("results") != data["candidates"]:
            raise ValueError("incomplete slate")

    arguments = dict(owner="owner", request=request, score=score, validate=validate,
                     lease_ms=5000, remaining_ms=10000)
    assert run_scoring(store, **arguments) == {"results": ["1", "2"]}
    assert run_scoring(ScoringReceipts(store.dsn, deletion_key=KEY), **arguments) == {"results": ["1", "2"]}
    assert len(calls) == 1
    with pytest.raises(ReceiptConflict):
        run_scoring(store, **{**arguments, "request": {**request, "candidates": ["2", "1"]}})

    arguments["request"] = {**request, "score_run_id": "run-2"}
    with pytest.raises(ValueError, match="incomplete slate"):
        run_scoring(store, **{**arguments, "score": lambda _: {"results": ["1"]}})
    with pytest.raises(StoredFailure) as error:
        run_scoring(store, **arguments)
    assert error.value.failure == {"code": "reasoning_failed"}
    arguments["request"] = {**request, "score_run_id": "run-3"}
    def timeout(_):
        raise TimeoutError("deadline")
    with pytest.raises(TimeoutError):
        run_scoring(store, **{**arguments, "score": timeout})
    assert run_scoring(store, **arguments) == {"results": ["1", "2"]}


def test_scoring_rejects_request_mutation(store):
    request = {"score_run_id": "run-1", "user_id": "reader", "candidates": ["1"]}

    def mutate(data):
        data["candidates"].append("2")
        return {}

    with pytest.raises(ValueError, match="modified"):
        run_scoring(store, owner="owner", request=request, score=mutate,
                    validate=lambda *_: None, lease_ms=5000, remaining_ms=10000)
    assert request["candidates"] == ["1"]


def test_real_petta_scoring_replays_durable_response(store):
    import json
    from recommendation.app.server import Lab, fixture as lab_fixture
    from recommendation.integrations.mindplex import MindplexScorer
    from recommendation.tests.unit.integrations.test_mindplex import fixture as hydration_fixture

    source = Lab(data=lab_fixture())
    try:
        model = json.loads(json.dumps(source.serving_model()))
    finally:
        source.close()
    scorer = MindplexScorer(model)
    request = {"score_run_id": "real-petta", "user_id": "7", "hydration": hydration_fixture()}
    calls = []

    def score(data):
        calls.append(True)
        return scorer.score(data["hydration"])

    def validate(data, response):
        ids = {row["article"]["id"] for row in response["recommendations"]}
        if ids != {"post:10", "post:20"}:
            raise ValueError("incomplete slate")

    try:
        options = dict(owner="owner", request=request, score=score, validate=validate,
                       lease_ms=15000, remaining_ms=15000)
        result = run_scoring(store, **options)
        assert run_scoring(ScoringReceipts(store.dsn, deletion_key=KEY), **options) == result
        assert len(calls) == 1
    finally:
        scorer.close()


def test_isolated_real_petta_scoring_and_replay(store):
    import json
    from recommendation.app.server import Lab, fixture as lab_fixture
    from recommendation.tests.unit.integrations.test_mindplex import fixture as hydration_fixture

    source = Lab(data=lab_fixture())
    try:
        model = json.loads(json.dumps(source.serving_model()))
    finally:
        source.close()
    request = {"score_run_id": "isolated-petta", "user_id": "7",
               "hydration": hydration_fixture(), "model": model}

    def validate(_data, response):
        ids = {row["article"]["id"] for row in response["recommendations"]}
        if ids != {"post:10", "post:20"}:
            raise ValueError("incomplete slate")

    options = dict(owner="owner", request=request, score=score_real_isolated,
                   validate=validate, lease_ms=15000, remaining_ms=15000)
    first = run_isolated_scoring(store, **options)
    second = run_isolated_scoring(store, **options)
    assert first == second


def test_isolated_timeout_can_be_retried(store):
    request = {"score_run_id": "timed", "user_id": "7"}
    with pytest.raises(TimeoutError):
        run_isolated_scoring(store, owner="owner", request=request, score=score_hangs,
                             validate=lambda *_: None, lease_ms=500, remaining_ms=500)
    claim = store.reserve(owner="owner", run_id="timed", user_id="7",
                          request_hash=operation_hash(request), lease_ms=5000, timeout_ms=10000)
    assert claim.attempt


def test_delete_cancels_an_active_isolated_worker(store, tmp_path):
    marker = tmp_path / "started"
    request = {"score_run_id": "active", "user_id": "7", "marker": str(marker)}
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(run_isolated_scoring, store, owner="owner", request=request,
                           score=score_hangs_mark, validate=lambda *_: None,
                           lease_ms=15000, remaining_ms=15000)
        until = time.monotonic() + 8
        while not marker.exists() and time.monotonic() < until:
            time.sleep(0.05)
        assert marker.exists(), "isolated worker did not start"
        assert store.delete_reader(owner="owner", user_id="7") == 1
        with pytest.raises(ReaderDeleted):
            task.result(timeout=5)


def test_erasure_waits_for_isolated_worker_cleanup_across_replicas(store, tmp_path):
    marker = tmp_path / "started-erasure"
    request = {"score_run_id": "active-erasure", "user_id": "7", "marker": str(marker)}
    replica = ScoringReceipts(store.dsn, deletion_key=KEY)
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(run_isolated_scoring, store, owner="owner", request=request,
                           score=score_hangs_mark, validate=lambda *_: None,
                           lease_ms=15000, remaining_ms=15000)
        until = time.monotonic() + 8
        while not marker.exists() and time.monotonic() < until:
            time.sleep(0.05)
        assert marker.exists()
        pending = replica.start_erasure(owner="owner", user_id="7")
        assert pending["state"] == "purging" and pending["completed_at"] is None
        assert replica.start_erasure(owner="owner", user_id="7")["deletion_id"] == pending["deletion_id"]
        with pytest.raises(ReaderDeleted):
            task.result(timeout=5)
        finished = replica.get_erasure(owner="owner", user_id="7")
        assert finished["state"] == "completed" and finished["completed_at"] is not None
        assert finished["deletion_id"] == pending["deletion_id"]
        with psycopg.connect(store.dsn) as db:
            assert db.execute("SELECT count(*) FROM scoring_receipts").fetchone()[0] == 0
            assert db.execute("SELECT count(*) FROM scoring_live_attempts").fetchone()[0] == 0
        with pytest.raises(ReaderDeleted):
            store.reserve(owner="owner", run_id="new", user_id="7", request_hash="h", lease_ms=5000, timeout_ms=10000)
        assert replica.get_erasure(owner="other-owner", user_id="7") is None


def test_erasure_waits_for_every_stale_attempt_to_be_retired(store):
    first = reserve(store)
    expire(store, "lease_until")
    second = reserve(store)
    status = store.start_erasure(owner="owner", user_id="reader")
    assert status["state"] == "purging"
    store.retire_attempt(owner="owner", user_id="reader", attempt=second.attempt)
    assert store.get_erasure(owner="owner", user_id="reader")["state"] == "purging"
    store.retire_attempt(owner="owner", user_id="reader", attempt=first.attempt)
    assert store.get_erasure(owner="owner", user_id="reader")["state"] == "completed"


def test_unconfirmed_worker_cleanup_cannot_complete_erasure(store):
    from recommendation.integrations.scoring_worker import WorkerCleanupIncomplete
    request = {"score_run_id": "unsafe-cleanup", "user_id": "7"}
    def cannot_confirm(_):
        raise WorkerCleanupIncomplete("worker may still run")
    with pytest.raises(WorkerCleanupIncomplete):
        run_scoring(store, owner="owner", request=request, score=cannot_confirm,
                    validate=lambda *_: None, lease_ms=5000, remaining_ms=10000)
    status = store.start_erasure(owner="owner", user_id="7")
    assert status["state"] == "purging"
    with psycopg.connect(store.dsn) as db:
        attempt = db.execute("SELECT attempt FROM scoring_live_attempts").fetchone()[0]
    store.retire_attempt(owner="owner", user_id="7", attempt=str(attempt))
    assert store.get_erasure(owner="owner", user_id="7")["state"] == "completed"


def test_recreated_receipt_does_not_reuse_attempt_and_prune_preserves_running(store):
    first = reserve(store)
    with psycopg.connect(store.dsn) as db:
        db.execute("DELETE FROM scoring_receipts WHERE run_id = %s", ("run-1",))
    second = reserve(store)
    assert first.attempt != second.attempt
    with pytest.raises(LostLease):
        store.finish(owner="owner", run_id="run-1", attempt=first.attempt, response={})
    expire(store, "expires_at")
    assert store.prune() == 0
    store.finish(owner="owner", run_id="run-1", attempt=second.attempt, response={})
    expire(store, "expires_at")
    assert store.prune() == 1


def test_delete_fences_inflight_and_prevents_replay_or_late_retry(store):
    first = reserve(store)
    assert store.delete_reader(owner="owner", user_id="reader") == 1
    with pytest.raises(LostLease):
        store.finish(owner="owner", run_id="run-1", attempt=first.attempt, response={"late": True})
    for run in ("run-1", "new-run"):
        with pytest.raises(ReaderDeleted):
            reserve(ScoringReceipts(store.dsn, deletion_key=KEY), run=run)
    assert store.delete_reader(owner="owner", user_id="reader") == 0
    assert store.reserve(owner="other-owner", run_id="run-1", user_id="reader",
                         request_hash="hash", lease_ms=5000, timeout_ms=10000).attempt
    with psycopg.connect(store.dsn) as db:
        rows = db.execute("SELECT reader_key FROM scoring_deleted_readers").fetchall()
    assert len(rows) == 1 and "reader" not in rows[0][0]


def test_replica_with_different_deletion_key_cannot_admit_work(store):
    other = ScoringReceipts(store.dsn, deletion_key=b"different-deletion-key-for-testing!!")
    with pytest.raises(RuntimeError, match="deletion key does not match"):
        reserve(other)
    with pytest.raises(RuntimeError, match="deletion key does not match"):
        other.initialize()


def test_delete_and_admission_race_is_fenced(store):
    def admit(index):
        try:
            return reserve(store, run=f"race-{index}")
        except ReaderDeleted:
            return None

    with ThreadPoolExecutor(max_workers=12) as pool:
        pending = [pool.submit(admit, index) for index in range(20)]
        deleted = pool.submit(store.delete_reader, owner="owner", user_id="reader")
        claims = [future.result() for future in pending]
        deleted.result()
    for index, claim in enumerate(claims):
        if claim is not None:
            with pytest.raises(LostLease):
                store.finish(owner="owner", run_id=f"race-{index}", attempt=claim.attempt, response={})
    with pytest.raises(ReaderDeleted):
        reserve(store, run="late")
