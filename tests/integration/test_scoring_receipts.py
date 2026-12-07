import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo
import pytest

from recommendation.integrations.scoring_receipts import (
    LostLease, ReceiptBusy, ReceiptConflict, ScoringReceipts, StoredFailure, run_scoring,
)


@pytest.fixture
def store():
    dsn = os.environ.get("RECOMMENDATION_RECEIPT_TEST_DSN")
    if not dsn:
        pytest.skip("set RECOMMENDATION_RECEIPT_TEST_DSN to an isolated PostgreSQL test database")
    schema = "receipt_test_" + uuid4().hex
    with psycopg.connect(dsn, autocommit=True) as db:
        db.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    isolated = make_conninfo(dsn, options=f"-c search_path={schema}")
    receipts = ScoringReceipts(isolated)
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
    assert reserve(ScoringReceipts(store.dsn)).response == {"scores": [1, 2]}
    child = subprocess.run([sys.executable, "-c", """
import os
from recommendation.integrations.scoring_receipts import ScoringReceipts
receipt = ScoringReceipts(os.environ['RECEIPT_CHILD_DSN']).reserve(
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
    unavailable = ScoringReceipts("postgresql://unused:unused@127.0.0.1:1/unused?connect_timeout=1")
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
    assert run_scoring(ScoringReceipts(store.dsn), **arguments) == {"results": ["1", "2"]}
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
        assert run_scoring(ScoringReceipts(store.dsn), **options) == result
        assert len(calls) == 1
    finally:
        scorer.close()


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
