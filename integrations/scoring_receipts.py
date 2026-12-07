"""PostgreSQL-backed, fenced receipts for the scoring service.

Call reserve only after admitting work. Native worker termination, admission,
account deletion, and HTTP error mapping remain the service's responsibility.
"""

from copy import deepcopy
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timezone
import hashlib
import hmac
import json
import time
from uuid import uuid4

import psycopg
from psycopg.types.json import Jsonb
import rfc8785

from .rule_hash import operation_hash


class ReceiptConflict(Exception):
    pass


class ReceiptBusy(Exception):
    pass


class LostLease(Exception):
    pass


class ReaderDeleted(Exception):
    pass


class StoredFailure(Exception):
    def __init__(self, failure):
        self.failure = failure
        super().__init__("operation previously failed")


@dataclass(frozen=True)
class Reservation:
    attempt: str | None = None
    response: dict | None = None
    failure: dict | None = None


class ScoringReceipts:
    """Each method commits its own short transaction; never hold one during inference."""

    def __init__(self, dsn, *, deletion_key):
        if not isinstance(deletion_key, bytes) or len(deletion_key) < 32:
            raise ValueError("deletion key must be at least 32 bytes and shared by all replicas")
        self.dsn = dsn
        self.deletion_key = deletion_key

    def _reader_key(self, owner, user_id):
        return hmac.new(self.deletion_key, rfc8785.dumps([owner, user_id]), hashlib.sha256).hexdigest()

    @contextmanager
    def _connection(self):
        with psycopg.connect(self.dsn, connect_timeout=2) as db:
            db.execute("SET LOCAL statement_timeout = '2000ms'")
            db.execute("SET LOCAL lock_timeout = '1000ms'")
            yield db

    def _check_key(self, db):
        row = db.execute("SELECT key_check FROM scoring_receipt_config WHERE singleton = true").fetchone()
        expected = hmac.new(self.deletion_key, b"scoring-receipts-key-v1", hashlib.sha256).hexdigest()
        if row is None or not hmac.compare_digest(row[0], expected):
            raise RuntimeError("scoring receipt deletion key does not match shared store")

    def initialize(self):
        with self._connection() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS scoring_receipt_config (
                    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
                    key_check text NOT NULL
                )
            """)
            check = hmac.new(self.deletion_key, b"scoring-receipts-key-v1", hashlib.sha256).hexdigest()
            db.execute("INSERT INTO scoring_receipt_config (singleton, key_check) VALUES (true, %s) ON CONFLICT DO NOTHING", (check,))
            self._check_key(db)
            db.execute("""
                CREATE TABLE IF NOT EXISTS scoring_receipts (
                    owner_id text NOT NULL,
                    run_id text NOT NULL,
                    user_id text NOT NULL,
                    request_hash text NOT NULL,
                    state text NOT NULL CHECK (state IN ('running', 'completed', 'retryable', 'terminal')),
                    attempt uuid NOT NULL,
                    lease_until timestamptz NOT NULL,
                    deadline timestamptz NOT NULL,
                    expires_at timestamptz NOT NULL,
                    response jsonb,
                    failure jsonb,
                    PRIMARY KEY (owner_id, run_id)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS scoring_deleted_readers (
                    reader_key text PRIMARY KEY,
                    deleted_at timestamptz NOT NULL DEFAULT clock_timestamp()
                )
            """)
            db.execute("ALTER TABLE scoring_deleted_readers ADD COLUMN IF NOT EXISTS deletion_id uuid")
            db.execute("ALTER TABLE scoring_deleted_readers ADD COLUMN IF NOT EXISTS completed_at timestamptz")
            db.execute("""
                CREATE TABLE IF NOT EXISTS scoring_live_attempts (
                    attempt uuid PRIMARY KEY,
                    reader_key text NOT NULL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS scoring_live_attempts_reader_idx ON scoring_live_attempts (reader_key)")
            # Preserve knowledge of work admitted before this schema upgrade.
            for owner, user, attempt in db.execute(
                    "SELECT owner_id, user_id, attempt FROM scoring_receipts WHERE state = 'running' FOR UPDATE"):
                db.execute("INSERT INTO scoring_live_attempts (attempt, reader_key) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                           (attempt, self._reader_key(owner, user)))

    def reserve(self, *, owner, run_id, user_id, request_hash, lease_ms, timeout_ms):
        if (any(not isinstance(x, str) or not x for x in (owner, run_id, user_id, request_hash))
                or type(lease_ms) is not int or lease_ms < 1
                or type(timeout_ms) is not int or not 1 <= timeout_ms <= 15000):
            raise ValueError("invalid receipt identity or timing")
        attempt = uuid4()
        deadline_monotonic = time.monotonic() + timeout_ms / 1000
        with self._connection() as db:
            self._check_key(db)
            reader_key = self._reader_key(owner, user_id)
            db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (reader_key,))
            if db.execute("SELECT 1 FROM scoring_deleted_readers WHERE reader_key = %s", (reader_key,)).fetchone():
                raise ReaderDeleted("reader has been deleted")
            budget = int((deadline_monotonic - time.monotonic()) * 1000)
            if budget < 1:
                raise TimeoutError("scoring deadline expired during reservation")
            inserted = db.execute("""
                INSERT INTO scoring_receipts
                    (owner_id, run_id, user_id, request_hash, state, attempt,
                     lease_until, deadline, expires_at)
                VALUES (%s, %s, %s, %s, 'running', %s,
                    clock_timestamp() + %s * interval '1 millisecond',
                    clock_timestamp() + %s * interval '1 millisecond',
                    clock_timestamp() + interval '24 hours')
                ON CONFLICT (owner_id, run_id) DO NOTHING RETURNING attempt
            """, (owner, run_id, user_id, request_hash, attempt, lease_ms, budget)).fetchone()
            if inserted:
                db.execute("INSERT INTO scoring_live_attempts (attempt, reader_key) VALUES (%s, %s)", (attempt, reader_key))
                return Reservation(attempt=str(attempt))
            row = db.execute("""
                SELECT user_id, request_hash, state, response, failure, lease_until, deadline
                FROM scoring_receipts WHERE owner_id = %s AND run_id = %s FOR UPDATE
            """, (owner, run_id)).fetchone()
            if row is None:
                raise ReceiptBusy("receipt removed during reservation; retry")
            reader, digest, state, response, failure, lease_until, deadline = row
            if reader != user_id or digest != request_hash:
                raise ReceiptConflict("run ID belongs to a different operation")
            if state == "completed":
                return Reservation(response=response)
            if state == "terminal":
                return Reservation(failure=failure)
            now = db.execute("SELECT clock_timestamp()").fetchone()[0]
            if state == "running" and lease_until > now and deadline > now:
                raise ReceiptBusy("operation is running")
            budget = int((deadline_monotonic - time.monotonic()) * 1000)
            if budget < 1:
                raise TimeoutError("scoring deadline expired during reservation")
            db.execute("""
                UPDATE scoring_receipts SET state = 'running', attempt = %s,
                    lease_until = clock_timestamp() + %s * interval '1 millisecond',
                    deadline = clock_timestamp() + %s * interval '1 millisecond',
                    expires_at = clock_timestamp() + interval '24 hours',
                    response = NULL, failure = NULL
                WHERE owner_id = %s AND run_id = %s
            """, (attempt, lease_ms, budget, owner, run_id))
            db.execute("INSERT INTO scoring_live_attempts (attempt, reader_key) VALUES (%s, %s)", (attempt, reader_key))
        return Reservation(attempt=str(attempt))

    def renew(self, *, owner, run_id, attempt, lease_ms):
        if type(lease_ms) is not int or lease_ms < 1:
            raise ValueError("lease must be positive")
        with self._connection() as db:
            self._check_key(db)
            changed = db.execute("""
                UPDATE scoring_receipts SET lease_until = LEAST(deadline,
                    clock_timestamp() + %s * interval '1 millisecond')
                WHERE owner_id = %s AND run_id = %s AND attempt = %s AND state = 'running'
                    AND lease_until > clock_timestamp() AND deadline > clock_timestamp()
                RETURNING attempt
            """, (lease_ms, owner, run_id, attempt)).fetchone()
        if not changed:
            raise LostLease("receipt ownership expired or changed")

    def ensure_owned(self, *, owner, run_id, attempt, user_id=None):
        """Fail closed when a worker is expired, reclaimed, or deleted."""
        with self._connection() as db:
            self._check_key(db)
            row = db.execute("""
                SELECT 1 FROM scoring_receipts
                WHERE owner_id = %s AND run_id = %s AND attempt = %s AND state = 'running'
                    AND lease_until > clock_timestamp() AND deadline > clock_timestamp()
            """, (owner, run_id, attempt)).fetchone()
            if not row and user_id is not None and db.execute(
                    "SELECT 1 FROM scoring_deleted_readers WHERE reader_key = %s",
                    (self._reader_key(owner, user_id),)).fetchone():
                raise ReaderDeleted("reader has been erased")
        if not row:
            raise LostLease("receipt ownership expired or changed")

    def finish(self, *, owner, run_id, attempt, response=None, failure=None, retryable=False):
        if (response is None) == (failure is None):
            raise ValueError("supply exactly one of response or failure")
        if response is not None and not isinstance(response, dict):
            raise ValueError("response must be an object")
        if failure is not None and not isinstance(failure, dict):
            raise ValueError("failure must be an object")
        state = "completed" if response is not None else "retryable" if retryable else "terminal"
        with self._connection() as db:
            self._check_key(db)
            changed = db.execute("""
                UPDATE scoring_receipts SET state = %s, response = %s, failure = %s,
                    expires_at = clock_timestamp() + interval '24 hours'
                WHERE owner_id = %s AND run_id = %s AND attempt = %s AND state = 'running'
                    AND lease_until > clock_timestamp() AND deadline > clock_timestamp()
                RETURNING attempt
            """, (state, Jsonb(response) if response is not None else None,
                   Jsonb(failure) if failure is not None else None, owner, run_id, attempt)).fetchone()
            if changed:
                db.execute("DELETE FROM scoring_live_attempts WHERE attempt = %s", (attempt,))
        if not changed:
            raise LostLease("receipt ownership expired or changed")

    def prune(self):
        """Remove expired settled operations; never delete a running attempt."""
        with self._connection() as db:
            self._check_key(db)
            return db.execute("""
                DELETE FROM scoring_receipts
                WHERE state != 'running' AND expires_at <= clock_timestamp()
            """).rowcount

    def delete_reader(self, *, owner, user_id):
        """Fence future admission and remove this reader's persisted receipts."""
        if any(not isinstance(x, str) or not x for x in (owner, user_id)):
            raise ValueError("invalid owner or reader")
        reader_key = self._reader_key(owner, user_id)
        with self._connection() as db:
            self._check_key(db)
            db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (reader_key,))
            db.execute("INSERT INTO scoring_deleted_readers (reader_key) VALUES (%s) ON CONFLICT DO NOTHING", (reader_key,))
            return db.execute("DELETE FROM scoring_receipts WHERE owner_id = %s AND user_id = %s", (owner, user_id)).rowcount

    def ensure_reader_active(self, *, owner, user_id):
        with self._connection() as db:
            self._check_key(db)
            if db.execute("SELECT 1 FROM scoring_deleted_readers WHERE reader_key = %s",
                          (self._reader_key(owner, user_id),)).fetchone():
                raise ReaderDeleted("reader has been erased")

    def _erasure_status(self, db, *, key, user_id):
        db.execute("""
            UPDATE scoring_deleted_readers SET completed_at = clock_timestamp()
            WHERE reader_key = %s AND deletion_id IS NOT NULL AND completed_at IS NULL
              AND NOT EXISTS (SELECT 1 FROM scoring_live_attempts WHERE reader_key = %s)
        """, (key, key))
        row = db.execute("SELECT deletion_id, deleted_at, completed_at FROM scoring_deleted_readers "
                         "WHERE reader_key = %s AND deletion_id IS NOT NULL", (key,)).fetchone()
        if row is None:
            return None
        deletion, blocked, completed = row
        timestamp = lambda value: value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        return {"contract_version": "mindplex-reader-erasure.v1", "user_id": user_id,
                "deletion_id": str(deletion), "state": "completed" if completed else "purging",
                "blocked_at": timestamp(blocked), "completed_at": timestamp(completed) if completed else None}

    def start_erasure(self, *, owner, user_id):
        key = self._reader_key(owner, user_id)
        with self._connection() as db:
            self._check_key(db)
            db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (key,))
            db.execute("""
                INSERT INTO scoring_deleted_readers (reader_key, deletion_id) VALUES (%s, %s)
                ON CONFLICT (reader_key) DO UPDATE SET deletion_id = COALESCE(scoring_deleted_readers.deletion_id, EXCLUDED.deletion_id)
            """, (key, uuid4()))
            db.execute("DELETE FROM scoring_receipts WHERE owner_id = %s AND user_id = %s", (owner, user_id))
            return self._erasure_status(db, key=key, user_id=user_id)

    def get_erasure(self, *, owner, user_id):
        key = self._reader_key(owner, user_id)
        with self._connection() as db:
            self._check_key(db)
            db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (key,))
            return self._erasure_status(db, key=key, user_id=user_id)

    def retire_attempt(self, *, owner, user_id, attempt):
        """Acknowledge worker cleanup after the isolated process group exits."""
        key = self._reader_key(owner, user_id)
        with self._connection() as db:
            self._check_key(db)
            db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (key,))
            db.execute("DELETE FROM scoring_live_attempts WHERE attempt = %s AND reader_key = %s", (attempt, key))
            self._erasure_status(db, key=key, user_id=user_id)


def run_scoring(receipts, *, owner, request, score, validate, lease_ms, remaining_ms,
                _score_with_claim=False):
    """Execute one admitted request, persisting only a complete validated response.

    ``remaining_ms`` must exclude time already spent in admission. The caller
    owns native worker cancellation and quarantine when the deadline expires.
    """
    if (not isinstance(request, dict) or type(remaining_ms) is not int
            or not 1 <= remaining_ms <= 15000):
        raise ValueError("invalid request or remaining deadline")
    deadline = time.monotonic() + remaining_ms / 1000
    request = deepcopy(request)
    run_id, user_id = request.get("score_run_id"), request.get("user_id")
    digest = operation_hash(request)
    budget = int((deadline - time.monotonic()) * 1000)
    if budget < 1:
        raise TimeoutError("scoring deadline expired before reservation")
    claim = receipts.reserve(owner=owner, run_id=run_id, user_id=user_id,
                             request_hash=digest, lease_ms=lease_ms,
                             timeout_ms=budget)
    if claim.response is not None:
        return claim.response
    if claim.failure is not None:
        raise StoredFailure(claim.failure)
    try:
        result = score(request, claim.attempt) if _score_with_claim else score(request)
        response = json.loads(rfc8785.dumps(result))
        if operation_hash(request) != digest:
            raise ValueError("scorer modified the request")
        validate(request, response)
        if time.monotonic() >= deadline:
            raise TimeoutError("scoring deadline expired before publication")
    except Exception as error:
        from .checked_query import ProofBudgetExceeded
        from .grounded_proofs import ProofSearchExhausted
        from .scoring_worker import WorkerCleanupIncomplete
        if isinstance(error, WorkerCleanupIncomplete):
            # Never acknowledge an attempt while its worker may still run.
            raise
        retryable = isinstance(error, TimeoutError)
        failure_code = ("reasoning_timeout" if retryable else
                        "limit_exceeded" if isinstance(error, (ProofBudgetExceeded, ProofSearchExhausted)) else "reasoning_failed")
        try:
            receipts.finish(owner=owner, run_id=run_id, attempt=claim.attempt,
                            failure={"code": failure_code},
                            retryable=retryable)
        except LostLease:
            # Expired or reclaimed attempts cannot record even their failure.
            receipts.retire_attempt(owner=owner, user_id=user_id, attempt=claim.attempt)
        raise
    try:
        receipts.finish(owner=owner, run_id=run_id, attempt=claim.attempt, response=response)
    except LostLease:
        receipts.retire_attempt(owner=owner, user_id=user_id, attempt=claim.attempt)
        receipts.ensure_reader_active(owner=owner, user_id=user_id)
        raise
    return response


def run_isolated_scoring(receipts, *, owner, request, score, validate, lease_ms, remaining_ms,
                         operation_started=None):
    """Score in a disposable process; never publish a timed-out worker result."""
    from .scoring_worker import run_isolated

    deadline = time.monotonic() + remaining_ms / 1000

    def ensure_active(data, attempt):
        try:
            receipts.ensure_owned(owner=owner, run_id=data["score_run_id"], attempt=attempt,
                                  user_id=data["user_id"])
        except LostLease:
            if time.monotonic() >= deadline:
                raise TimeoutError("scoring deadline expired") from None
            raise

    def isolated(data, attempt):
        remaining = int((deadline - time.monotonic()) * 1000)
        if remaining <= 0:
            raise TimeoutError("scoring deadline expired before worker start")
        response = run_isolated(score, data, timeout_ms=remaining,
                                ensure_active=lambda: ensure_active(data, attempt))
        if operation_started is not None:
            response["diagnostics"]["total_ms"] = int((time.monotonic() - operation_started) * 1000)
        return response

    try:
        return run_scoring(receipts, owner=owner, request=request, score=isolated,
                           validate=validate, lease_ms=lease_ms, remaining_ms=remaining_ms,
                           _score_with_claim=True)
    except LostLease:
        if time.monotonic() >= deadline:
            raise TimeoutError("scoring deadline expired") from None
        raise
