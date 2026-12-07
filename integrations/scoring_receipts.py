"""PostgreSQL-backed, fenced receipts for the scoring service.

Call reserve only after admitting work. Native worker termination, admission,
account deletion, and HTTP error mapping remain the service's responsibility.
"""

from copy import deepcopy
from dataclasses import dataclass
import json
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

    def __init__(self, dsn):
        self.dsn = dsn

    def initialize(self):
        with psycopg.connect(self.dsn) as db:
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

    def reserve(self, *, owner, run_id, user_id, request_hash, lease_ms, timeout_ms):
        if (any(not isinstance(x, str) or not x for x in (owner, run_id, user_id, request_hash))
                or type(lease_ms) is not int or lease_ms < 1
                or type(timeout_ms) is not int or not 1 <= timeout_ms <= 15000):
            raise ValueError("invalid receipt identity or timing")
        attempt = uuid4()
        with psycopg.connect(self.dsn) as db:
            inserted = db.execute("""
                INSERT INTO scoring_receipts
                    (owner_id, run_id, user_id, request_hash, state, attempt,
                     lease_until, deadline, expires_at)
                VALUES (%s, %s, %s, %s, 'running', %s,
                    clock_timestamp() + %s * interval '1 millisecond',
                    clock_timestamp() + %s * interval '1 millisecond',
                    clock_timestamp() + interval '24 hours')
                ON CONFLICT (owner_id, run_id) DO NOTHING RETURNING attempt
            """, (owner, run_id, user_id, request_hash, attempt, lease_ms, timeout_ms)).fetchone()
            if inserted:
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
            db.execute("""
                UPDATE scoring_receipts SET state = 'running', attempt = %s,
                    lease_until = clock_timestamp() + %s * interval '1 millisecond',
                    deadline = clock_timestamp() + %s * interval '1 millisecond',
                    expires_at = clock_timestamp() + interval '24 hours',
                    response = NULL, failure = NULL
                WHERE owner_id = %s AND run_id = %s
            """, (attempt, lease_ms, timeout_ms, owner, run_id))
        return Reservation(attempt=str(attempt))

    def renew(self, *, owner, run_id, attempt, lease_ms):
        if type(lease_ms) is not int or lease_ms < 1:
            raise ValueError("lease must be positive")
        with psycopg.connect(self.dsn) as db:
            changed = db.execute("""
                UPDATE scoring_receipts SET lease_until = LEAST(deadline,
                    clock_timestamp() + %s * interval '1 millisecond')
                WHERE owner_id = %s AND run_id = %s AND attempt = %s AND state = 'running'
                    AND lease_until > clock_timestamp() AND deadline > clock_timestamp()
                RETURNING attempt
            """, (lease_ms, owner, run_id, attempt)).fetchone()
        if not changed:
            raise LostLease("receipt ownership expired or changed")

    def finish(self, *, owner, run_id, attempt, response=None, failure=None, retryable=False):
        if (response is None) == (failure is None):
            raise ValueError("supply exactly one of response or failure")
        if response is not None and not isinstance(response, dict):
            raise ValueError("response must be an object")
        if failure is not None and not isinstance(failure, dict):
            raise ValueError("failure must be an object")
        state = "completed" if response is not None else "retryable" if retryable else "terminal"
        with psycopg.connect(self.dsn) as db:
            changed = db.execute("""
                UPDATE scoring_receipts SET state = %s, response = %s, failure = %s,
                    expires_at = clock_timestamp() + interval '24 hours'
                WHERE owner_id = %s AND run_id = %s AND attempt = %s AND state = 'running'
                    AND lease_until > clock_timestamp() AND deadline > clock_timestamp()
                RETURNING attempt
            """, (state, Jsonb(response) if response is not None else None,
                   Jsonb(failure) if failure is not None else None, owner, run_id, attempt)).fetchone()
        if not changed:
            raise LostLease("receipt ownership expired or changed")

    def prune(self):
        """Remove expired settled operations; never delete a running attempt."""
        with psycopg.connect(self.dsn) as db:
            return db.execute("""
                DELETE FROM scoring_receipts
                WHERE state != 'running' AND expires_at <= clock_timestamp()
            """).rowcount


def run_scoring(receipts, *, owner, request, score, validate, lease_ms, remaining_ms):
    """Execute one admitted request, persisting only a complete validated response.

    ``remaining_ms`` must exclude time already spent in admission. The caller
    owns native worker cancellation and quarantine when the deadline expires.
    """
    if not isinstance(request, dict):
        raise ValueError("request must be an object")
    request = deepcopy(request)
    run_id, user_id = request.get("score_run_id"), request.get("user_id")
    digest = operation_hash(request)
    claim = receipts.reserve(owner=owner, run_id=run_id, user_id=user_id,
                             request_hash=digest, lease_ms=lease_ms,
                             timeout_ms=remaining_ms)
    if claim.response is not None:
        return claim.response
    if claim.failure is not None:
        raise StoredFailure(claim.failure)
    try:
        response = json.loads(rfc8785.dumps(score(request)))
        if operation_hash(request) != digest:
            raise ValueError("scorer modified the request")
        validate(request, response)
    except Exception as error:
        retryable = isinstance(error, TimeoutError)
        receipts.finish(owner=owner, run_id=run_id, attempt=claim.attempt,
                        failure={"code": "reasoning_timeout" if retryable else "reasoning_failed"},
                        retryable=retryable)
        raise
    receipts.finish(owner=owner, run_id=run_id, attempt=claim.attempt, response=response)
    return response
