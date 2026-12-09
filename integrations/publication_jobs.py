"""Durable, owner-scoped mining and artifact-build job state.

Active native attempts are never reclaimed just because a lease expired. A
crashed supervisor leaves its attempt quarantined until cleanup is confirmed.
"""
from contextlib import contextmanager
from datetime import timezone
import re
from uuid import uuid4

import psycopg
from psycopg.types.json import Jsonb
import rfc8785

from .rule_hash import operation_hash

MAX_BYTES = 2 * 1024 * 1024
KINDS = frozenset(('mining', 'build'))
_TOKEN = re.compile(r'[A-Za-z0-9._:-]{1,200}\Z')


class JobConflict(Exception):
    pass


class JobBusy(Exception):
    pass


class JobLeaseLost(Exception):
    pass


def _identity(owner, kind, job_id):
    if (not isinstance(owner, str) or not owner or kind not in KINDS
            or not isinstance(job_id, str) or not _TOKEN.fullmatch(job_id) or job_id in ('.', '..')):
        raise ValueError('invalid job identity')


def _encoded(value):
    result = rfc8785.dumps(value)
    if len(result) > MAX_BYTES:
        raise ValueError('job data exceeds size limit')
    return result


def _time(value):
    return value.astimezone(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z') if value else None


class PublicationJobs:
    def __init__(self, dsn):
        self.dsn = dsn

    @contextmanager
    def _db(self):
        with psycopg.connect(self.dsn, connect_timeout=2) as connection:
            connection.execute("SET LOCAL statement_timeout = '3000ms'")
            connection.execute("SET LOCAL lock_timeout = '2000ms'")
            yield connection

    def initialize(self):
        with self._db() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS recommendation_jobs (
                owner_id text NOT NULL, kind text NOT NULL CHECK (kind IN ('mining','build')),
                job_id text NOT NULL, fingerprint text, request jsonb,
                state text NOT NULL CHECK (state IN ('queued','running','cancelling','cancelled','succeeded','failed')),
                deadline timestamptz, lease_until timestamptz, attempt uuid,
                result jsonb, failure jsonb, expires_at timestamptz NOT NULL,
                PRIMARY KEY (owner_id, kind, job_id))''')
            db.execute("ALTER TABLE recommendation_jobs ADD COLUMN IF NOT EXISTS context jsonb")
            db.execute("ALTER TABLE recommendation_jobs ADD COLUMN IF NOT EXISTS identity jsonb")
            db.execute('''CREATE TABLE IF NOT EXISTS recommendation_job_workers (
                attempt uuid PRIMARY KEY, owner_id text NOT NULL, kind text NOT NULL, job_id text NOT NULL,
                FOREIGN KEY (owner_id, kind, job_id) REFERENCES recommendation_jobs(owner_id, kind, job_id))''')
            db.execute('CREATE INDEX IF NOT EXISTS recommendation_job_workers_kind_idx ON recommendation_job_workers(kind)')
            db.execute("ALTER TABLE recommendation_job_workers ADD COLUMN IF NOT EXISTS process_group bigint")
            db.execute("ALTER TABLE recommendation_job_workers ADD COLUMN IF NOT EXISTS process_scope text")

    @staticmethod
    def _view(row):
        if row is None:
            return None
        return {'state': row[0], 'deadline_at': _time(row[1]), 'result': row[2], 'error': row[3],
                'identity': row[4] if len(row) > 4 else None}

    def submit(self, *, owner, kind, job_id, request, duration_ms, context=None):
        _identity(owner, kind, job_id)
        if not isinstance(request, dict) or type(duration_ms) is not int or not 1 <= duration_ms <= 300000:
            raise ValueError('invalid job request or duration')
        _encoded(request)
        if context is not None and len(rfc8785.dumps(context)) > 16 * 1024 * 1024:
            raise ValueError('job context exceeds size limit')
        fingerprint = operation_hash(request)
        if kind == 'mining':
            identity = {'contract_version':request.get('contract_version'), 'mining_run_id':job_id,
                        'mining_profile_version':request.get('mining_profile_version'),
                        'dataset_id':request.get('dataset',{}).get('dataset_id'),
                        'dataset_sha256':request.get('dataset_sha256')}
        else:
            identity = {'contract_version':request.get('contract_version'), 'publication_id':job_id}
        with self._db() as db:
            db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", ('recommendation-admit:' + kind,))
            exists = db.execute('SELECT 1 FROM recommendation_jobs WHERE owner_id=%s AND kind=%s AND job_id=%s',
                                (owner,kind,job_id)).fetchone()
            if not exists:
                counts = db.execute("""SELECT count(*),count(*) FILTER (WHERE owner_id=%s)
                    FROM recommendation_jobs WHERE kind=%s AND state IN ('queued','running','cancelling')""",
                    (owner,kind)).fetchone()
                if counts[0] >= 100 or counts[1] >= 16:
                    raise JobBusy('job admission capacity occupied')
            inserted = db.execute('''INSERT INTO recommendation_jobs
                (owner_id,kind,job_id,fingerprint,request,context,identity,state,deadline,expires_at)
                VALUES (%s,%s,%s,%s,%s,%s,%s,'queued',clock_timestamp()+%s*interval '1 millisecond',
                        clock_timestamp()+interval '25 hours')
                ON CONFLICT DO NOTHING RETURNING state,deadline,result,failure,identity''',
                (owner, kind, job_id, fingerprint, Jsonb(request), Jsonb(context) if context is not None else None, Jsonb(identity), duration_ms)).fetchone()
            if inserted:
                return self._view(inserted)
            row = db.execute('''SELECT state,deadline,result,failure,identity,fingerprint FROM recommendation_jobs
                WHERE owner_id=%s AND kind=%s AND job_id=%s FOR UPDATE''', (owner,kind,job_id)).fetchone()
            if not row:
                raise JobBusy('job changed during submission')
            if row[5] is not None and row[5] != fingerprint:
                raise JobConflict('job id belongs to a different request')
            return self._view(row[:5])

    def get(self, *, owner, kind, job_id):
        _identity(owner, kind, job_id)
        with self._db() as db:
            db.execute('''UPDATE recommendation_jobs SET state='failed',request=NULL,context=NULL,lease_until=NULL,
                failure=%s,expires_at=clock_timestamp()+interval '24 hours'
                WHERE owner_id=%s AND kind=%s AND job_id=%s AND state IN ('queued','running')
                  AND deadline<=clock_timestamp()''',
                (Jsonb({'code':'reasoning_timeout','message':'Job deadline expired','retryable':False}),
                 owner,kind,job_id))
            row = db.execute('''SELECT state,deadline,result,failure,identity FROM recommendation_jobs
                WHERE owner_id=%s AND kind=%s AND job_id=%s''', (owner,kind,job_id)).fetchone()
            return self._view(row)

    def pending(self, *, owner, limit=100):
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError('invalid queue limit')
        with self._db() as db:
            rows = db.execute('''SELECT owner_id,kind,job_id FROM recommendation_jobs
                WHERE state='queued' AND owner_id=%s ORDER BY deadline,owner_id,kind,job_id LIMIT %s''', (owner,limit)).fetchall()
        return [tuple(row) for row in rows]

    def claim(self, *, owner, kind, job_id, lease_ms=5000):
        _identity(owner, kind, job_id)
        if type(lease_ms) is not int or not 100 <= lease_ms <= 60000:
            raise ValueError('invalid lease')
        attempt = uuid4()
        with self._db() as db:
            db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", ('recommendation-job:' + kind,))
            row = db.execute('''SELECT state, request, deadline, deadline > clock_timestamp(), context,
                floor(extract(epoch from (deadline-clock_timestamp()))*1000)::bigint
                FROM recommendation_jobs WHERE owner_id=%s AND kind=%s AND job_id=%s FOR UPDATE''',
                (owner,kind,job_id)).fetchone()
            if not row or row[0] != 'queued':
                return None
            if not row[3]:
                db.execute('''UPDATE recommendation_jobs SET state='failed',request=NULL,context=NULL,
                    failure=%s,expires_at=clock_timestamp()+interval '24 hours'
                    WHERE owner_id=%s AND kind=%s AND job_id=%s''',
                    (Jsonb({'code':'reasoning_timeout','message':'Job deadline expired','retryable':False}),owner,kind,job_id))
                return None
            if db.execute('SELECT 1 FROM recommendation_job_workers WHERE kind=%s LIMIT 1', (kind,)).fetchone():
                raise JobBusy('worker capacity occupied or quarantined')
            db.execute('''INSERT INTO recommendation_job_workers(attempt,owner_id,kind,job_id)
                VALUES (%s,%s,%s,%s)''', (attempt,owner,kind,job_id))
            db.execute('''UPDATE recommendation_jobs SET state='running',attempt=%s,
                lease_until=LEAST(deadline,clock_timestamp()+%s*interval '1 millisecond')
                WHERE owner_id=%s AND kind=%s AND job_id=%s''', (attempt,lease_ms,owner,kind,job_id))
            return {'attempt':str(attempt), 'request':row[1], 'deadline_at':_time(row[2]), 'context':row[4], 'remaining_ms':row[5]}

    def register_worker(self, *, owner, kind, job_id, attempt, process_group, process_scope):
        """Record a ready worker only while its fenced lease is still live."""
        _identity(owner,kind,job_id)
        if (type(process_group) is not int or process_group < 1 or not isinstance(process_scope,str)
                or not process_scope or len(process_scope) > 256):
            raise ValueError('invalid worker identity')
        with self._db() as db:
            row = db.execute('''UPDATE recommendation_job_workers SET process_group=%s,process_scope=%s
                WHERE attempt=%s AND owner_id=%s AND kind=%s AND job_id=%s AND EXISTS (
                  SELECT 1 FROM recommendation_jobs j WHERE j.owner_id=%s AND j.kind=%s AND j.job_id=%s
                    AND j.attempt=%s AND j.state='running' AND j.lease_until>clock_timestamp()
                    AND j.deadline>clock_timestamp()) RETURNING attempt''',
                (process_group,process_scope,attempt,owner,kind,job_id,owner,kind,job_id,attempt)).fetchone()
        if not row:
            raise JobLeaseLost('worker could not be registered under its lease')

    def recoverable_workers(self, *, owner, process_scope):
        """Find expired or cancelled local attempts whose process IDs were recorded."""
        with self._db() as db:
            return db.execute('''SELECT w.kind,w.job_id,w.attempt,w.process_group
                FROM recommendation_job_workers w JOIN recommendation_jobs j
                  ON (j.owner_id,j.kind,j.job_id)=(w.owner_id,w.kind,w.job_id)
                WHERE w.owner_id=%s AND w.process_scope=%s AND w.process_group IS NOT NULL
                  AND (j.state IN ('failed','cancelling','cancelled') OR j.lease_until<=clock_timestamp()
                       OR j.deadline<=clock_timestamp())''', (owner,process_scope)).fetchall()

    def renew(self, *, owner, kind, job_id, attempt, lease_ms=5000):
        _identity(owner,kind,job_id)
        if type(lease_ms) is not int or not 100 <= lease_ms <= 60000:
            raise ValueError('invalid lease')
        with self._db() as db:
            row = db.execute('''UPDATE recommendation_jobs SET lease_until=LEAST(deadline,
                    clock_timestamp()+%s*interval '1 millisecond')
                WHERE owner_id=%s AND kind=%s AND job_id=%s AND attempt=%s AND state='running'
                  AND deadline>clock_timestamp() AND lease_until>clock_timestamp()
                RETURNING attempt''', (lease_ms,owner,kind,job_id,attempt)).fetchone()
        if not row:
            raise JobLeaseLost('attempt expired, cancelled, or replaced')

    def finish(self, *, owner, kind, job_id, attempt, result=None, error=None, publish=None):
        """Commit only after the caller has confirmed the worker stopped.

        An optional build publisher runs inside the same transaction after the
        fence check; a cancelled or stale worker cannot write an artifact.
        """
        _identity(owner,kind,job_id)
        if (result is None) == (error is None):
            raise ValueError('provide exactly one result or error')
        _encoded(result if result is not None else error)
        with self._db() as db:
            row = db.execute('''SELECT state,attempt,lease_until>clock_timestamp(),deadline>clock_timestamp()
                FROM recommendation_jobs WHERE owner_id=%s AND kind=%s AND job_id=%s FOR UPDATE''',
                (owner,kind,job_id)).fetchone()
            if not row or row[0] != 'running' or str(row[1]) != str(attempt) or not row[2] or not row[3]:
                raise JobLeaseLost('attempt expired, cancelled, or replaced')
            if publish is not None:
                if kind != 'build' or result is None:
                    raise ValueError('publication requires a successful build')
                result = publish(db, result)
                _encoded(result)
            updated = db.execute('''UPDATE recommendation_jobs SET state=%s,result=%s,failure=%s,request=NULL,context=NULL,
                lease_until=NULL,expires_at=clock_timestamp()+interval '24 hours'
                WHERE owner_id=%s AND kind=%s AND job_id=%s AND state='running' AND attempt=%s
                  AND lease_until>clock_timestamp() AND deadline>clock_timestamp() RETURNING attempt''',
                ('succeeded' if result is not None else 'failed', Jsonb(result) if result is not None else None,
                 Jsonb(error) if error is not None else None,owner,kind,job_id,attempt)).fetchone()
            if not updated:
                raise JobLeaseLost('attempt expired during publication')
            db.execute('DELETE FROM recommendation_job_workers WHERE attempt=%s', (attempt,))

    def cancel(self, *, owner, job_id):
        _identity(owner,'mining',job_id)
        with self._db() as db:
            db.execute('''INSERT INTO recommendation_jobs(owner_id,kind,job_id,state,expires_at)
                VALUES (%s,'mining',%s,'cancelled',clock_timestamp()+interval '24 hours')
                ON CONFLICT DO NOTHING''', (owner,job_id))
            row = db.execute('''SELECT state FROM recommendation_jobs
                WHERE owner_id=%s AND kind='mining' AND job_id=%s FOR UPDATE''', (owner,job_id)).fetchone()
            active = db.execute('''SELECT 1 FROM recommendation_job_workers
                WHERE owner_id=%s AND kind='mining' AND job_id=%s''', (owner,job_id)).fetchone()
            state = 'cancelling' if active else 'cancelled'
            db.execute('''UPDATE recommendation_jobs SET state=%s,request=NULL,context=NULL,result=NULL,failure=NULL,
                lease_until=NULL,expires_at=CASE WHEN state IN ('cancelled','cancelling') THEN expires_at
                    ELSE clock_timestamp()+interval '24 hours' END
                WHERE owner_id=%s AND kind='mining' AND job_id=%s''', (state,owner,job_id))
            return state

    def retire(self, *, owner, kind, job_id, attempt):
        """A supervisor calls this only after confirming process-group exit."""
        _identity(owner,kind,job_id)
        with self._db() as db:
            row = db.execute('''SELECT state,attempt,deadline>clock_timestamp(),lease_until>clock_timestamp()
                FROM recommendation_jobs WHERE owner_id=%s AND kind=%s AND job_id=%s FOR UPDATE''',
                (owner,kind,job_id)).fetchone()
            if not row or str(row[1]) != str(attempt):
                raise JobLeaseLost('attempt identity changed')
            db.execute('DELETE FROM recommendation_job_workers WHERE attempt=%s', (attempt,))
            if row[0] == 'cancelling':
                db.execute('''UPDATE recommendation_jobs SET state='cancelled',attempt=NULL,
                    expires_at=clock_timestamp()+interval '24 hours'
                    WHERE owner_id=%s AND kind=%s AND job_id=%s''', (owner,kind,job_id))
            elif row[0] == 'running':
                error = {'code':'reasoning_timeout' if not row[2] else 'reasoning_failed',
                         'message':'Job did not complete', 'retryable':False}
                db.execute('''UPDATE recommendation_jobs SET state='failed',request=NULL,context=NULL,attempt=NULL,lease_until=NULL,
                    failure=%s,expires_at=clock_timestamp()+interval '24 hours'
                    WHERE owner_id=%s AND kind=%s AND job_id=%s''', (Jsonb(error),owner,kind,job_id))
