"""Transactional job fencing with real PostgreSQL and independent connections."""
from concurrent.futures import ThreadPoolExecutor
import os
import time
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo
import pytest

from recommendation.integrations.publication_jobs import PublicationJobs, JobBusy, JobConflict, JobLeaseLost


@pytest.fixture
def jobs():
    dsn = os.environ.get('RECOMMENDATION_RECEIPT_TEST_DSN')
    if not dsn:
        pytest.skip('requires isolated PostgreSQL')
    schema = 'jobs_test_' + uuid4().hex
    with psycopg.connect(dsn, autocommit=True) as db:
        db.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
    store = PublicationJobs(make_conninfo(dsn, options=f'-c search_path={schema}'))
    store.initialize()
    try:
        yield store
    finally:
        with psycopg.connect(dsn, autocommit=True) as db:
            db.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))


def test_admission_idempotency_and_cancel_before_arrival(jobs):
    assert jobs.submit(owner='a', kind='mining', job_id='one', request={'x':1}, duration_ms=5000)['state'] == 'queued'
    assert jobs.submit(owner='a', kind='mining', job_id='one', request={'x':1}, duration_ms=5000)['state'] == 'queued'
    with pytest.raises(JobConflict):
        jobs.submit(owner='a', kind='mining', job_id='one', request={'x':2}, duration_ms=5000)
    assert jobs.cancel(owner='a', job_id='later') == 'cancelled'
    assert jobs.submit(owner='a', kind='mining', job_id='later', request={'x':1}, duration_ms=5000)['state'] == 'cancelled'
    assert jobs.get(owner='other', kind='mining', job_id='one') is None


def test_concurrent_claim_cancel_fences_commit_and_capacity(jobs):
    for job_id in ('one','two'):
        jobs.submit(owner='a', kind='mining', job_id=job_id, request={'job':job_id}, duration_ms=10000)
    def claim(job_id):
        try:
            return jobs.claim(owner='a', kind='mining', job_id=job_id)
        except JobBusy:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts = list(pool.map(claim, ('one','two')))
    assert sum(item is not None for item in attempts) == 1
    index = 0 if attempts[0] else 1
    current, other = ('one','two') if index == 0 else ('two','one')
    attempt = attempts[index]['attempt']
    assert jobs.cancel(owner='a', job_id=current) == 'cancelling'
    with pytest.raises(JobLeaseLost):
        jobs.finish(owner='a', kind='mining', job_id=current, attempt=attempt, result={'bad':True})
    with pytest.raises(JobLeaseLost):
        jobs.renew(owner='a', kind='mining', job_id=current, attempt=attempt)
    with pytest.raises(JobBusy):
        jobs.claim(owner='a', kind='mining', job_id=other)
    jobs.retire(owner='a', kind='mining', job_id=current, attempt=attempt)
    assert jobs.get(owner='a', kind='mining', job_id=current)['state'] == 'cancelled'
    assert jobs.claim(owner='a', kind='mining', job_id=other)


def test_fixed_deadline_and_quarantine_after_expired_lease(jobs):
    jobs.submit(owner='a',kind='mining',job_id='slow',request={'x':1},duration_ms=8000)
    attempt = jobs.claim(owner='a',kind='mining',job_id='slow',lease_ms=100)['attempt']
    time.sleep(.15)
    with pytest.raises(JobLeaseLost):
        jobs.finish(owner='a',kind='mining',job_id='slow',attempt=attempt,result={'bad':True})
    jobs.submit(owner='a',kind='mining',job_id='other',request={'x':2},duration_ms=8000)
    with pytest.raises(JobBusy):
        jobs.claim(owner='a',kind='mining',job_id='other')
    jobs.retire(owner='a',kind='mining',job_id='slow',attempt=attempt)
    assert jobs.get(owner='a',kind='mining',job_id='slow')['state'] == 'failed'
    assert jobs.claim(owner='a',kind='mining',job_id='other')


def test_build_publication_is_atomic_with_fenced_completion(jobs):
    with psycopg.connect(jobs.dsn) as db:
        db.execute('CREATE TABLE published_test (identity text PRIMARY KEY)')
    jobs.submit(owner='a',kind='build',job_id='build',request={'x':1},duration_ms=10000)
    attempt = jobs.claim(owner='a',kind='build',job_id='build')['attempt']
    def broken(db, result):
        db.execute("INSERT INTO published_test VALUES ('artifact')")
        raise RuntimeError('injected failure')
    with pytest.raises(RuntimeError):
        jobs.finish(owner='a',kind='build',job_id='build',attempt=attempt,result={'ok':True},publish=broken)
    with psycopg.connect(jobs.dsn) as db:
        assert db.execute('SELECT count(*) FROM published_test').fetchone()[0] == 0
    assert jobs.get(owner='a',kind='build',job_id='build')['state'] == 'running'
    def publish(db, result):
        db.execute("INSERT INTO published_test VALUES ('artifact')")
        return result
    jobs.finish(owner='a',kind='build',job_id='build',attempt=attempt,result={'ok':True},publish=publish)
    assert jobs.get(owner='a',kind='build',job_id='build')['result'] == {'ok':True}
    with psycopg.connect(jobs.dsn) as db:
        assert db.execute('SELECT count(*) FROM published_test').fetchone()[0] == 1


def test_build_rolls_back_if_lease_expires_during_publication(jobs):
    with psycopg.connect(jobs.dsn) as db:
        db.execute('CREATE TABLE published_test (identity text PRIMARY KEY)')
    jobs.submit(owner='a',kind='build',job_id='slow',request={'x':1},duration_ms=10000)
    attempt=jobs.claim(owner='a',kind='build',job_id='slow',lease_ms=100)['attempt']
    def late(db, result):
        db.execute("INSERT INTO published_test VALUES ('artifact')")
        time.sleep(.15)
        return result
    with pytest.raises(JobLeaseLost):
        jobs.finish(owner='a',kind='build',job_id='slow',attempt=attempt,result={'ok':True},publish=late)
    with psycopg.connect(jobs.dsn) as db:
        assert db.execute('SELECT count(*) FROM published_test').fetchone()[0] == 0
    jobs.retire(owner='a',kind='build',job_id='slow',attempt=attempt)


def test_first_admission_freezes_runtime_context(jobs):
    args={'owner':'a', 'kind':'mining', 'job_id':'context', 'request':{'x':1}, 'duration_ms':5000}
    jobs.submit(**args,context={'template':'original'})
    jobs.submit(**args,context={'template':'changed'})
    claim=jobs.claim(owner='a',kind='mining',job_id='context')
    assert claim['context']=={'template':'original'}


def test_deadline_reports_timeout_without_releasing_unconfirmed_worker(jobs):
    jobs.submit(owner='a',kind='mining',job_id='timed',request={'x':1},duration_ms=500)
    attempt=jobs.claim(owner='a',kind='mining',job_id='timed',lease_ms=500)['attempt']
    time.sleep(.6)
    expired=jobs.get(owner='a',kind='mining',job_id='timed')
    assert expired['state']=='failed' and expired['error']['code']=='reasoning_timeout'
    jobs.submit(owner='a',kind='mining',job_id='other',request={'x':2},duration_ms=5000)
    with pytest.raises(JobBusy):
        jobs.claim(owner='a',kind='mining',job_id='other')
    jobs.retire(owner='a',kind='mining',job_id='timed',attempt=attempt)
    assert jobs.claim(owner='a',kind='mining',job_id='other')


def test_recovery_requires_recorded_local_group_to_disappear(jobs):
    import subprocess
    import sys
    from recommendation.integrations.worker_recovery import local_process_scope, recover_local
    scope=local_process_scope()
    if scope is None:
        pytest.skip('requires Linux process identity')
    jobs.submit(owner='a',kind='mining',job_id='crashed',request={'x':1},duration_ms=10000)
    attempt=jobs.claim(owner='a',kind='mining',job_id='crashed',lease_ms=100)['attempt']
    worker=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],start_new_session=True)
    try:
        jobs.register_worker(owner='a',kind='mining',job_id='crashed',attempt=attempt,
                             process_group=worker.pid,process_scope=scope)
        time.sleep(.15)
        assert recover_local(jobs,owner='a')==0
        jobs.submit(owner='a',kind='mining',job_id='next',request={'x':2},duration_ms=10000)
        with pytest.raises(JobBusy):
            jobs.claim(owner='a',kind='mining',job_id='next')
        worker.terminate(); worker.wait(timeout=5)
        assert recover_local(jobs,owner='a')==1
        assert jobs.get(owner='a',kind='mining',job_id='crashed')['state']=='failed'
        assert jobs.claim(owner='a',kind='mining',job_id='next')
    finally:
        if worker.poll() is None:
            worker.kill(); worker.wait(timeout=5)
