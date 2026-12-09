"""Recover only recorded Linux process groups proven absent in this PID namespace."""
import os
from pathlib import Path

from .publication_jobs import JobLeaseLost


def local_process_scope():
    try:
        boot = Path('/proc/sys/kernel/random/boot_id').read_text(encoding='ascii').strip()
        namespace = os.readlink('/proc/self/ns/pid')
    except OSError:
        return None
    return f'{boot}:{namespace}' if boot and namespace else None


def recover_local(jobs, *, owner):
    scope = local_process_scope()
    if scope is None:
        return 0
    recovered = 0
    for kind, job_id, attempt, group in jobs.recoverable_workers(owner=owner,process_scope=scope):
        try:
            os.killpg(group, 0)
        except ProcessLookupError:
            try:
                jobs.retire(owner=owner,kind=kind,job_id=job_id,attempt=str(attempt))
                recovered += 1
            except JobLeaseLost:
                pass
        except OSError:
            # Cannot prove the old group is gone: leave capacity quarantined.
            pass
    return recovered
