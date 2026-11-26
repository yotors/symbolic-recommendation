"""Bounded in-process full-slate scoring; orchestration and persistence are separate."""
from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class ScoringJob:
    job_id: str
    user_id: str
    candidates: tuple[str, ...]
    contexts: Mapping[str, dict] = field(default_factory=dict)


def score_batch(lab, jobs: list[ScoringJob], *, max_jobs: int = 100,
                max_candidates: int = 40) -> list[dict]:
    """Score each user's complete slate, reporting individual failures.

    Each job holds the lab's existing lock while it reads the model version and
    scores. A batch can therefore span rule promotions, but each result records
    the version it actually used. This is not a durable or distributed queue.
    """
    if type(max_jobs) is not int or max_jobs < 1 or type(max_candidates) is not int or max_candidates < 1:
        raise ValueError("batch limits must be positive integers")
    if not isinstance(jobs, list) or not jobs or len(jobs) > max_jobs:
        raise ValueError("job batch is empty or exceeds its limit")
    ids = set()
    for job in jobs:
        if not isinstance(job, ScoringJob) or not isinstance(job.job_id, str) or not job.job_id:
            raise ValueError("invalid job identity")
        if job.job_id in ids:
            raise ValueError("duplicate job identity")
        ids.add(job.job_id)
        if (not isinstance(job.user_id, str) or not job.user_id
                or not isinstance(job.candidates, tuple) or not 1 <= len(job.candidates) <= max_candidates
                or any(not isinstance(item, str) or not item for item in job.candidates)
                or len(set(job.candidates)) != len(job.candidates)):
            raise ValueError("invalid user or candidate slate")
        if (not isinstance(job.contexts, Mapping) or set(job.contexts) - set(job.candidates)
                or any(not isinstance(context, dict) for context in job.contexts.values())):
            raise ValueError("invalid candidate contexts")
    results = []
    for job in jobs:
        try:
            with lab.lock:
                version = lab.version
                rows = lab.score(job.user_id, candidates=job.candidates,
                                 contexts=dict(job.contexts), limit=0, cache_result=False)
                returned = [row["article"]["id"] for row in rows]
                if len(returned) != len(job.candidates) or set(returned) != set(job.candidates):
                    raise RuntimeError("scorer returned an incomplete slate")
            results.append({"job_id": job.job_id, "user_id": job.user_id,
                            "model_version": version, "rows": rows, "error": None})
        except Exception as error:
            results.append({"job_id": job.job_id, "user_id": job.user_id,
                            "model_version": None, "rows": None, "error": type(error).__name__})
    return results
