"""Bounded in-process full-slate scoring; orchestration and persistence are separate."""
from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class ScoringJob:
    job_id: str
    user_id: str
    candidates: tuple[str, ...]
    contexts: Mapping[str, dict] = field(default_factory=dict)


def _validate_batch(jobs, max_jobs, max_candidates):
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


def score_batch(lab, jobs: list[ScoringJob], *, max_jobs: int = 100,
                max_candidates: int = 40) -> list[dict]:
    """Score each user's complete slate, reporting individual failures.

    Each job holds the lab's existing lock while it reads the model version and
    scores. A batch can therefore span rule promotions, but each result records
    the version it actually used. This is not a durable or distributed queue.
    """
    _validate_batch(jobs, max_jobs, max_candidates)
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


def score_batch_shared(lab, jobs: list[ScoringJob], *, max_jobs: int = 100,
                       max_candidates: int = 40) -> list[dict]:
    """Score a batch under one model snapshot with shared proof queries.

    Candidate and pair cases retain their ordinary provenance-aware identities.
    The lock protects the complete batch against concurrent state changes. If a
    shared inference fails, every pending job reports that failure.
    """
    _validate_batch(jobs, max_jobs, max_candidates)
    results = [None] * len(jobs)
    with lab.lock:
        version = lab.version
        timeout = lab._serving_reasoner_timeout()
        prepared = []
        for index, job in enumerate(jobs):
            try:
                if job.user_id not in lab.data["users"]:
                    raise ValueError("unknown user")
                count = len(job.candidates)
                if count * (count - 1) // 2 > int(lab.config["max_pair_comparisons"]):
                    raise ValueError("pairwise comparison budget exceeded")
                for aid in job.candidates:
                    lab.article(aid)
                for context in job.contexts.values():
                    lab._validate_declared_context(context)
                specs = lab._candidate_specs(job.user_id, job.candidates, dict(job.contexts))
                prepared.append((index, job, specs))
            except Exception as error:
                results[index] = {"job_id": job.job_id, "user_id": job.user_id,
                                  "model_version": None, "rows": None,
                                  "error": type(error).__name__}
        try:
            all_specs = [spec for _, _, specs in prepared for spec in specs]
            if all_specs:
                lab._ensure_candidate_specs(all_specs, timeout_sec=timeout)
                groups, _ = lab._proofs_for_specs(all_specs, timeout_sec=timeout)
                offset = 0
                planned = []
                for index, job, specs in prepared:
                    part = groups[offset:offset + len(specs)]
                    offset += len(specs)
                    rows = lab._rank(specs, part, 0, apply_pairwise=False,
                                     reasoner_timeout_sec=timeout)
                    plan = (lab._pairwise_plan(rows, specs)
                            if lab.pair_rules and len(rows) >= 2 else None)
                    planned.append((index, job, specs, rows, plan))
                pair_specs = [spec for _, _, _, _, plan in planned if plan
                              for spec in plan[1]]
                proof_map = None
                if pair_specs:
                    lab._ensure_pair_specs(pair_specs, timeout_sec=timeout)
                    proof_map, _ = lab._proofs_for_pair_specs(pair_specs, timeout_sec=timeout)
                for index, job, specs, rows, plan in planned:
                    ranked = lab._pairwise_rank(rows, specs, plan=plan, proof_map=proof_map,
                                                reasoner_timeout_sec=timeout)
                    returned = [row["article"]["id"] for row in ranked]
                    if len(returned) != len(job.candidates) or set(returned) != set(job.candidates):
                        raise RuntimeError("scorer returned an incomplete slate")
                    results[index] = {"job_id": job.job_id, "user_id": job.user_id,
                                      "model_version": version, "rows": ranked, "error": None}
        except Exception as error:
            for index, job, _ in prepared:
                if results[index] is None:
                    results[index] = {"job_id": job.job_id, "user_id": job.user_id,
                                      "model_version": None, "rows": None,
                                      "error": type(error).__name__}
    return results
