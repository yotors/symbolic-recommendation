"""Compare isolated frozen-model scorer replicas on identical local slates.

This measures full in-process PeTTaChainer scoring via multiprocessing IPC;
it does not include HTTP, external databases, mining, or AWS deployment.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import platform
import queue
import random
import time
from pathlib import Path

os.environ.setdefault("RECOMMENDATION_DISABLE_DEFAULT_LAB", "1")

from .realtime_probe import ProcessTreeSampler, _latency_summary


def _digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _worker(data_path, model_path, warmup, tasks, replies, fresh_proofs):
    from ..app.server import Lab
    lab = None
    try:
        with gzip.open(data_path, "rt") as stream:
            data = json.load(stream)
        with open(model_path, encoding="utf-8") as stream:
            model = json.load(stream)
        lab = Lab(data, serving_model=model, serving_only=True)
        rows = lab.score(warmup["user"], warmup["candidates"], warmup["contexts"],
                         limit=0, cache_result=False)
        if len(rows) != len(warmup["candidates"]):
            raise RuntimeError("incomplete warmup slate")
        replies.put({"type": "ready", "pid": os.getpid(), "version": lab.version,
                     "model": lab._serving_model_sha256})
        while True:
            task = tasks.get()
            if task is None:
                break
            index, submitted, job = task
            start = time.monotonic()
            try:
                if fresh_proofs:
                    # Force actual query_many calls; the reasoner's own loaded
                    # facts and internal runtime state remain warm.
                    for name in ("_proof_cache", "_point_channel_proof_cache",
                                 "_pair_proof_cache", "_pair_channel_proof_cache",
                                 "_pair_margin_cache"):
                        getattr(lab, name).clear()
                point_before, pair_before = lab._point_query_calls, lab._pair_query_calls
                rows = lab.score(job["user"], job["candidates"], job["contexts"],
                                 limit=0, cache_result=False)
                ids = [str(row["article"]["id"]) for row in rows]
                if len(ids) != len(job["candidates"]) or set(ids) != set(job["candidates"]):
                    raise RuntimeError("incomplete scored slate")
                signature = hashlib.sha256(json.dumps(
                    [(row["article"]["id"], row["ranking_score"]) for row in rows],
                    sort_keys=True, separators=(",", ":"), allow_nan=False,
                ).encode()).hexdigest()
                profile = lab._last_live_score_profile
                replies.put({"type": "result", "index": index, "pid": os.getpid(),
                             "submitted": submitted, "started": start,
                             "finished": time.monotonic(), "signature": signature,
                             "pairs": profile.get("pair_plan", {}).get("unordered_comparisons"),
                             "point_proof_queries": lab._point_query_calls - point_before,
                             "pair_proof_queries": lab._pair_query_calls - pair_before,
                             "version": lab.version, "error": None})
            except Exception as error:
                replies.put({"type": "result", "index": index, "pid": os.getpid(),
                             "submitted": submitted, "started": start,
                             "finished": time.monotonic(), "error": repr(error)})
    except BaseException as error:
        replies.put({"type": "fatal", "pid": os.getpid(), "error": repr(error)})
    finally:
        if lab is not None:
            lab.close()


def _next(replies, workers, timeout):
    deadline = time.monotonic() + timeout
    while True:
        try:
            result = replies.get(timeout=min(1.0, max(0.01, deadline - time.monotonic())))
        except queue.Empty:
            if any(not worker.is_alive() for worker in workers):
                raise RuntimeError("a scorer process exited before completing its work")
            if time.monotonic() >= deadline:
                raise TimeoutError("scorer response timed out")
            continue
        if result["type"] == "fatal":
            raise RuntimeError(f"scorer initialization failed: {result['error']}")
        return result


def _level(count, jobs, warmup, data, model, *, inflight, rounds, timeout, fresh_proofs):
    context = mp.get_context("spawn")
    tasks, replies = context.Queue(), context.Queue()
    sampler = ProcessTreeSampler(os.getpid(), 0.25)
    workers = [context.Process(target=_worker, args=(str(data), str(model), warmup, tasks, replies, fresh_proofs))
               for _ in range(count)]
    sampler.start()
    work_sampler = None
    started = time.monotonic()
    try:
        for worker in workers:
            worker.start()
        ready = [_next(replies, workers, timeout) for _ in workers]
        if any(row["type"] != "ready" for row in ready):
            raise RuntimeError("unexpected worker startup response")
        if len({(row["version"], row["model"]) for row in ready}) != 1:
            raise RuntimeError("replicas did not load the same model version")
        startup = time.monotonic() - started
        startup_resources = sampler.stop()["summary"]
        work_sampler = ProcessTreeSampler(os.getpid(), 0.25)
        work_sampler.start()
        samples, summaries = [], []
        for r in range(rounds):
            batch = jobs[r * (len(jobs) // rounds):(r + 1) * (len(jobs) // rounds)]
            base = r * len(batch)
            submitted = completed = 0
            tick = time.monotonic()
            while completed < len(batch):
                while submitted < len(batch) and submitted - completed < inflight:
                    tasks.put((base + submitted, time.monotonic(), batch[submitted]))
                    submitted += 1
                result = _next(replies, workers, timeout)
                if result["type"] != "result":
                    raise RuntimeError("unexpected scorer response")
                result["received"] = time.monotonic()
                result["round"] = r + 1
                samples.append(result)
                completed += 1
            elapsed = time.monotonic() - tick
            group = [sample for sample in samples if sample["round"] == r + 1]
            success = [sample for sample in group if sample["error"] is None]
            summaries.append({"round": r + 1, "jobs": len(group), "success": len(success),
                              "elapsed_seconds": round(elapsed, 4),
                              "jobs_per_second": round(len(success) / elapsed, 4),
                              "end_to_end_ms": _latency_summary([(s["received"]-s["submitted"])*1000 for s in success]),
                              "service_ms": _latency_summary([(s["finished"]-s["started"])*1000 for s in success])})
            print(json.dumps({"replicas": count, **summaries[-1]}), flush=True)
        resources = work_sampler.stop()["summary"]
        return {"replicas": count, "startup_seconds_including_warmup": round(startup, 3),
                "version": ready[0]["version"], "model": ready[0]["model"],
                "startup_resources": startup_resources, "rounds": summaries,
                "process_tree_resources": resources,
                "jobs": sorted(samples, key=lambda item: item["index"])}
    finally:
        if sampler._thread and sampler._thread.is_alive():
            sampler.stop()
        if work_sampler is not None and work_sampler._thread and work_sampler._thread.is_alive():
            work_sampler.stop()
        for worker in workers:
            if worker.is_alive(): tasks.put(None)
        for worker in workers:
            worker.join(timeout=15)
            if worker.is_alive(): worker.terminate(); worker.join(timeout=5)
        tasks.close(); replies.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicas", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--jobs", type=int, default=120)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--inflight", type=int, default=16)
    parser.add_argument("--slate-size", type=int, default=40)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--fresh-proofs", action="store_true",
                        help="re-query proof channels for every job; reasoner facts remain loaded")
    args = parser.parse_args()
    if (args.output.exists() or not args.replicas or len(set(args.replicas)) != len(args.replicas)
            or min(args.replicas) < 1 or args.jobs < 2 or args.rounds < 1
            or args.jobs % args.rounds or args.inflight < 1 or not 2 <= args.slate_size <= 40):
        parser.error("invalid limits or output already exists")
    with gzip.open(args.data, "rt") as stream:
        data = json.load(stream)
    cases, users = [], set()
    for case in data["tests"]:
        if case["user"] in users or len(case.get("candidates", [])) < args.slate_size:
            continue
        users.add(case["user"])
        candidates = case["candidates"][:args.slate_size]
        cases.append({"user": case["user"], "candidates": candidates,
                      "contexts": {key: case.get("candidate_context", {}).get(key, {}) for key in candidates}})
    if len(cases) < args.jobs + 1:
        raise ValueError("not enough distinct users with complete slates")
    random.Random(args.seed).shuffle(cases)
    warmup, jobs = cases[0], cases[1:args.jobs + 1]
    del data, cases
    gc.collect()
    report = {"schema": "replica-scaling-v1", "scope": "Local MIND full-slate PeTTaChainer scoring via IPC; no HTTP, Mindplex database, mining, persistence, or AWS.",
              "host": {"platform": platform.platform(), "logical_cpus": os.cpu_count(),
                       "affinity_cpus": len(os.sched_getaffinity(0)),
                       "thread_limits": {name: os.environ.get(name) for name in
                                         ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}},
              "dataset_sha256": _digest(args.data), "model_file_sha256": _digest(args.model),
              "jobs": args.jobs, "rounds": args.rounds, "inflight": args.inflight,
              "slate_size": args.slate_size, "seed": args.seed,
              "fresh_proofs": args.fresh_proofs, "replicas": []}
    reference = None
    try:
        for count in args.replicas:
            print(json.dumps({"starting_replicas": count}), flush=True)
            result = _level(count, jobs, warmup, args.data, args.model,
                            inflight=args.inflight, rounds=args.rounds, timeout=args.timeout,
                            fresh_proofs=args.fresh_proofs)
            signatures = [row.get("signature") for row in result["jobs"]]
            result["ranking_mismatches_vs_first"] = 0 if reference is None else sum(a != b for a, b in zip(reference, signatures))
            if reference is None: reference = signatures
            report["replicas"].append(result)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            if any(row["error"] for row in result["jobs"]):
                raise RuntimeError("one or more scoring jobs failed")
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
