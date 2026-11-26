"""Sustained bounded scorer stress test, with host-memory safeguards.

Uses preloaded MIND snapshots and local process IPC. This is not an HTTP, AWS,
Mindplex database, durable queue, or mining-capacity benchmark.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import random
import signal
import time

from .replica_scaling_probe import _digest, _worker
from .realtime_probe import ProcessTreeSampler, _latency_summary, _process_tree


def _available_mib():
    with open("/proc/meminfo", encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024
    raise RuntimeError("MemAvailable is unavailable; cannot enforce the memory guard")


def _swap_used_mib():
    values = {}
    with open("/proc/meminfo", encoding="utf-8") as stream:
        for line in stream:
            if line.startswith(("SwapTotal:", "SwapFree:")):
                key, value = line.split(":", 1)
                values[key] = int(value.split()[0]) / 1024
    if set(values) != {"SwapTotal", "SwapFree"}:
        raise RuntimeError("swap statistics are unavailable; cannot enforce the memory guard")
    return values["SwapTotal"] - values["SwapFree"]


def _guard(min_available_mib, max_tree_rss_mib, *, initial_swap_mib=None,
           max_swap_growth_mib=None):
    available = _available_mib()
    rss = sum(p.rss_kib for p in _process_tree(os.getpid())) / 1024
    swap = _swap_used_mib() if initial_swap_mib is not None else 0
    if (available < min_available_mib or rss > max_tree_rss_mib
            or (initial_swap_mib is not None and swap - initial_swap_mib > max_swap_growth_mib)):
        raise RuntimeError(f"memory guard stopped the run: available={available:.0f} MiB, "
                           f"tree RSS={rss:.0f} MiB, swap growth={max(0, swap-(initial_swap_mib or 0)):.0f} MiB")


def _receive(replies, workers, timeout, guard):
    deadline = time.monotonic() + timeout
    while True:
        guard()
        try:
            result = replies.get(timeout=min(0.5, max(0.01, deadline - time.monotonic())))
        except queue.Empty:
            if any(not worker.is_alive() for worker in workers):
                raise RuntimeError("scorer replica exited unexpectedly")
            if time.monotonic() >= deadline:
                raise TimeoutError("scorer response timed out")
            continue
        if result.get("type") == "fatal":
            raise RuntimeError(f"scorer failed: {result.get('error')}")
        return result


def _terminate_tree(worker):
    if not worker.pid:
        return
    descendants = _process_tree(worker.pid)
    for process in reversed(descendants):
        try:
            os.kill(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    worker.join(timeout=5)
    if worker.is_alive():
        worker.kill()
        worker.join(timeout=5)


def _exercise(jobs, tasks, replies, workers, concurrency, duration, timeout, guard, reference):
    sample = ProcessTreeSampler(os.getpid(), 0.5)
    sample.start()
    seen = {}
    observations = []
    started = time.monotonic()
    deadline = started + duration
    submitted = completed = 0
    try:
        while time.monotonic() < deadline or completed < submitted:
            guard()
            while time.monotonic() < deadline and submitted - completed < concurrency:
                tasks.put((submitted, time.monotonic(), jobs[submitted % len(jobs)]))
                submitted += 1
            if completed == submitted:
                break
            result = _receive(replies, workers, timeout, guard)
            if result.get("type") != "result" or result.get("error"):
                raise RuntimeError(f"scoring failed: {result.get('error', result.get('type'))}")
            result["received"] = time.monotonic()
            case_index = result["index"] % len(jobs)
            previous = seen.setdefault(case_index, result["signature"])
            if previous != result["signature"]:
                raise RuntimeError("ranking changed for the same input within a stress run")
            if case_index in reference and reference[case_index] != result["signature"]:
                raise RuntimeError("replicas produced inconsistent rankings")
            reference[case_index] = result["signature"]
            observations.append(result)
            completed += 1
        elapsed = time.monotonic() - started
        resources = sample.stop()["summary"]
        latencies = [(r["received"] - r["submitted"]) * 1000 for r in observations]
        services = [(r["finished"] - r["started"]) * 1000 for r in observations]
        return {"concurrency": concurrency, "submission_seconds": duration,
                "elapsed_seconds_including_drain": round(elapsed, 3),
                "completed_jobs": completed, "throughput_jobs_per_second": round(completed / elapsed, 3),
                "distinct_slates": len(seen), "failures": 0,
                "queue_and_ipc_latency": _latency_summary(latencies),
                "service_latency": _latency_summary(services),
                "point_proof_queries": sum(r["point_proof_queries"] for r in observations),
                "pair_proof_queries": sum(r["pair_proof_queries"] for r in observations),
                "pair_counts": sorted({r["pairs"] for r in observations}),
                "process_tree_resources": resources,
                "memory_available_mib_at_end": round(_available_mib(), 1)}
    finally:
        if sample._thread and sample._thread.is_alive():
            sample.stop()


def _run_level(count, jobs, warmup, args, reference):
    context = mp.get_context("spawn")
    tasks, replies = context.Queue(), context.Queue()
    workers = [context.Process(target=_worker, args=(str(args.data), str(args.model), warmup,
                                                      tasks, replies, args.fresh_proofs)) for _ in range(count)]
    last_guard = 0.0
    initial_swap = _swap_used_mib()
    def guard():
        nonlocal last_guard
        if time.monotonic() - last_guard >= 0.3:
            _guard(args.min_available_mib, args.max_tree_rss_mib,
                   initial_swap_mib=initial_swap, max_swap_growth_mib=args.max_swap_growth_mib)
            last_guard = time.monotonic()
    startup = time.monotonic()
    completed = False
    try:
        guard()
        ready = []
        for offset in range(0, len(workers), args.start_batch):
            group = workers[offset:offset + args.start_batch]
            for worker in group:
                guard()
                worker.start()
            started_workers = workers[:offset + len(group)]
            ready.extend(_receive(replies, started_workers, args.timeout, guard) for _ in group)
        if any(row.get("type") != "ready" for row in ready) or len({(row["version"], row["model"]) for row in ready}) != 1:
            raise RuntimeError("replicas did not load the same model")
        result = {"replicas": count, "startup_seconds": round(time.monotonic() - startup, 3),
                  "model": ready[0]["model"], "version": ready[0]["version"], "levels": []}
        for concurrency in args.concurrency:
            guard()
            level = _exercise(jobs, tasks, replies, workers, concurrency, args.duration, args.timeout, guard, reference)
            result["levels"].append(level)
            print(json.dumps({"replicas": count, **level}), flush=True)
        completed = True
        return result
    finally:
        if completed:
            for worker in workers: tasks.put(None)
            for worker in workers: worker.join(timeout=15)
        for worker in workers:
            if worker.is_alive(): _terminate_tree(worker)
        if not completed:
            tasks.cancel_join_thread()
        tasks.close(); replies.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicas", type=int, nargs="+", default=[1, 2, 4, 6, 8])
    parser.add_argument("--concurrency", type=int, nargs="+", default=[32])
    parser.add_argument("--duration", type=float, default=20)
    parser.add_argument("--cases", type=int, default=120)
    parser.add_argument("--slate-size", type=int, default=40)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--min-available-mib", type=int, default=4096)
    parser.add_argument("--max-tree-rss-mib", type=int, default=12288)
    parser.add_argument("--max-swap-growth-mib", type=int, default=256)
    parser.add_argument("--start-batch", type=int, default=2,
                        help="maximum replicas initialized simultaneously")
    parser.add_argument("--fresh-proofs", action="store_true")
    args = parser.parse_args()
    if (args.output.exists() or not args.replicas or not args.concurrency
            or min(args.replicas + args.concurrency) < 1 or args.duration <= 0
            or args.cases < 1 or not 2 <= args.slate_size <= 40 or args.timeout <= 0
            or min(args.min_available_mib, args.max_tree_rss_mib, args.max_swap_growth_mib, args.start_batch) < 1):
        parser.error("invalid limits or output already exists")
    with gzip.open(args.data, "rt") as stream: data = json.load(stream)
    cases, users = [], set()
    for case in data["tests"]:
        if case["user"] in users or len(case.get("candidates", [])) < args.slate_size: continue
        users.add(case["user"])
        candidates = case["candidates"][:args.slate_size]
        cases.append({"user": case["user"], "candidates": candidates,
                      "contexts": {key: case.get("candidate_context", {}).get(key, {}) for key in candidates}})
    if len(cases) < args.cases + 1: raise ValueError("not enough distinct complete slates")
    random.Random(args.seed).shuffle(cases)
    warmup, jobs = cases[0], cases[1:args.cases+1]
    del data, cases
    gc.collect()
    report = {"schema": "scorer-stress-v1", "scope": "Local frozen-model scoring via IPC; no HTTP, Mindplex database, persistence, mining, or AWS.",
              "dataset_sha256": _digest(args.data), "model_sha256": _digest(args.model),
              "slate_size": args.slate_size, "unique_slates": len(jobs), "seed": args.seed,
              "fresh_proofs": args.fresh_proofs, "min_available_mib": args.min_available_mib,
              "max_tree_rss_mib": args.max_tree_rss_mib, "max_swap_growth_mib": args.max_swap_growth_mib,
              "start_batch": args.start_batch, "replicas": [], "complete": False}
    reference = {}
    try:
        for count in args.replicas:
            print(json.dumps({"starting_replicas": count, "memory_available_mib": round(_available_mib())}), flush=True)
            result = _run_level(count, jobs, warmup, args, reference)
            report["replicas"].append(result)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
        report["complete"] = True
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
