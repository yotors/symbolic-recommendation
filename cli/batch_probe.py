"""Compare sequential and shared-proof batches on identical frozen MIND slates."""
import argparse
import gzip
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("RECOMMENDATION_DISABLE_DEFAULT_LAB", "1")

from ..app.batch_scoring import ScoringJob, score_batch, score_batch_shared
from ..app.server import Lab
from .replica_scaling_probe import _digest
from .realtime_probe import ProcessTreeSampler, _latency_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--slate-size", type=int, default=40)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--compare-topology", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or min(args.jobs, args.batch_size, args.rounds) < 1 or not 2 <= args.slate_size <= 40:
        parser.error("invalid limits or output already exists")
    with gzip.open(args.data, "rt") as stream:
        data = json.load(stream)
    with args.model.open() as stream:
        model = json.load(stream)
    candidates, seen = [], set()
    for case in data["tests"]:
        if case["user"] in seen or len(case.get("candidates", [])) < args.slate_size:
            continue
        seen.add(case["user"])
        ids = case["candidates"][:args.slate_size]
        candidates.append(ScoringJob(str(len(candidates)), case["user"], tuple(ids),
                                     {key: case.get("candidate_context", {}).get(key, {}) for key in ids}))
    random.Random(args.seed).shuffle(candidates)
    if len(candidates) < args.jobs + 1:
        raise ValueError("insufficient distinct users")
    warmup, jobs = candidates[0], candidates[1:args.jobs + 1]
    lab = Lab(data, serving_model=model, serving_only=True)
    report = {"scope": "Single local scorer, frozen MIND jobs; no HTTP, DB, mining or network",
              "data_sha256": _digest(args.data), "model_sha256": _digest(args.model),
              "jobs": args.jobs, "batch_size": args.batch_size, "slate_size": args.slate_size,
              "rounds": args.rounds, "seed": args.seed, "runs": []}
    try:
        score_batch(lab, [warmup])
        # Equalize loaded templates before either measured mode; each mode
        # starts with empty application proof-result caches below.
        warm = score_batch(lab, jobs)
        if any(row["error"] for row in warm):
            raise RuntimeError("warmup failed")
        expected = None
        topology = lab._pair_channel_topology
        def uncached_topology():
            lab._pair_topology_signature = None
            return topology()
        for run in range(args.rounds):
            modes = ([("uncached_topology", score_batch), ("sequential", score_batch)]
                     if args.compare_topology else
                     [("sequential", score_batch), ("shared", score_batch_shared)])
            if run % 2:
                modes.reverse()
            for mode, function in modes:
                lab._pair_channel_topology = uncached_topology if mode == "uncached_topology" else topology
                for name in ("_proof_cache", "_point_channel_proof_cache", "_pair_proof_cache",
                             "_pair_channel_proof_cache", "_pair_margin_cache"):
                    getattr(lab, name).clear()
                point, pair = lab._point_query_calls, lab._pair_query_calls
                sampler = ProcessTreeSampler(os.getpid(), 0.25)
                sampler.start()
                try:
                    start = time.perf_counter()
                    result = []
                    batch_times = []
                    for offset in range(0, len(jobs), args.batch_size):
                        tick = time.perf_counter()
                        result.extend(function(lab, jobs[offset:offset + args.batch_size]))
                        batch_times.append(time.perf_counter() - tick)
                    elapsed = time.perf_counter() - start
                finally:
                    resources = sampler.stop()["summary"]
                if any(row["error"] for row in result):
                    raise RuntimeError(f"scoring failed: {[r['error'] for r in result if r['error']]}")
                if expected is None:
                    expected = result
                elif result != expected:
                    for left, right in zip(expected, result):
                        if left != right:
                            raise RuntimeError(f"full output mismatch for job {left['job_id']}")
                row = {"round": run + 1, "mode": mode, "elapsed_seconds": elapsed,
                       "jobs_per_second": len(jobs) / elapsed,
                       "batch_latency_seconds": batch_times,
                       "batch_latency_ms": _latency_summary([t * 1000 for t in batch_times]),
                       "process_tree_resources": resources,
                       "point_queries": lab._point_query_calls - point,
                       "pair_queries": lab._pair_query_calls - pair,
                       "complete_rows_and_proofs_match": True}
                report["runs"].append(row)
                print(json.dumps(row), flush=True)
        report["complete"] = True
    finally:
        lab.close()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
