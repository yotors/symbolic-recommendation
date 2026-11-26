"""Evaluate a sparse comparison graph on the same MIND slates as the champion."""
import argparse
import gzip
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("RECOMMENDATION_DISABLE_DEFAULT_LAB", "1")
from ..app.server import Lab
from .replica_scaling_probe import _digest


def auc(lab, rows, relevant):
    positive = [r for r in rows if r["article"]["id"] in relevant]
    negative = [r for r in rows if r["article"]["id"] not in relevant]
    if not positive or not negative:
        return None
    return sum((lab._ranking_signature(p) > lab._ranking_signature(n))
               + .5 * (lab._ranking_signature(p) == lab._ranking_signature(n))
               for p in positive for n in negative) / (len(positive) * len(negative))


def sparse(lab, case, ids, radius):
    user = case["user"]
    contexts = {k: case.get("candidate_context", {}).get(k, {}) for k in ids}
    rows = lab.score(user, ids, contexts, limit=0, apply_pairwise=False, cache_result=False)
    specs = lab._candidate_specs(user, ids, contexts)
    raw = {aid: (lab.article(aid), attrs) for aid, _, _, attrs in specs}
    n = len(rows)
    indices = sorted({tuple(sorted((i, (i + d) % n)))
                      for i in range(n) for d in range(1, radius + 1)})
    comparisons, pair_specs, cache = [], [], {}
    for left, right in indices:
        a = rows[left]["article"]["id"]
        b = rows[right]["article"]["id"]
        forward, reverse, _ = lab._oriented_pair_specs(raw[a], raw[b], cache)
        comparisons.append((left, right, forward[0], reverse[0]))
        pair_specs.extend((forward, reverse))
    return lab._pairwise_rank(rows, specs, plan=(comparisons, pair_specs)), len(comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=48)
    parser.add_argument("--slate-size", type=int, default=40)
    parser.add_argument("--radius", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.output.exists() or args.jobs < 1 or not 2 <= args.slate_size <= 40 or not 1 <= args.radius < args.slate_size // 2:
        parser.error("invalid limits or output already exists")
    with gzip.open(args.data, "rt") as stream: data = json.load(stream)
    with args.model.open() as stream: model = json.load(stream)
    cases, seen = [], set()
    for case in data["tests"]:
        ids = case.get("candidates", [])[:args.slate_size]
        relevant = set(case.get("relevant", ())) & set(ids)
        if case["user"] in seen or len(ids) != args.slate_size or not 0 < len(relevant) < len(ids):
            continue
        seen.add(case["user"]); cases.append(case)
    random.Random(args.seed).shuffle(cases)
    if len(cases) < args.jobs:
        raise ValueError("not enough complete labelled slates")
    lab = Lab(data, serving_model=model, serving_only=True)
    output = {"scope": "Exploratory MIND subset, first 40 logged candidates, sparse graph changes ranking",
              "data_sha256": _digest(args.data), "model_sha256": _digest(args.model),
              "jobs": args.jobs, "slate_size": args.slate_size, "radius": args.radius,
              "seed": args.seed, "cases": []}
    try:
        # Interleave and alternate execution order; both paths use the same warmed process.
        for i, case in enumerate(cases[:args.jobs]):
            ids = case["candidates"][:args.slate_size]
            contexts = {k: case.get("candidate_context", {}).get(k, {}) for k in ids}
            relevant = set(case["relevant"]) & set(ids)
            timings, rankings = {}, {}
            for mode in (["full", "sparse"] if i % 2 == 0 else ["sparse", "full"]):
                started = time.perf_counter()
                if mode == "full":
                    rankings[mode] = lab.score(case["user"], ids, contexts, limit=0, cache_result=False)
                else:
                    rankings[mode], pairs = sparse(lab, case, ids, args.radius)
                timings[mode] = time.perf_counter() - started
            row = {"full_auc": auc(lab, rankings["full"], relevant),
                   "sparse_auc": auc(lab, rankings["sparse"], relevant),
                   "full_seconds": timings["full"], "sparse_seconds": timings["sparse"],
                   "full_pairs": len(ids)*(len(ids)-1)//2, "sparse_pairs": pairs}
            output["cases"].append(row)
            if (i + 1) % 10 == 0: print(json.dumps({"completed": i + 1}), flush=True)
        output["complete"] = True
    finally:
        lab.close()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__": main()
