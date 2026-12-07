"""Convert grounded slate results to the Mindplex v1 response."""

import time
import math
import rfc8785

from .grounded_rank import score_grounded

POLICY = "grounded-balanced-rank.v2"
SUPPORTED_POLICIES = {"grounded-balanced-rank.v1", POLICY}
SERIALIZER = "mindplex-serializer.v1"


def validate_response(request, response, *, descriptor):
    """Verify a complete result before it can be stored in a receipt."""
    if len(rfc8785.dumps(response)) > 2 * 1024 * 1024:
        raise ValueError("scoring response exceeds limit")
    echo = ("contract_version", "score_run_id", "user_id", "input_snapshot_id", "input_hash",
            "rule_library", "serializer_version", "scoring_policy_version", "input_policy_version")
    if (not isinstance(response, dict) or response.keys() != set(echo) | {"status", "engine", "truncated", "results", "diagnostics"}
            or any(response[key] != request[key] for key in echo)
            or response["status"] != "complete" or response["engine"] != "native" or response["truncated"] is not False):
        raise ValueError("invalid scoring response envelope")
    candidates = request["candidate_post_ids"]
    results = response["results"]
    if not isinstance(results, list) or len(results) != len(candidates):
        raise ValueError("incomplete scoring response")
    input_ids = {fact["id"] for key in ("user_facts", "candidate_content_facts", "history_content_facts")
                 for fact in request[key]}
    valid_rules = set(descriptor["rule_ids"])
    for rank, result in enumerate(results, 1):
        fields = {"post_id", "status", "score", "rank", "truth", "inference_stv", "fired_rule_ids", "proofs", "proof_count", "explanations_truncated"}
        if (not isinstance(result, dict) or result.keys() != fields or type(result["rank"]) is not int or result["rank"] != rank
                or type(result["score"]) not in (int, float) or not math.isfinite(result["score"])
                or not 0 <= result["score"] <= 1 or result["post_id"] not in candidates
                or (rank > 1 and results[rank - 2]["score"] < result["score"])):
            raise ValueError("invalid candidate result")
        if result["truth"] is None:
            raise ValueError("missing result truth value")
        for value in (result["truth"], result["inference_stv"]):
            if value is not None and (not isinstance(value, dict) or value.keys() != {"strength", "confidence"}
                    or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in value.values())):
                raise ValueError("invalid result truth value")
        fired, proofs = result["fired_rule_ids"], result["proofs"]
        if (not isinstance(fired, list) or len(fired) != len(set(fired)) or not set(fired) <= valid_rules
                or not isinstance(proofs, list) or len(proofs) > 20 or type(result["proof_count"]) is not int
                or result["proof_count"] < len(proofs)
                or result["explanations_truncated"] is not (result["proof_count"] > len(proofs))):
            raise ValueError("invalid explanation summary")
        for proof in proofs:
            if (not isinstance(proof, dict) or proof.keys() != {"rule_ids", "fact_ids"}
                    or not isinstance(proof["rule_ids"], list) or not isinstance(proof["fact_ids"], list)
                    or not proof["rule_ids"] or not proof["fact_ids"] or len(proof["fact_ids"]) > 200
                    or not set(proof["rule_ids"]) <= set(fired) or not set(proof["fact_ids"]) <= input_ids):
                raise ValueError("invalid proof reference")
        if result["status"] == "proved":
            if not proofs or result["inference_stv"] is None or not result["proof_count"]:
                raise ValueError("proved result has no proof")
            if not result["explanations_truncated"] and set(fired) != {item for proof in proofs for item in proof["rule_ids"]}:
                raise ValueError("missing rule provenance")
        elif result["status"] != "no_proof" or fired or proofs or result["proof_count"] or result["inference_stv"] is not None:
            raise ValueError("invalid no-proof result")
    if {result["post_id"] for result in results} != set(candidates):
        raise ValueError("candidate results differ from slate")
    diagnostics = response["diagnostics"]
    keys = {"input_fact_count", "serialized_statement_count", "candidates_scored", "derivations", "queue_ms", "serialization_ms", "reasoning_ms", "total_ms"}
    if (not isinstance(diagnostics, dict) or diagnostics.keys() != keys
            or any(type(value) is not int or value < 0 or value > 2**53 - 1 for value in diagnostics.values())
            or diagnostics["input_fact_count"] != len(input_ids)
            or diagnostics["serialized_statement_count"] != len(input_ids)
            or diagnostics["candidates_scored"] != len(candidates)
            or diagnostics["derivations"] > request["limits"]["max_derivations"]
            or diagnostics["serialization_ms"] + diagnostics["reasoning_ms"] > diagnostics["total_ms"]):
        raise ValueError("invalid scoring diagnostics")


def score_response(request, *, descriptor, model):
    """Run a supported policy in a fresh worker and emit proof references."""
    from ..app.server import IsolatedPeTTaChainer
    if request["scoring_policy_version"] not in SUPPORTED_POLICIES or request["serializer_version"] != SERIALIZER:
        raise ValueError("unsupported scoring policy or serializer")
    started = time.monotonic()
    engine = IsolatedPeTTaChainer()
    try:
        scored = score_grounded(engine, request=request, descriptor=descriptor, model=model)
    finally:
        engine.close()
    fact_ids = {fact["id"] for group in (request["user_facts"], request["candidate_content_facts"],
                                         request["history_content_facts"]) for fact in group}
    rule_ids = set(descriptor["rule_ids"])
    results = []
    for index, row in enumerate(scored["rows"], 1):
        proofs = row["grounded_point_proofs"] + row.get("grounded_pair_proofs", [])
        if any(proof["rule_id"] not in rule_ids or not proof["fact_ids"]
               or len(proof["fact_ids"]) > 200 or not set(proof["fact_ids"]) <= fact_ids for proof in proofs):
            raise RuntimeError("unresolvable proof provenance")
        best = max(proofs, key=lambda proof: proof["confidence"], default=None)
        results.append({"post_id": row["article"]["id"], "status": "proved" if proofs else "no_proof",
                        "score": row["ranking_score"], "rank": index, "truth": row["stv"],
                        "inference_stv": ({"strength": best["strength"], "confidence": best["confidence"]}
                                          if best else None),
                        "fired_rule_ids": sorted({proof["rule_id"] for proof in proofs}),
                        "proofs": [{"rule_ids": [proof["rule_id"]], "fact_ids": proof["fact_ids"]}
                                   for proof in proofs[:20]],
                        "proof_count": len(proofs), "explanations_truncated": len(proofs) > 20})
    duration = int((time.monotonic() - started) * 1000)
    return {**{key: request[key] for key in ("contract_version", "score_run_id", "user_id", "input_snapshot_id",
                                             "input_hash", "rule_library", "serializer_version",
                                             "scoring_policy_version", "input_policy_version")},
            "status": "complete", "engine": "native", "truncated": False, "results": results,
            "diagnostics": {"input_fact_count": len(fact_ids), "serialized_statement_count": len(fact_ids),
                            "candidates_scored": len(results),
                            "derivations": scored["search"]["allocated_proof_ids"],
                            "queue_ms": 0, "serialization_ms": scored["serialization_ms"],
                            "reasoning_ms": scored["search"]["reasoning_ms"], "total_ms": duration}}
