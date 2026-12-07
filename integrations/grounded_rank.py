"""Apply the champion's balanced-family tournament to grounded proof results."""

from copy import deepcopy


def validate_grounded_model(model):
    """Reject features or overlapping premises this policy cannot prove."""
    point_supported = {"topic", "subcategory", "format", "recent_affinity", "long_affinity"}
    pair_supported = {"pair_same_topic", "pair_same_subcategory", "pair_recent_affinity", "pair_long_affinity"}
    for name, allowed, overlapping in (
            ("point_rules", point_supported, {"topic", "recent_affinity", "long_affinity"}),
            ("pair_rules", pair_supported, {"pair_same_topic", "pair_recent_affinity", "pair_long_affinity"})):
        rules = model.get(name)
        if not isinstance(rules, list) or any(
                not isinstance(rule, dict) or not isinstance(rule.get("premises"), (list, tuple))
                or not rule["premises"]
                or any(not isinstance(premise, (list, tuple)) or len(premise) != 2
                       or premise[0] not in allowed for premise in rule["premises"])
                or sum(premise[0] in overlapping for premise in rule["premises"]) > 1
                for rule in rules):
            raise ValueError("artifact contains unsupported grounded features")


def score_grounded(engine, *, request, descriptor, model, max_steps=20000):
    """Score a supported v1 slate; unsupported rule features fail closed.

    This experimental API interprets max_derivations as native proof nodes,
    including input and merged nodes; Mindplex has not agreed that definition.
    """
    from .grounded_proofs import slate_proofs
    from .mindplex_facts import pair_workspace
    from .scoring_contract import validate_slate
    from time import monotonic

    started = monotonic()
    validate_grounded_model(model)
    needed = {predicate for name in ("point_rules", "pair_rules")
              for rule in model[name] for predicate, _ in rule["premises"]}
    validate_slate(request, descriptor)
    working = request
    if request["scoring_policy_version"] == "grounded-balanced-rank.v2":
        # The input digest treats these arrays as sets. Execute the same
        # canonical order so equivalent requests cannot reorder the tournament.
        working = deepcopy(request)
        working["candidate_post_ids"] = sorted(working["candidate_post_ids"], key=int)
        # Recency history has a contract-defined selected-post order. Legacy
        # history has no such constraint, so normalize it for replay too.
        fact_arrays = ["user_facts", "candidate_content_facts"]
        if request["input_policy_version"] == "history-by-post-id.v1":
            fact_arrays.append("history_content_facts")
        for key in fact_arrays:
            working[key] = sorted(working[key], key=lambda fact: int(fact["id"]))
    statements, features = validate_slate(working, descriptor, needed_features=needed)
    candidates = working["candidate_post_ids"]
    statements = pair_workspace(candidates, statements, features, needed_features=needed)
    fact_ids = {fact["id"] for group in (request["user_facts"], request["candidate_content_facts"],
                                         request["history_content_facts"]) for fact in group}
    serialization_ms = int((monotonic() - started) * 1000)
    deadline = started + request["limits"]["execution_timeout_ms"] / 1000
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError("scoring deadline expired")
    native = slate_proofs(engine, statements=statements, candidate_ids=candidates, input_fact_ids=fact_ids,
                          model=model, max_queries=20000, max_steps=max_steps,
                          max_proof_nodes=request["limits"]["max_derivations"],
                          timeout_sec=remaining)
    rows = rank_grounded(candidates, model, native["point"], native["pair"])
    if monotonic() >= deadline:
        raise TimeoutError("scoring deadline expired")
    return {"rows": rows, "search": native["search"], "serialization_ms": serialization_ms}


def rank_grounded(candidate_ids, model, point_proofs, pair_proofs):
    """Rank a complete slate with the native STVs and original proof records.

    Point tie-breaking uses the returned STVs, so uncertain input facts are not
    silently replaced with the model's certain-premise rule strengths. This
    is a new point policy; it has not been benchmarked as the frozen champion.
    """
    from ..app.server import Lab

    if (not candidate_ids or len(candidate_ids) != len(set(candidate_ids))
            or set(point_proofs) != set(candidate_ids)):
        raise ValueError("incomplete grounded point slate")
    point_rules = {rule["id"]: rule for rule in model["point_rules"]}
    pair_rules = {rule["variant_id"]: rule for rule in model["pair_rules"]}
    prior = float(model.get("click_base_rate", 0.5))
    if not 0 <= prior <= 1:
        raise ValueError("invalid base rate")
    rows = []
    for candidate in candidate_ids:
        proofs = point_proofs[candidate]
        selected = {}
        for proof in proofs:
            rule = point_rules.get(proof["rule_id"])
            if rule is None:
                raise ValueError("unknown point rule")
            score = prior + proof["confidence"] * (proof["strength"] - prior)
            if proof["rule_id"] not in selected or abs(score - prior) > abs(selected[proof["rule_id"]][0] - prior):
                selected[proof["rule_id"]] = (score, proof, rule)
        evidence = list(selected.values())
        weights = [max(1, int(rule.get("specificity", len(rule.get("premises", [])))))
                   for _, _, rule in evidence]
        score = (sum(item[0] * weight for item, weight in zip(evidence, weights)) / sum(weights)
                 if weights else prior)
        best = max((item[1] for item in evidence),
                   key=lambda proof: prior + proof["confidence"] * (proof["strength"] - prior),
                   default=None)
        rows.append({"article": {"id": candidate}, "score": score,
                     "stv": {"strength": best["strength"] if best else prior,
                             "confidence": best["confidence"] if best else 0.0},
                     "tie_break": {"topic_prior": 0.0, "format_prior": 0.0, "subcategory_prior": 0.0},
                     "grounded_point_proofs": proofs})
    rows.sort(key=lambda row: (-row["score"], -row["stv"]["strength"],
                               -row["stv"]["confidence"], row["article"]["id"]))
    if len(rows) < 2 or not pair_rules:
        for row in rows:
            row["ranking_score"] = row["score"]
        return rows
    positions = {row["article"]["id"]: index for index, row in enumerate(rows)}
    expected = {(left, right) for left in candidate_ids for right in candidate_ids if left != right}
    if set(pair_proofs) != expected:
        raise ValueError("incomplete grounded pair slate")
    lab = object.__new__(Lab)
    lab.config = {"max_proof_cache_entries": max(1, len(expected) * 2)}
    lab.pair_rules = list(pair_rules.values())
    lab.version = 1
    lab._pair_margin_cache = {}
    lab._pair_proof_origins = {}
    proof_map = {}
    for case, proofs in pair_proofs.items():
        proof_map[case] = []
        for proof in proofs:
            rule = pair_rules.get(proof["rule_id"])
            if rule is None:
                raise ValueError("unknown pair rule")
            raw = proof["proof"]
            origin_key = (lab.version, case, raw)
            dependency = rule["dependency_id"]
            if origin_key in lab._pair_proof_origins and lab._pair_proof_origins[origin_key] != dependency:
                raise ValueError("ambiguous proof dependency")
            lab._pair_proof_origins[origin_key] = dependency
            proof_map[case].append(raw)
    comparisons = [(positions[left], positions[right], (left, right), (right, left))
                   for index, left in enumerate(candidate_ids) for right in candidate_ids[index + 1:]]
    ranked = lab._pairwise_rank(rows, [], plan=(comparisons, ()), proof_map=proof_map)
    for row in ranked:
        post = row["article"]["id"]
        row["grounded_pair_proofs"] = [proof for case, proofs in pair_proofs.items()
                                       if post in case for proof in proofs]
    return ranked
