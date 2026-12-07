"""Query grounded point-rule evidence without the certain-premise cache."""

import json
import re

from ..mining.rule_parser import STV_RE, proof_tv


class ProofSearchExhausted(RuntimeError):
    def __init__(self, status):
        self.status = status
        super().__init__("proof search exhausted its expansion budget")


def _valid_id(value):
    return (isinstance(value, str) and re.fullmatch(r"[1-9][0-9]{0,18}", value)
            and int(value) <= 9223372036854775807)


def _query(engine, *, statements, sources, roots, result, input_fact_ids,
           max_steps, max_queries, timeout_sec):
    if len(roots) > max_queries:
        raise ValueError("proof query budget exceeded")
    engine.replace([*statements, *sources])
    if not roots:
        return {"proofs": result, "search": {"steps_used": 0, "pending_agenda": 0, "allocated_proof_ids": 0}}
    checked = engine.query_many_checked([root for _, _, root in roots], steps=max_steps, timeout_sec=timeout_sec)
    if checked["pending_agenda"]:
        raise ProofSearchExhausted({key: value for key, value in checked.items() if key != "results"})
    groups = checked["results"]
    if len(groups) != len(roots):
        raise RuntimeError("incomplete proof results")
    for (case, rule_id, _), proofs in zip(roots, groups):
        for proof in proofs:
            references = sorted(set(re.findall(r"\binput_fact_([1-9][0-9]*)\b", proof)), key=int)
            if not references or not set(references) <= input_fact_ids:
                raise RuntimeError("proof has unresolved input fact provenance")
            if not STV_RE.findall(proof):
                raise RuntimeError("proof has no native truth value")
            strength, confidence = proof_tv(proof)
            if not 0 <= strength <= 1 or not 0 <= confidence <= 1:
                raise RuntimeError("proof has invalid native truth value")
            result[case].append({"rule_id": rule_id, "fact_ids": references,
                                 "strength": strength, "confidence": confidence, "proof": proof})
    return {"proofs": result, "search": {key: value for key, value in checked.items() if key != "results"}}


def point_proofs(engine, *, statements, candidate_ids, input_fact_ids, model,
                 max_queries, timeout_sec, max_steps=20000):
    """Prove available point signals from named input facts in a fresh engine.

    An unfinished search raises instead of reporting no proof. History-derived
    and pair features must be grounded before a complete ranking is possible.
    """
    rules = model.get("point_rules")
    channels = model.get("compiled_point_channels")
    if (not isinstance(rules, list) or not isinstance(channels, list)
            or not isinstance(candidate_ids, list) or len(candidate_ids) > 50
            or any(not _valid_id(value) for value in candidate_ids)
            or len(candidate_ids) != len(set(candidate_ids)) or not isinstance(input_fact_ids, set)
            or any(not _valid_id(value) for value in input_fact_ids)
            or type(max_queries) is not int or not 0 <= max_queries <= 20000
            or type(max_steps) is not int or not 0 <= max_steps <= 20000):
        raise ValueError("invalid proof input")
    if len(candidate_ids) * len(rules) > max_queries:
        raise ValueError("proof query budget exceeded")
    roots = []
    for post_id in candidate_ids:
        for rule in rules:
            rule_id, channel = rule.get("id"), rule.get("point_proof_channel_id")
            if not all(isinstance(value, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value)
                       for value in (rule_id, channel)):
                raise ValueError("unsupported point rule")
            roots.append((post_id, rule_id,
                          f'(: $proof (PointSignal candidate_{post_id} '
                          f'{json.dumps(rule_id)} {json.dumps(channel)}) $tv)'))
    return _query(engine, statements=statements, sources=channels, roots=roots,
                  result={post_id: [] for post_id in candidate_ids}, input_fact_ids=input_fact_ids,
                  max_steps=max_steps, max_queries=max_queries, timeout_sec=timeout_sec)


def pair_proofs(engine, *, statements, candidate_ids, input_fact_ids, model,
                max_queries, timeout_sec, max_steps=20000):
    """Prove pair channels; unfinished native searches raise instead of abstaining."""
    rules, sources = model.get("pair_rules"), model.get("compiled_pair_rules")
    if (not isinstance(rules, list) or not isinstance(sources, list)
            or not isinstance(candidate_ids, list) or len(candidate_ids) > 50
            or any(not _valid_id(value) for value in candidate_ids)
            or len(candidate_ids) != len(set(candidate_ids)) or not isinstance(input_fact_ids, set)
            or any(not _valid_id(value) for value in input_fact_ids)
            or type(max_queries) is not int or not 0 <= max_queries <= 20000
            or type(max_steps) is not int or not 0 <= max_steps <= 20000):
        raise ValueError("invalid pair proof input")
    if len(candidate_ids) * (len(candidate_ids) - 1) * len(rules) > max_queries:
        raise ValueError("proof query budget exceeded")
    roots, result = [], {}
    for left in candidate_ids:
        for right in candidate_ids:
            if left == right:
                continue
            case = (left, right)
            result[case] = []
            for rule in rules:
                rule_id, dependency, channel = (rule.get("variant_id"), rule.get("dependency_id"),
                                                rule.get("proof_channel_id"))
                if not all(isinstance(value, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value)
                           for value in (rule_id, dependency, channel)):
                    raise ValueError("unsupported pair rule")
                roots.append((case, rule_id, f'(: $proof (PairSignal pair_{left}_{right} '
                              f'{json.dumps(dependency)} {json.dumps(channel)}) $tv)'))
    return _query(engine, statements=statements, sources=sources, roots=roots, result=result,
                  input_fact_ids=input_fact_ids, max_steps=max_steps,
                  max_queries=max_queries, timeout_sec=timeout_sec)
