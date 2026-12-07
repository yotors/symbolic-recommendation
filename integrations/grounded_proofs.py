"""Query grounded point-rule evidence without the certain-premise cache."""

import json
import re
import time

from ..mining.rule_parser import STV_RE, proof_tv
from .checked_query import ProofBudgetExceeded


class ProofSearchExhausted(RuntimeError):
    def __init__(self, status):
        self.status = status
        super().__init__("proof search exhausted its expansion budget")


def _valid_id(value):
    return (isinstance(value, str) and re.fullmatch(r"[1-9][0-9]{0,18}", value)
            and int(value) <= 9223372036854775807)


def _proof_fact_ids(proof):
    # Labels are data and may contain text that resembles a fact ID.
    # Only unquoted proof atoms can establish source provenance.
    atoms = re.sub(r'"(?:\\.|[^"\\])*"', '""', proof)
    return sorted(set(re.findall(r"\binput_fact_([1-9][0-9]*)\b", atoms)), key=int)


def _point_roots(candidate_ids, rules):
    roots = []
    for post_id in candidate_ids:
        for rule in rules:
            rule_id, channel = rule.get("id"), rule.get("point_proof_channel_id")
            if not all(isinstance(value, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value)
                       for value in (rule_id, channel)):
                raise ValueError("unsupported point rule")
            roots.append((post_id, rule_id, f'(: $proof (PointSignal candidate_{post_id} '
                          f'{json.dumps(rule_id)} {json.dumps(channel)}) $tv)'))
    return roots


def _pair_roots(candidate_ids, rules):
    roots = []
    for left in candidate_ids:
        for right in candidate_ids:
            if left == right:
                continue
            for rule in rules:
                rule_id, dependency, channel = (rule.get("variant_id"), rule.get("dependency_id"),
                                                rule.get("proof_channel_id"))
                if not all(isinstance(value, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value)
                           for value in (rule_id, dependency, channel)):
                    raise ValueError("unsupported pair rule")
                roots.append(((left, right), rule_id, f'(: $proof (PairSignal pair_{left}_{right} '
                              f'{json.dumps(dependency)} {json.dumps(channel)}) $tv)'))
    return roots


def _query(engine, *, statements, sources, roots, result, input_fact_ids,
           max_steps, max_queries, timeout_sec, max_proof_nodes):
    if len(roots) > max_queries:
        raise ValueError("proof query budget exceeded")
    deadline = None if timeout_sec is None else time.monotonic() + timeout_sec
    def remaining():
        if deadline is None:
            return None
        value = deadline - time.monotonic()
        if value <= 0:
            raise TimeoutError("grounded proof deadline expired")
        return value
    engine.replace([*statements, *sources], timeout_sec=remaining())
    if not roots:
        return {"proofs": result, "search": {"steps_used": 0, "pending_agenda": 0,
                                              "allocated_proof_ids": 0, "reasoning_ms": 0}}
    query_started = time.monotonic()
    checked = engine.query_many_checked([root for _, _, root in roots], steps=max_steps,
                                        timeout_sec=remaining(), max_proof_nodes=max_proof_nodes)
    reasoning_ms = int((time.monotonic() - query_started) * 1000)
    remaining()
    if checked["allocated_proof_ids"] > max_proof_nodes:
        raise RuntimeError("native proof-node counter exceeded its enforced limit")
    if checked["pending_agenda"]:
        raise ProofSearchExhausted({key: value for key, value in checked.items() if key != "results"})
    groups = checked["results"]
    if len(groups) != len(roots):
        raise RuntimeError("incomplete proof results")
    for (case, rule_id, _), proofs in zip(roots, groups):
        for proof in proofs:
            references = _proof_fact_ids(proof)
            if not references or not set(references) <= input_fact_ids:
                raise RuntimeError("proof has unresolved input fact provenance")
            if not STV_RE.findall(proof):
                raise RuntimeError("proof has no native truth value")
            strength, confidence = proof_tv(proof)
            if not 0 <= strength <= 1 or not 0 <= confidence <= 1:
                raise RuntimeError("proof has invalid native truth value")
            result[case].append({"rule_id": rule_id, "fact_ids": references,
                                 "strength": strength, "confidence": confidence, "proof": proof})
    return {"proofs": result, "search": {**{key: value for key, value in checked.items() if key != "results"},
                                         "reasoning_ms": reasoning_ms}}


def point_proofs(engine, *, statements, candidate_ids, input_fact_ids, model,
                 max_queries, timeout_sec, max_steps=20000, max_proof_nodes=20000):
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
            or type(max_steps) is not int or not 0 <= max_steps <= 20000
            or type(max_proof_nodes) is not int or not 0 <= max_proof_nodes <= 20000):
        raise ValueError("invalid proof input")
    if len(candidate_ids) * len(rules) > max_queries:
        raise ValueError("proof query budget exceeded")
    roots = _point_roots(candidate_ids, rules)
    return _query(engine, statements=statements, sources=channels, roots=roots,
                  result={post_id: [] for post_id in candidate_ids}, input_fact_ids=input_fact_ids,
                  max_steps=max_steps, max_queries=max_queries, timeout_sec=timeout_sec,
                  max_proof_nodes=max_proof_nodes)


def pair_proofs(engine, *, statements, candidate_ids, input_fact_ids, model,
                max_queries, timeout_sec, max_steps=20000, max_proof_nodes=20000):
    """Prove pair channels; unfinished native searches raise instead of abstaining."""
    rules, sources = model.get("pair_rules"), model.get("compiled_pair_rules")
    if (not isinstance(rules, list) or not isinstance(sources, list)
            or not isinstance(candidate_ids, list) or len(candidate_ids) > 50
            or any(not _valid_id(value) for value in candidate_ids)
            or len(candidate_ids) != len(set(candidate_ids)) or not isinstance(input_fact_ids, set)
            or any(not _valid_id(value) for value in input_fact_ids)
            or type(max_queries) is not int or not 0 <= max_queries <= 20000
            or type(max_steps) is not int or not 0 <= max_steps <= 20000
            or type(max_proof_nodes) is not int or not 0 <= max_proof_nodes <= 20000):
        raise ValueError("invalid pair proof input")
    if len(candidate_ids) * (len(candidate_ids) - 1) * len(rules) > max_queries:
        raise ValueError("proof query budget exceeded")
    roots = _pair_roots(candidate_ids, rules)
    result = {(left, right): [] for left in candidate_ids for right in candidate_ids if left != right}
    return _query(engine, statements=statements, sources=sources, roots=roots, result=result,
                  input_fact_ids=input_fact_ids, max_steps=max_steps,
                  max_queries=max_queries, timeout_sec=timeout_sec, max_proof_nodes=max_proof_nodes)


def slate_proofs(engine, *, statements, candidate_ids, input_fact_ids, model,
                 max_queries, max_steps, max_proof_nodes, timeout_sec):
    """Run point and pair roots in one native search and one workspace."""
    points, pairs = model.get("point_rules"), model.get("pair_rules")
    point_sources, pair_sources = model.get("compiled_point_channels"), model.get("compiled_pair_rules")
    if (not isinstance(candidate_ids, list) or not 1 <= len(candidate_ids) <= 50
            or len(candidate_ids) != len(set(candidate_ids)) or any(not _valid_id(x) for x in candidate_ids)
            or not isinstance(input_fact_ids, set) or any(not _valid_id(x) for x in input_fact_ids)
            or not all(isinstance(x, list) for x in (points, pairs, point_sources, pair_sources))
            or any(type(x) is not int or not 0 <= x <= 20000
                   for x in (max_queries, max_steps, max_proof_nodes))):
        raise ValueError("invalid slate proof input")
    count = len(candidate_ids) * len(points) + len(candidate_ids) * (len(candidate_ids) - 1) * len(pairs)
    if count > max_queries:
        raise ValueError("proof query budget exceeded")
    roots = _point_roots(candidate_ids, points) + _pair_roots(candidate_ids, pairs)
    result = {post: [] for post in candidate_ids}
    result.update({(left, right): [] for left in candidate_ids for right in candidate_ids if left != right})
    checked = _query(engine, statements=statements, sources=[*point_sources, *pair_sources],
                     roots=roots, result=result, input_fact_ids=input_fact_ids,
                     max_steps=max_steps, max_queries=max_queries, timeout_sec=timeout_sec,
                     max_proof_nodes=max_proof_nodes)
    proofs = checked["proofs"]
    return {"point": {key: value for key, value in proofs.items() if isinstance(key, str)},
            "pair": {key: value for key, value in proofs.items() if isinstance(key, tuple)},
            "search": checked["search"]}
