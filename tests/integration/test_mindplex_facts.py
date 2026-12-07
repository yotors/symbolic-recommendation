import copy

import pytest

from recommendation.app.server import IsolatedPeTTaChainer, proof_tv
from recommendation.integrations.mindplex_facts import candidate_workspace, serialize_facts


def _fact(identifier, namespace, link, subject, predicate, obj, strength, confidence):
    return {"id": identifier, "namespace": namespace, "linkType": link, "subject": subject,
            "predicate": predicate, "object": obj, "stvStrength": strength,
            "stvConfidence": confidence, "source": "test", "ruleStatus": None, "ruleVersion": None}


def _inputs():
    return {"user_id": "7", "candidate_ids": ["1"], "history_ids": [],
            "user_facts": [_fact("1", "user:7", "Evaluation", "user:7", "liked", "post:1", 0.8, 0.6)],
            "candidate_facts": [_fact("2", "content", "Inheritance", "post:1", None, "topic:3", 1, 1)],
            "history_facts": []}


def test_serialized_stvs_are_queried_by_real_petta():
    data = _inputs()
    data["candidate_facts"].append(_fact("3", "content", "Inheritance", "post:1", None,
                                          'format:news") (unexpected "atom', 1, 1))
    facts = serialize_facts(**data)
    engine = IsolatedPeTTaChainer()
    try:
        engine.replace(facts)
        proofs = engine.query_many(['(: $proof (Evaluation "liked" "user:7" "post:1") $tv)',
                                    '(: $proof (Inheritance "post:1" "topic:3") $tv)',
                                    '(: $proof (unexpected $value) $tv)'],
                                   steps=100, timeout_sec=10)
        assert proofs[0] and proofs[1] and proofs[2] == []
        assert "input_fact_1" in proofs[0][0]
        assert proof_tv(proofs[0][0]) == pytest.approx((0.8, 0.6))
        assert "input_fact_2" in proofs[1][0]
    finally:
        engine.close()


@pytest.mark.parametrize("mutation", [
    lambda data: data["user_facts"][0].update(subject="user:8"),
    lambda data: data["candidate_facts"][0].update(subject="post:2"),
    lambda data: data["candidate_facts"][0].update(id="1"),
    lambda data: data["user_facts"][0].update(predicate=[]),
    lambda data: data["user_facts"][0].update(stvConfidence=float("nan")),
    lambda data: data["user_facts"][0].update(ruleStatus="active"),
])
def test_invalid_scope_or_fact_is_rejected(mutation):
    data = copy.deepcopy(_inputs())
    mutation(data)
    with pytest.raises(ValueError):
        serialize_facts(**data)


def test_fact_text_is_data_not_executable_source():
    data = _inputs()
    data["candidate_facts"][0]["object"] = 'format:news") (unexpected "atom'
    assertion = serialize_facts(**data)[1]
    assert '\\"' in assertion
    assert '"format:news\\") (unexpected \\"atom"' in assertion


def test_candidate_topic_is_proven_from_original_uncertain_fact():
    data = _inputs()
    data["candidate_facts"][0]["stvStrength"] = 0.7
    data["candidate_facts"][0]["stvConfidence"] = 0.6
    statements, features = candidate_workspace(**data)
    assert features["1"] == [{"predicate": "Topic", "value": "topic:3", "fact_id": "2"}]
    engine = IsolatedPeTTaChainer()
    try:
        engine.replace(statements)
        proofs = engine.query_many(['(: $proof (Topic candidate_1 "topic:3") $tv)'],
                                   steps=100, timeout_sec=10)[0]
        assert proofs and "input_fact_2" in proofs[0]
        strength, confidence = proof_tv(proofs[0])
        assert 0 < strength < 1 and 0 < confidence < 1
    finally:
        engine.close()
