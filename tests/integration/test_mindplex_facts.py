import copy

import pytest

from recommendation.app.server import IsolatedPeTTaChainer, proof_tv
from recommendation.integrations.mindplex_facts import candidate_workspace, history_workspace, serialize_facts
from recommendation.integrations.grounded_proofs import ProofBudgetExceeded, slate_proofs
from recommendation.integrations.grounded_rank import rank_grounded, score_grounded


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


def test_history_affinity_uses_views_and_topics_as_proof_evidence():
    data = _inputs()
    data["history_ids"] = ["9", "8"]
    data["user_facts"] = [
        _fact("10", "user:7", "Evaluation", "user:7", "viewed", "post:9", 1, 1),
        _fact("11", "user:7", "Evaluation", "user:7", "viewed", "post:8", 1, 1),
    ]
    data["history_facts"] = [
        _fact("12", "content", "Inheritance", "post:9", None, "topic:3", 1, 1),
        _fact("13", "content", "Inheritance", "post:8", None, "topic:4", 1, 1),
    ]
    statements, features = candidate_workspace(**data)
    statements = history_workspace(statements=statements, features=features, **{
        key: data[key] for key in ("user_id", "candidate_ids", "history_ids", "user_facts", "history_facts")})
    engine = IsolatedPeTTaChainer()
    try:
        engine.replace(statements)
        proof = engine.query_many(['(: $p (Long_Affinity candidate_1 "high") $tv)'],
                                  steps=1000, timeout_sec=15)[0]
        assert proof
        assert all(f"input_fact_{item}" in proof[0] for item in (2, 10, 11, 12, 13))
    finally:
        engine.close()


def test_incomplete_history_does_not_assert_affinity():
    data = _inputs()
    data["history_ids"] = ["9"]
    statements, features = candidate_workspace(**data)
    assert history_workspace(statements=statements, features=features, **{
        key: data[key] for key in ("user_id", "candidate_ids", "history_ids", "user_facts", "history_facts")}) == statements


def test_only_requested_history_features_are_generated():
    data = _inputs()
    data["history_ids"] = ["9"]
    data["user_facts"] = [_fact("10", "user:7", "Evaluation", "user:7", "viewed", "post:9", 1, 1)]
    data["history_facts"] = [_fact("11", "content", "Inheritance", "post:9", None, "topic:3", 1, 1)]
    statements, features = candidate_workspace(**data)
    result = history_workspace(statements=statements, features=features, needed_features={"long_affinity"}, **{
        key: data[key] for key in ("user_id", "candidate_ids", "history_ids", "user_facts", "history_facts")})
    assert any("history_Long_Affinity" in item for item in result)
    assert not any("Recent_Affinity" in item or "history_pair_" in item for item in result)


def test_recent_affinity_uses_the_newest_five_selected_views():
    data = _inputs()
    data["history_ids"] = [str(post) for post in range(10, 16)]
    data["user_facts"] = [_fact(str(30 + index), "user:7", "Evaluation", "user:7", "viewed", "post:" + post, 1, 1)
                          for index, post in enumerate(data["history_ids"])]
    data["history_facts"] = [_fact(str(40 + index), "content", "Inheritance", "post:" + post, None,
                                   "topic:3" if index == 5 else "topic:4", 1, 1)
                             for index, post in enumerate(data["history_ids"])]
    statements, features = candidate_workspace(**data)
    statements = history_workspace(statements=statements, features=features, **{
        key: data[key] for key in ("user_id", "candidate_ids", "history_ids", "user_facts", "history_facts")})
    engine = IsolatedPeTTaChainer()
    try:
        engine.replace(statements)
        groups = engine.query_many(['(: $p (Recent_Affinity candidate_1 "none") $tv)',
                                    '(: $p (Long_Affinity candidate_1 "medium") $tv)'],
                                   steps=2000, timeout_sec=15)
        assert all(groups)
        assert "input_fact_45" not in groups[0][0] and "input_fact_45" in groups[1][0]
    finally:
        engine.close()


def test_pair_affinity_comes_from_both_grounded_histories():
    data = _inputs()
    data["candidate_ids"] = ["1", "2"]
    data["candidate_facts"].append(_fact("3", "content", "Inheritance", "post:2", None, "topic:4", 1, 1))
    data["history_ids"] = ["9"]
    data["user_facts"] = [_fact("10", "user:7", "Evaluation", "user:7", "viewed", "post:9", 1, 1)]
    data["history_facts"] = [_fact("11", "content", "Inheritance", "post:9", None, "topic:3", 1, 1)]
    statements, features = candidate_workspace(**data)
    statements = history_workspace(statements=statements, features=features, **{
        key: data[key] for key in ("user_id", "candidate_ids", "history_ids", "user_facts", "history_facts")})
    engine = IsolatedPeTTaChainer()
    try:
        engine.replace(statements)
        inputs = engine.query_many(['(: $p (Long_Affinity candidate_1 "high") $tv)',
                                    '(: $p (Long_Affinity candidate_2 "none") $tv)'],
                                   steps=1000, timeout_sec=15)
        assert all(inputs)
        groups = engine.query_many(['(: $p (Pair_Long_Affinity pair_1_2 "left") $tv)',
                                    '(: $p (Pair_Long_Affinity pair_2_1 "right") $tv)'],
                                   steps=1000, timeout_sec=15)
        assert all(groups)
        assert all(f"input_fact_{item}" in groups[0][0] for item in (2, 3, 10, 11))
    finally:
        engine.close()


def test_grounded_history_pair_proofs_feed_the_champion_tournament():
    data = _inputs()
    data["candidate_ids"] = ["1", "2"]
    data["candidate_facts"].append(_fact("3", "content", "Inheritance", "post:2", None, "topic:4", 1, 1))
    data["history_ids"] = ["9"]
    data["user_facts"] = [_fact("10", "user:7", "Evaluation", "user:7", "viewed", "post:9", 1, 1)]
    data["history_facts"] = [_fact("11", "content", "Inheritance", "post:9", None, "topic:3", 1, 1)]
    statements, features = candidate_workspace(**data)
    statements = history_workspace(statements=statements, features=features, **{
        key: data[key] for key in ("user_id", "candidate_ids", "history_ids", "user_facts", "history_facts")})
    model = {"point_rules": [{"id": "mined_1", "point_proof_channel_id": "point_1", "premises": [("topic", "topic:3")]}],
             "compiled_point_channels": [
                 '(: point_1 (Implication (Topic $case "topic:3") (PointSignal $case "mined_1" "point_1")) '
                 '(CTV (STV 0.8 0.9) (STV 0.2 0.8)))'],
             "pair_rules": [{"id": "pair_mined_1", "variant_id": "pair_variant_1",
             "dependency_id": "pair_mined_1", "proof_channel_id": "pair_variant_1",
             "premises": [("pair_long_affinity", "left")], "strength": 0.8, "confidence": 0.9}],
             "compiled_pair_rules": [
                 '(: pair_variant_1 (Implication (Pair_Long_Affinity $pair "left") '
                 '(MinedPairPreference $pair "pair_mined_1" "pair_variant_1")) '
                 '(CTV (STV 0.8 0.9) (STV 0.2 0.8)))',
                 '(: pair_decision_1 (Implication (MinedPairPreference $pair "pair_mined_1" "pair_variant_1") '
                 '(PairSignal $pair "pair_mined_1" "pair_variant_1")) '
                 '(CTV (STV 1.0 1.0) (STV 0.0 1.0)))']}
    engine = IsolatedPeTTaChainer()
    try:
        proofs = slate_proofs(engine, statements=statements, candidate_ids=data["candidate_ids"],
                              input_fact_ids={"2", "3", "10", "11"}, model=model,
                              max_queries=10, max_steps=1000, max_proof_nodes=1000, timeout_sec=15)
        assert proofs["point"]["1"] and not proofs["point"]["2"]
        assert proofs["search"]["allocated_proof_ids"] > 0
        rows = rank_grounded(data["candidate_ids"], model, proofs["point"], proofs["pair"])
        assert [row["article"]["id"] for row in rows] == ["1", "2"]
        assert rows[0]["ranking_score"] > rows[1]["ranking_score"]
        assert set(rows[0]["grounded_pair_proofs"][0]["fact_ids"]) == {"2", "3", "10", "11"}
        from recommendation.tests.integration.test_scoring_contract import _request
        from recommendation.integrations.rule_hash import scoring_input_hash
        request, descriptor = _request()
        descriptor["rule_count"] = 2
        request["scoring_policy_version"] = descriptor["scoring_policy_version"] = "grounded-balanced-rank.v2"
        request["input_policy_version"] = "history-by-recency.v1"
        request["candidate_post_ids"] = data["candidate_ids"]
        request["candidate_content_facts"] = data["candidate_facts"]
        request["user_facts"] = data["user_facts"]
        request["history_content_facts"] = data["history_facts"]
        request["hydration"]["candidate_content"]["fact_count"] = 2
        request["hydration"]["history_content"].update(
            fact_count=1, selected_fact_count=1, selected_post_ids=["9"],
            post_interactions=[{"post_id": "9", "last_interaction_at": "2026-12-06T00:00:00Z"}])
        request["hydration"]["rules"]["fact_count"] = 2
        request["limits"] = {"execution_timeout_ms": 15000, "max_derivations": 20000}
        request["input_hash"] = scoring_input_hash(request)
        scored = score_grounded(engine, request=request, descriptor=descriptor, model=model, max_steps=1000)
        assert [row["article"]["id"] for row in scored["rows"]] == ["1", "2"]
        assert scored["rows"][0]["grounded_pair_proofs"]
        reordered = copy.deepcopy(request)
        reordered["candidate_post_ids"].reverse()
        reordered["candidate_content_facts"].reverse()
        assert scoring_input_hash(reordered) == request["input_hash"]
        rescored = score_grounded(engine, request=reordered, descriptor=descriptor, model=model, max_steps=1000)
        assert [(row["article"]["id"], row["ranking_score"]) for row in rescored["rows"]] == [
            (row["article"]["id"], row["ranking_score"]) for row in scored["rows"]]
        with pytest.raises(ProofBudgetExceeded):
            slate_proofs(engine, statements=statements, candidate_ids=data["candidate_ids"],
                         input_fact_ids={"2", "3", "10", "11"}, model=model,
                         max_queries=10, max_steps=1000, max_proof_nodes=0, timeout_sec=15)
    finally:
        engine.close()
