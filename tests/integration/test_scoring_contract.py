import copy

import pytest

from recommendation.app.server import IsolatedPeTTaChainer, proof_tv
from recommendation.integrations.rule_hash import scoring_input_hash
from recommendation.integrations.grounded_proofs import _proof_fact_ids, pair_proofs, point_proofs
from recommendation.integrations.grounded_rank import score_grounded
from recommendation.integrations.mindplex_facts import pair_workspace
from recommendation.integrations.scoring_contract import validate_slate
from recommendation.tests.integration.test_mindplex_facts import _fact, _inputs


def _read(count):
    return {"query_version": "v1", "watermark": "2026-12-07T00:00:00Z",
            "data_watermark": None, "fact_count": count, "truncated": False}


def test_quoted_label_cannot_forge_a_proof_fact_reference():
    proof = '(: (by input_fact_2 rule) (Format candidate_1 "input_fact_99 \\\"input_fact_88\\\"") (STV 1 1))'
    assert _proof_fact_ids(proof) == ["2"]


def test_recency_history_validates_timestamps_and_preserves_hash():
    request, descriptor = _request()
    request["input_policy_version"] = "history-by-recency.v1"
    history = request["hydration"]["history_content"]
    history["selected_post_ids"] = ["9", "10", "11"]
    history["post_interactions"] = [
        {"post_id": "9", "last_interaction_at": "2026-12-06T09:00:00Z"},
        {"post_id": "10", "last_interaction_at": "2026-12-06T09:00:00Z"},
        {"post_id": "11", "last_interaction_at": None},
    ]
    request["user_facts"].extend(_fact(str(100 + i), "user:7", "Evaluation", "user:7", "viewed", "post:" + post, 1, 1)
                                 for i, post in enumerate(("9", "10", "11")))
    request["hydration"]["user"]["fact_count"] = len(request["user_facts"])
    request["input_hash"] = scoring_input_hash(request)
    validate_slate(request, descriptor)
    changed = copy.deepcopy(request)
    changed["hydration"]["history_content"]["post_interactions"][0]["last_interaction_at"] = "2026-12-05T00:00:00Z"
    with pytest.raises(ValueError, match="hash"):
        validate_slate(changed, descriptor)
    changed["input_hash"] = scoring_input_hash(changed)
    with pytest.raises(ValueError, match="recency order"):
        validate_slate(changed, descriptor)


@pytest.mark.parametrize("mutation", [
    lambda h: h["post_interactions"].reverse(),
    lambda h: h["post_interactions"].append(h["post_interactions"][0]),
    lambda h: h["post_interactions"][0].update(last_interaction_at="bad"),
    lambda h: h["selected_post_ids"].reverse(),
    lambda h: h["post_interactions"][0].update(post_id="1"),
    lambda h: h.update(selected_post_ids=["9", "12"], post_interactions=[
        {"post_id": "9", "last_interaction_at": "2026-12-06T09:00:00Z"},
        {"post_id": "12", "last_interaction_at": None}]),
])
def test_bad_recency_selection_is_rejected(mutation):
    request, descriptor = _request()
    request["input_policy_version"] = "history-by-recency.v1"
    history = request["hydration"]["history_content"]
    history["selected_post_ids"] = ["9", "10"]
    history["post_interactions"] = [{"post_id": "9", "last_interaction_at": "2026-12-06T09:00:00Z"},
                                    {"post_id": "10", "last_interaction_at": None}]
    request["user_facts"].extend(_fact(str(100 + i), "user:7", "Evaluation", "user:7", "viewed", "post:" + post, 1, 1)
                                 for i, post in enumerate(("9", "10")))
    request["hydration"]["user"]["fact_count"] = len(request["user_facts"])
    mutation(history)
    request["input_hash"] = scoring_input_hash(request)
    with pytest.raises(ValueError):
        validate_slate(request, descriptor)


def test_recency_selection_cap_and_legacy_replay():
    request, descriptor = _request()
    original_hash = request["input_hash"]
    validate_slate(request, descriptor)
    assert request["input_hash"] == original_hash
    request["input_policy_version"] = "history-by-recency.v1"
    history = request["hydration"]["history_content"]
    posts = [str(post) for post in range(100, 151)]
    history.update(selected_post_ids=posts[:50], omitted_post_ids=posts[50:], selection_limited=True,
                   post_interactions=[{"post_id": post, "last_interaction_at": None} for post in posts])
    request["user_facts"] = [_fact(str(1000 + i), "user:7", "Evaluation", "user:7", "viewed", "post:" + post, 1, 1)
                             for i, post in enumerate(posts)]
    request["hydration"]["user"]["fact_count"] = len(request["user_facts"])
    request["input_hash"] = scoring_input_hash(request)
    validate_slate(request, descriptor)
    history["omitted_post_ids"] = []
    request["input_hash"] = scoring_input_hash(request)
    with pytest.raises(ValueError, match="history selection"):
        validate_slate(request, descriptor)


def test_v2_does_not_treat_legacy_numeric_order_as_recency():
    request, descriptor = _request()
    request["hydration"]["history_content"].update(selected_post_ids=["8"])
    request["history_content_facts"] = [_fact("10", "content", "Inheritance", "post:8", None, "topic:3", 1, 1)]
    request["hydration"]["history_content"].update(fact_count=1, selected_fact_count=1)
    request["user_facts"] = [_fact("11", "user:7", "Evaluation", "user:7", "viewed", "post:8", 1, 1)]
    request["scoring_policy_version"] = descriptor["scoring_policy_version"] = "grounded-balanced-rank.v2"
    request["input_hash"] = scoring_input_hash(request)
    statements, _ = validate_slate(request, descriptor, needed_features={"long_affinity", "recent_affinity"})
    assert any("Long_Affinity" in statement for statement in statements)
    assert not any("Recent_Affinity" in statement for statement in statements)
    request["scoring_policy_version"] = descriptor["scoring_policy_version"] = "grounded-balanced-rank.v1"
    request["input_hash"] = scoring_input_hash(request)
    old_statements, _ = validate_slate(request, descriptor, needed_features={"recent_affinity"})
    assert any("Recent_Affinity" in statement for statement in old_statements)


def _history_request():
    request, descriptor = _request()
    request["input_policy_version"] = "history-by-recency.v1"
    request["scoring_policy_version"] = descriptor["scoring_policy_version"] = "grounded-balanced-rank.v2"
    request["user_facts"] = [_fact("11", "user:7", "Evaluation", "user:7", "viewed", "post:9", 1, 1)]
    request["history_content_facts"] = [_fact("12", "content", "Inheritance", "post:9", None, "topic:3", 1, 1)]
    request["hydration"]["history_content"].update(
        selected_post_ids=["9"], fact_count=2, selected_fact_count=1, selection_limited=True,
        post_interactions=[{"post_id": "9", "last_interaction_at": "2026-12-06T00:00:00Z"}])
    request["input_hash"] = scoring_input_hash(request)
    return request, descriptor


def test_limited_history_keeps_source_count_and_does_not_invent_affinity():
    request, descriptor = _history_request()
    statements, _ = validate_slate(request, descriptor, needed_features={"recent_affinity", "long_affinity"})
    assert not any("Recent_Affinity" in statement or "Long_Affinity" in statement for statement in statements)
    assert request["hydration"]["history_content"]["fact_count"] == 2
    assert request["hydration"]["history_content"]["selected_fact_count"] == 1


@pytest.mark.parametrize("mutation", [
    lambda history: history.update(fact_count=0),
    lambda history: history.update(selected_fact_count=2),
    lambda history: history.update(selection_limited=False),
    lambda history: history.update(fact_count=-1),
    lambda history: history.update(fact_count=2**53),
    lambda history: history.update(fact_count=1, truncated=True, selection_limited=False),
])
def test_inconsistent_history_counts_are_rejected(mutation):
    request, descriptor = _history_request()
    mutation(request["hydration"]["history_content"])
    with pytest.raises(ValueError):
        request["input_hash"] = scoring_input_hash(request)
        validate_slate(request, descriptor)


def test_undated_views_do_not_enter_recent_affinity():
    request, descriptor = _request()
    request["input_policy_version"] = "history-by-recency.v1"
    request["scoring_policy_version"] = descriptor["scoring_policy_version"] = "grounded-balanced-rank.v2"
    history = request["hydration"]["history_content"]
    history.update(selected_post_ids=["9", "10"], fact_count=2, selected_fact_count=2,
                   post_interactions=[{"post_id": "9", "last_interaction_at": "2026-12-06T00:00:00Z"},
                                      {"post_id": "10", "last_interaction_at": None}])
    request["user_facts"] = [_fact("11", "user:7", "Evaluation", "user:7", "viewed", "post:9", 1, 1),
                             _fact("12", "user:7", "Evaluation", "user:7", "viewed", "post:10", 1, 1)]
    request["hydration"]["user"]["fact_count"] = 2
    request["history_content_facts"] = [_fact("13", "content", "Inheritance", "post:9", None, "topic:4", 1, 1),
                                        _fact("14", "content", "Inheritance", "post:10", None, "topic:3", 1, 1)]
    request["input_hash"] = scoring_input_hash(request)
    statements, _ = validate_slate(request, descriptor, needed_features={"recent_affinity", "long_affinity"})
    engine = IsolatedPeTTaChainer()
    try:
        engine.replace(statements)
        groups = engine.query_many(['(: $p (Recent_Affinity candidate_1 "none") $tv)',
                                    '(: $p (Long_Affinity candidate_1 "high") $tv)'], steps=1000, timeout_sec=10)
        assert all(groups)
        assert "input_fact_14" not in groups[0][0] and "input_fact_14" in groups[1][0]
    finally:
        engine.close()


def _request():
    data = _inputs()
    descriptor = {"namespace": "rules:global", "version": 1, "artifact_id": "sha256-" + "a" * 64,
                  "sha256": "sha256:" + "a" * 64, "status": "ready", "rule_count": 1,
                  "requires_history_content": True, "contract_version": "mindplex-recommendation.v1",
                  "vocabulary_version": "mindplex-facts.v1", "serializer_version": "serializer.v1",
                  "scoring_policy_version": "policy.v1"}
    history = {**_read(0), "selected_fact_count": 0, "selected_post_ids": [],
               "omitted_post_ids": [], "selection_limited": False}
    request = {"contract_version": descriptor["contract_version"], "score_run_id": "run-1",
               "user_id": data["user_id"], "input_snapshot_id": "snapshot-1", "input_hash": "",
               "vocabulary_version": descriptor["vocabulary_version"], "serializer_version": descriptor["serializer_version"],
               "scoring_policy_version": descriptor["scoring_policy_version"], "input_policy_version": "history-by-post-id.v1",
               "rule_library": {key: descriptor[key] for key in ("namespace", "version", "artifact_id", "sha256")},
               "hydration": {"user": _read(1), "candidate_content": _read(1), "history_content": history,
                             "rules": _read(1), "candidates": {"query_version": "v1", "selected_at": "2026-12-07T00:00:00Z"}},
               "candidate_post_ids": data["candidate_ids"], "user_facts": data["user_facts"],
               "candidate_content_facts": data["candidate_facts"], "history_content_facts": data["history_facts"],
               "limits": {"execution_timeout_ms": 10000, "max_derivations": 100}}
    request["candidate_content_facts"][0]["stvStrength"] = 0.7
    request["candidate_content_facts"][0]["stvConfidence"] = 0.6
    request["input_hash"] = scoring_input_hash(request)
    return request, descriptor


def test_contract_input_derives_real_petta_evidence_with_fact_provenance():
    request, descriptor = _request()
    statements, features = validate_slate(request, descriptor)
    assert features["1"][0]["fact_id"] == "2"
    engine = IsolatedPeTTaChainer()
    try:
        behavior = ('(: mined_1 (Implication (Topic $case "topic:3") '
                    '(Engagement $case "click")) (CTV (STV 0.75 0.9) (STV 0.2 0.8)))')
        engine.replace([*statements, behavior])
        results = engine.query_many(['(: $proof (Topic candidate_1 "topic:3") $tv)',
                                     '(: $proof (Engagement candidate_1 "click") $tv)'],
                                    steps=100, timeout_sec=10)
        proof = results[0][0]
        assert "input_fact_2" in proof
        strength, confidence = proof_tv(proof)
        assert 0 < strength < 1 and 0 < confidence < 1
        assert results[1] and "input_fact_2" in results[1][0] and "mined_1" in results[1][0]
    finally:
        engine.close()


def test_bounded_search_must_not_be_interpreted_as_no_proof():
    request, descriptor = _request()
    statements, _ = validate_slate(request, descriptor)
    behavior = ('(: mined_1 (Implication (Topic $case "topic:3") '
                '(Engagement $case "click")) (CTV (STV 0.75 0.9) (STV 0.2 0.8)))')
    engine = IsolatedPeTTaChainer()
    try:
        engine.replace([*statements, behavior])
        root = '(: $proof (Engagement candidate_1 "click") $tv)'
        bounded = engine.query_many([root], steps=1, timeout_sec=10)[0]
        complete = engine.query_many([root], steps=100, timeout_sec=10)[0]
        assert bounded == [] and complete
    finally:
        engine.close()


@pytest.mark.parametrize("premises", [[("entity_overlap", "high")],
                                      [("topic", "topic:3"), ("long_affinity", "high")]])
def test_unsupported_artifact_features_are_rejected_before_execution(premises):
    request, descriptor = _request()
    model = {"point_rules": [{"premises": premises}], "pair_rules": []}
    with pytest.raises(ValueError, match="unsupported grounded features"):
        score_grounded(None, request=request, descriptor=descriptor, model=model)


def test_grounded_model_channels_preserve_input_truth_and_fact_identity():
    request, descriptor = _request()
    statements, _ = validate_slate(request, descriptor)
    model = {"point_rules": [{"id": "mined_1", "point_proof_channel_id": "point_mined_1"}],
             "compiled_point_channels": [
                 '(: point_variant_1 (Implication (Topic $case "topic:3") '
                 '(MinedPointPreference $case "mined_1" "point_mined_1")) '
                 '(CTV (STV 0.75 0.9) (STV 0.2 0.8)))',
                 '(: point_decision_1 (Implication (MinedPointPreference $case "mined_1" "point_mined_1") '
                 '(PointSignal $case "mined_1" "point_mined_1")) '
                 '(CTV (STV 1.0 1.0) (STV 0.0 1.0)))'], "config": {"chain_steps": 1}}
    engine = IsolatedPeTTaChainer()
    try:
        with pytest.raises(RuntimeError, match="expansion budget"):
            point_proofs(engine, statements=statements, candidate_ids=["1"],
                         input_fact_ids={"1", "2"}, model=model, max_queries=10,
                         max_steps=1, timeout_sec=10)
        results = point_proofs(engine, statements=statements, candidate_ids=["1"],
                               input_fact_ids={"1", "2"}, model=model, max_queries=10, timeout_sec=10)
        assert results["search"]["pending_agenda"] == 0
        assert results["proofs"]["1"] and results["proofs"]["1"][0]["rule_id"] == "mined_1"
        assert results["proofs"]["1"][0]["fact_ids"] == ["2"]
        assert 0 < results["proofs"]["1"][0]["confidence"] < 1
        request["candidate_content_facts"][0]["stvStrength"] = 1.0
        request["candidate_content_facts"][0]["stvConfidence"] = 1.0
        request["input_hash"] = scoring_input_hash(request)
        certain, _ = validate_slate(request, descriptor)
        stronger = point_proofs(engine, statements=certain, candidate_ids=["1"],
                                input_fact_ids={"1", "2"}, model=model, max_queries=10, timeout_sec=10)
        assert (results["proofs"]["1"][0]["strength"], results["proofs"]["1"][0]["confidence"]) != (
            stronger["proofs"]["1"][0]["strength"], stronger["proofs"]["1"][0]["confidence"])
        with pytest.raises(ValueError, match="budget"):
            point_proofs(engine, statements=statements, candidate_ids=["1"],
                         input_fact_ids={"1", "2"}, model=model, max_queries=0, timeout_sec=10)
    finally:
        engine.close()


def test_pair_rule_proof_traces_both_original_topic_facts():
    request, descriptor = _request()
    other = copy.deepcopy(request["candidate_content_facts"][0])
    other.update(id="3", subject="post:2", stvStrength=1.0, stvConfidence=1.0)
    request["candidate_post_ids"] = ["1", "2"]
    request["candidate_content_facts"].append(other)
    request["hydration"]["candidate_content"]["fact_count"] = 2
    request["input_hash"] = scoring_input_hash(request)
    statements, features = validate_slate(request, descriptor)
    statements = pair_workspace(request["candidate_post_ids"], statements, features)
    model = {"pair_rules": [{"variant_id": "pair_variant_1", "dependency_id": "pair_mined_1",
                             "proof_channel_id": "pair_variant_1"}],
             "compiled_pair_rules": [
                 '(: pair_variant_1 (Implication (Pair_Same_Topic $pair "same") '
                 '(MinedPairPreference $pair "pair_mined_1" "pair_variant_1")) '
                 '(CTV (STV 0.75 0.9) (STV 0.2 0.8)))',
                 '(: pair_decision_1 (Implication (MinedPairPreference $pair "pair_mined_1" "pair_variant_1") '
                 '(PairSignal $pair "pair_mined_1" "pair_variant_1")) '
                 '(CTV (STV 1.0 1.0) (STV 0.0 1.0)))'], "config": {"pair_chain_steps": 100}}
    engine = IsolatedPeTTaChainer()
    try:
        results = pair_proofs(engine, statements=statements, candidate_ids=["1", "2"],
                              input_fact_ids={"1", "2", "3"}, model=model, max_queries=10, timeout_sec=10)
        assert results["proofs"][("1", "2")] and results["proofs"][("2", "1")]
        assert results["proofs"][("1", "2")][0]["fact_ids"] == ["2", "3"]
        assert results["proofs"][("1", "2")][0]["rule_id"] == "pair_variant_1"
        ambiguous = copy.deepcopy(request["candidate_content_facts"][0])
        ambiguous.update(id="4", object="topic:4")
        request["candidate_content_facts"].append(ambiguous)
        request["hydration"]["candidate_content"]["fact_count"] = 3
        request["input_hash"] = scoring_input_hash(request)
        statements, features = validate_slate(request, descriptor)
        statements = pair_workspace(request["candidate_post_ids"], statements, features)
        abstained = pair_proofs(engine, statements=statements, candidate_ids=["1", "2"],
                                input_fact_ids={"1", "2", "3", "4"}, model=model,
                                max_queries=10, timeout_sec=10)
        assert abstained["proofs"][("1", "2")] == []
        request["candidate_content_facts"].pop()
        request["candidate_content_facts"][1]["object"] = "topic:4"
        request["hydration"]["candidate_content"]["fact_count"] = 2
        request["input_hash"] = scoring_input_hash(request)
        statements, features = validate_slate(request, descriptor)
        statements = pair_workspace(request["candidate_post_ids"], statements, features)
        different_model = copy.deepcopy(model)
        different_model["compiled_pair_rules"][0] = different_model["compiled_pair_rules"][0].replace('"same"', '"different"')
        different = pair_proofs(engine, statements=statements, candidate_ids=["1", "2"],
                                input_fact_ids={"1", "2", "3"}, model=different_model,
                                max_queries=10, timeout_sec=10)
        assert different["proofs"][("1", "2")][0]["fact_ids"] == ["2", "3"]
    finally:
        engine.close()


def test_actual_mined_rule_uses_grounded_uncertain_input():
    from recommendation.app.server import Lab, fixture

    data = fixture()
    labels = {"ai": "topic:3", "science": "topic:4", "climate": "topic:5", "history": "topic:6"}
    for article in data["articles"]:
        article["topic"] = labels[article["topic"]]
    data["users"] = {user: [labels[value] for value in values] for user, values in data["users"].items()}
    lab = Lab(data=data)
    try:
        model = lab.serving_model()
    finally:
        lab.close()
    rule_id = next(rule["id"] for rule in model["point_rules"]
                   if tuple(rule["premises"]) == (("topic", "topic:3"),))
    request, descriptor = _request()
    statements, _ = validate_slate(request, descriptor)
    engine = IsolatedPeTTaChainer()
    try:
        result = point_proofs(engine, statements=statements, candidate_ids=["1"],
                              input_fact_ids={"1", "2"}, model=model, max_queries=100, timeout_sec=10)
        proof = next(item for item in result["proofs"]["1"] if item["rule_id"] == rule_id)
        assert proof["fact_ids"] == ["2"]
        assert 0 < proof["confidence"] < 1
    finally:
        engine.close()


@pytest.mark.parametrize("mutate", [
    lambda request: request.update(input_hash="sha256:" + "0" * 64),
    lambda request: request["hydration"]["user"].update(truncated=True),
    lambda request: request["rule_library"].update(version=True),
    lambda request: request["limits"].update(max_derivations=20001),
    lambda request: request["user_facts"][0].update(subject="user:8"),
    lambda request: request["hydration"]["history_content"].update(omitted_post_ids=["bad"]),
])
def test_invalid_request_never_reaches_petta(mutate):
    request, descriptor = _request()
    mutate(request)
    if request["input_hash"] != "sha256:" + "0" * 64:
        request["input_hash"] = scoring_input_hash(request)
    with pytest.raises(ValueError):
        validate_slate(request, descriptor)
