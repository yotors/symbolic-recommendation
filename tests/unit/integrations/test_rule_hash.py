import json
from pathlib import Path

import pytest
import rfc8785

from recommendation.integrations.rule_hash import operation_hash, scoring_input_hash, source_facts_hash


VECTORS = json.loads((Path(__file__).parents[2] / "fixtures/rule-row-hash-test-vectors.json").read_text())


@pytest.mark.parametrize("vector", VECTORS["valid_vectors"], ids=lambda item: item["name"])
def test_shared_valid_vectors(vector):
    rows = json.loads(vector["raw_json"]) if "raw_json" in vector else vector["rows"]
    ordered = sorted(rows, key=lambda row: int(row["id"]))
    canonical = rfc8785.dumps(ordered)
    assert [row["id"] for row in ordered] == vector["normalized_ids"]
    assert canonical.decode("utf-8") == vector["canonical_json"]
    assert len(canonical) == vector["utf8_byte_length"]
    assert source_facts_hash(rows, version=vector["library_version"], count=vector["rule_count"]) == vector["source_facts_hash"]


@pytest.mark.parametrize("vector", VECTORS["invalid_vectors"], ids=lambda item: item["name"])
def test_shared_invalid_vectors(vector):
    with pytest.raises((ValueError, TypeError)):
        source_facts_hash(vector["rows"], version=vector["library_version"], count=vector["rule_count"])


def test_operation_fingerprint_includes_limits_snapshot_and_array_order():
    request = {"input_snapshot_id": "s1", "limits": {"execution_timeout_ms": 1000}, "candidates": ["1", "2"]}
    original = operation_hash(request)
    assert operation_hash({**request, "input_snapshot_id": "s2"}) != original
    assert operation_hash({**request, "limits": {"execution_timeout_ms": 2000}}) != original
    assert operation_hash({**request, "candidates": ["2", "1"]}) != original
    assert operation_hash(dict(reversed(list(request.items())))) == original


def test_input_hash_normalizes_ids_but_not_other_array_order():
    request = {"score_run_id": "r", "input_snapshot_id": "s", "limits": {"n": 1}, "input_hash": "old",
               "candidate_post_ids": ["10", "2"], "user_facts": [{"id": "3"}, {"id": "1"}],
               "candidate_content_facts": [{"id": "2"}], "history_content_facts": [], "order": ["a", "b"]}
    digest = scoring_input_hash(request)
    changed = {**request, "score_run_id": "new", "limits": {"n": 2}, "candidate_post_ids": ["2", "10"],
               "user_facts": list(reversed(request["user_facts"]))}
    assert scoring_input_hash(changed) == digest
    assert scoring_input_hash({**changed, "order": ["b", "a"]}) != digest
    with pytest.raises(ValueError, match="duplicate"):
        scoring_input_hash({**request, "history_content_facts": [{"id": "1"}]})
