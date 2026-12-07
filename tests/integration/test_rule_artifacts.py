import copy
import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import psycopg
import pytest

from recommendation.integrations.rule_artifacts import RuleArtifacts
from recommendation.integrations.rule_hash import scoring_input_hash
from recommendation.integrations.scoring_receipts import ReaderDeleted
from recommendation.cli.scoring_control import handler_for
from recommendation.tests.integration.test_scoring_receipts import store
from recommendation.tests.integration.test_scoring_contract import _request


def test_publish_verified_native_model_is_immutable_and_owner_scoped(store):
    from recommendation.app.server import Lab, fixture

    source = Lab(data=fixture())
    try:
        model = json.loads(json.dumps(source.serving_model()))
    finally:
        source.close()
    version = model["source_rule_version"]
    points = list(zip(model["point_rules"], model["compiled_point_rules"], [False] * len(model["point_rules"])))
    pairs = list(zip(model["pair_rules"], model["compiled_pair_rules"], [True] * len(model["pair_rules"])))
    rows = []
    for index, (rule, statement, pair) in enumerate(points + pairs, 1):
        rows.append({"id": str(index), "namespace": "rules:global", "linkType": "Implication",
                     "subject": rule["variant_id"] if pair else rule["id"], "predicate": None,
                     "object": statement, "ruleStatus": "active", "ruleVersion": version,
                     "stvStrength": rule.get("proof_strength", rule["strength"]) if pair else rule["strength"],
                     "stvConfidence": rule.get("proof_confidence", rule["confidence"]) if pair else rule["confidence"],
                     "source": "test-miner@v1"})
    catalog = RuleArtifacts(store.dsn)
    catalog.initialize()
    kwargs = dict(owner="owner", rows=rows, version=version, model=model,
                  serializer_version="serializer.v1", scoring_policy_version="policy.v1")
    descriptor = catalog.publish(**kwargs)
    assert descriptor["status"] == "ready"
    assert descriptor["rule_count"] == len(rows)
    assert catalog.get(owner="owner", artifact_id=descriptor["artifact_id"]) == (descriptor, model)
    assert catalog.get(owner="other", artifact_id=descriptor["artifact_id"]) is None

    token = "control-service-test-token-32-bytes-long"
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(
        artifacts=catalog, receipts=store, owner="owner", token=token))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        def request(method, path, authorized=True, body=None):
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            headers = {"Authorization": "Bearer " + token} if authorized else {}
            if body is not None:
                headers.update({"Content-Type": "application/json", "Idempotency-Key": body["score_run_id"]})
                body = json.dumps(body)
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            result = response.status, json.loads(response.read())
            connection.close()
            return result

        library_path = "/v1/recommendation/rule-libraries/" + descriptor["artifact_id"]
        assert request("GET", library_path, authorized=False)[0] == 401
        assert request("GET", library_path)[0] == 503  # policy.v1 is not supported by this service
        store.reserve(owner="owner", run_id="delete-me", user_id="7", request_hash="h",
                      lease_ms=5000, timeout_ms=10000)
        assert request("DELETE", "/v1/recommendation/users/7") == (200, {"status": "deleted", "user_id": "7"})
        with pytest.raises(ReaderDeleted):
            store.reserve(owner="owner", run_id="delete-me", user_id="7", request_hash="h",
                          lease_ms=5000, timeout_ms=10000)
        scoring, _ = _request()
        scoring["user_id"] = "8"
        scoring["user_facts"][0].update(namespace="user:8", subject="user:8")
        scoring["rule_library"] = {key: descriptor[key] for key in ("namespace", "version", "artifact_id", "sha256")}
        scoring["hydration"]["rules"]["fact_count"] = descriptor["rule_count"]
        scoring["input_hash"] = scoring_input_hash(scoring)
        assert request("POST", "/v1/recommendation/score-slates", body=scoring)[0] == 422
        scoring["input_hash"] = "sha256:" + "0" * 64
        assert request("POST", "/v1/recommendation/score-slates", body=scoring)[0] == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    changed = copy.deepcopy(rows)
    changed[0]["object"] += " "
    with pytest.raises(ValueError, match="does not match"):
        catalog.publish(**{**kwargs, "rows": changed})
    with psycopg.connect(store.dsn) as db:
        db.execute("UPDATE scoring_rule_artifacts SET descriptor = jsonb_set(descriptor, '{status}', '\"bad\"')")
    with pytest.raises(RuntimeError, match="digest mismatch"):
        catalog.get(owner="owner", artifact_id=descriptor["artifact_id"])
