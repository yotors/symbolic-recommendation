"""A real mined rule, published artifact, isolated scorer and SQL receipt."""

import hashlib
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer

import psycopg

from recommendation.cli.scoring_control import handler_for
from recommendation.integrations.rule_artifacts import RuleArtifacts
from recommendation.integrations.rule_hash import scoring_input_hash
from recommendation.integrations.scoring_response import POLICY, SERIALIZER
from recommendation.tests.integration.test_scoring_contract import _request
from recommendation.tests.integration.test_mindplex_facts import _fact
from recommendation.tests.integration.test_scoring_receipts import store


def test_real_http_scoring_and_exact_retry(store, tmp_path):
    from recommendation.app.server import Lab, fixture

    data = fixture()
    labels = {"ai": "topic:3", "science": "topic:4", "climate": "topic:5", "history": "topic:6"}
    for article in data["articles"]:
        article["topic"] = labels[article["topic"]]
    data["users"] = {user: [labels[value] for value in values] for user, values in data["users"].items()}
    lab = Lab(data=data)
    try:
        model = json.loads(json.dumps(lab.serving_model()))
    finally:
        lab.close()
    index = next(i for i, rule in enumerate(model["point_rules"])
                 if rule["premises"] == [["topic", "topic:3"]])
    rule, source = model["point_rules"][index], model["compiled_point_rules"][index]
    names = {rule["point_variant_id"], rule["point_decision_id"]}
    model["point_rules"] = [rule]
    model["compiled_point_rules"] = [source]
    model["compiled_point_channels"] = [item for item in model["compiled_point_channels"]
                                        if any(item.startswith(f"(: {name} ") for name in names)]
    model["active_point_rule_ids"] = [rule["id"]]
    model["pair_rules"] = []
    model["compiled_pair_rules"] = []
    model["active_pair_rule_ids"] = []
    payload = {key: value for key, value in model.items() if key != "model_sha256"}
    model["model_sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                                       ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    version = model["source_rule_version"]
    catalog = RuleArtifacts(store.dsn)
    catalog.initialize()
    model_file, rows_file = tmp_path / "model.json", tmp_path / "rows.json"
    model_file.write_text(json.dumps(model), encoding="utf-8")
    staged = subprocess.run([sys.executable, "-m", "recommendation.cli.publish_rule_artifact",
                             "--model", str(model_file), "--prepare", "--version", str(version)],
                            cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True, timeout=30)
    assert staged.returncode == 0, staged.stderr
    proposed = json.loads(staged.stdout)
    assert proposed["namespace"] == "rules:global" and proposed["facts"][0]["ruleStatus"] == "candidate"
    # Activation assigns the active row ID; here it is controlled test data.
    row = {**proposed["facts"][0], "id": "1", "namespace": "rules:global", "ruleStatus": "active"}
    # Mindplex stores STVs in PostgreSQL REAL columns.
    with psycopg.connect(store.dsn) as db:
        row["stvStrength"], row["stvConfidence"] = db.execute(
            "SELECT %s::real::double precision, %s::real::double precision",
            (row["stvStrength"], row["stvConfidence"])).fetchone()
    rows_file.write_text(json.dumps([row]), encoding="utf-8")
    published = subprocess.run([sys.executable, "-m", "recommendation.cli.publish_rule_artifact",
                                "--model", str(model_file), "--source-rows", str(rows_file), "--version", str(version)],
                               cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True, timeout=60,
                               env={**os.environ, "SCORER_DATABASE_URL": store.dsn, "SCORER_SERVICE_OWNER": "owner"})
    assert published.returncode == 0, published.stderr
    descriptor = json.loads(published.stdout)
    token = "control-service-test-token-32-bytes-long"
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(
        artifacts=catalog, receipts=store, owner="owner", token=token))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    request, _ = _request()
    request["scoring_policy_version"] = POLICY
    request["serializer_version"] = SERIALIZER
    request["input_policy_version"] = "history-by-recency.v1"
    request["hydration"]["history_content"]["post_interactions"] = []
    request["rule_library"] = {key: descriptor[key] for key in ("namespace", "version", "artifact_id", "sha256")}
    request["limits"] = {"execution_timeout_ms": 15000, "max_derivations": 20000}
    request["input_hash"] = scoring_input_hash(request)

    def send(body):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=20)
        try:
            connection.request("POST", "/v1/recommendation/score-slates", body=json.dumps(body), headers={
                "Authorization": "Bearer " + token, "Content-Type": "application/json",
                "Idempotency-Key": body["score_run_id"]})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()
    try:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        connection.request("GET", "/v1/recommendation/rule-libraries/" + descriptor["artifact_id"],
                           headers={"Authorization": "Bearer " + token})
        library = connection.getresponse()
        assert library.status == 200 and json.loads(library.read()) == descriptor
        connection.close()
        status, response = send(request)
        assert status == 200, response
        assert response["results"][0]["status"] == "proved"
        assert response["results"][0]["fired_rule_ids"] == [rule["id"]]
        assert response["results"][0]["proofs"][0]["fact_ids"] == ["2"]
        assert send(request) == (200, response)
        partial = json.loads(json.dumps(request))
        partial["score_run_id"] = "limited-history"
        partial["user_facts"].append(_fact("11", "user:7", "Evaluation", "user:7", "viewed", "post:9", 1, 1))
        partial["hydration"]["user"]["fact_count"] = 2
        partial["history_content_facts"] = [_fact("12", "content", "Inheritance", "post:9", None, "topic:3", 1, 1)]
        partial["hydration"]["history_content"].update(
            selected_post_ids=["9"], fact_count=2, selected_fact_count=1, selection_limited=True,
            post_interactions=[{"post_id": "9", "last_interaction_at": "2026-12-06T00:00:00Z"}])
        partial["input_hash"] = scoring_input_hash(partial)
        limited_status, limited_result = send(partial)
        assert limited_status == 200 and limited_result["results"][0]["status"] == "proved"
        changed = json.loads(json.dumps(request))
        changed["limits"]["execution_timeout_ms"] = 14000
        assert send(changed)[0] == 409
        limited = json.loads(json.dumps(request))
        limited["score_run_id"] = "budget-run"
        limited["limits"]["max_derivations"] = 0
        assert send(limited)[0] == 413
        assert send(limited)[0] == 413
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
