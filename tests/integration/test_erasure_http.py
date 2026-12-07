import http.client
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer

from recommendation.cli.scoring_control import handler_for
import pytest

from recommendation.integrations.scoring_receipts import ReaderDeleted, run_isolated_scoring
from recommendation.tests.integration.test_scoring_receipts import score_hangs_mark, store


def test_erasure_routes_and_reader_block(store):
    token = "control-service-test-token-32-bytes-long"
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(
        artifacts=None, receipts=store, owner="owner", token=token))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def request(method, path, body=None, authorized=True):
        headers = {"Authorization": "Bearer " + token} if authorized else {}
        if body is not None:
            headers["Content-Type"] = "application/json"
            headers["Idempotency-Key"] = body.get("score_run_id", "")
            body = json.dumps(body)
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    path = "/v1/recommendation/readers/7/erasure"
    try:
        assert request("GET", path, authorized=False)[0] == 401
        assert request("GET", path)[0] == 404
        assert request("PUT", path, {"contract_version": "bad"})[0] == 400
        status, erased = request("PUT", path, {"contract_version": "mindplex-reader-erasure.v1"})
        assert status == 200 and erased["state"] == "completed"
        assert erased["completed_at"] and erased["blocked_at"]
        assert request("GET", path) == (200, erased)
        assert request("PUT", path, {"contract_version": "mindplex-reader-erasure.v1"}) == (200, erased)
        status, failure = request("POST", "/v1/recommendation/score-slates",
                                  {"user_id": "7", "score_run_id": "new", "rule_library": {}})
        assert status == 410 and failure["error"]["code"] == "reader_erased"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_http_erasure_reports_purging_until_worker_stops(store, tmp_path):
    token = "control-service-test-token-32-bytes-long"
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(
        artifacts=None, receipts=store, owner="owner", token=token))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    marker = tmp_path / "active"
    task_request = {"score_run_id": "active", "user_id": "7", "marker": str(marker)}
    path = "/v1/recommendation/readers/7/erasure"
    def request(method, body=None):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            headers = {"Authorization": "Bearer " + token}
            if body is not None:
                headers["Content-Type"] = "application/json"
                body = json.dumps(body)
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(run_isolated_scoring, store, owner="owner", request=task_request,
                               score=score_hangs_mark, validate=lambda *_: None,
                               lease_ms=15000, remaining_ms=15000)
            until = time.monotonic() + 8
            while not marker.exists() and time.monotonic() < until:
                time.sleep(0.05)
            assert marker.exists()
            status, pending = request("PUT", {"contract_version": "mindplex-reader-erasure.v1"})
            assert status == 202 and pending["state"] == "purging"
            with pytest.raises(ReaderDeleted):
                task.result(timeout=5)
            status, complete = request("GET")
            assert status == 200 and complete["state"] == "completed"
            assert complete["deletion_id"] == pending["deletion_id"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
