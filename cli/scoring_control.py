"""Authenticated rule-library reads and reader deletion for the scorer."""

import argparse
from functools import partial
import hmac
import json
import os
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import psycopg

from ..integrations.rule_artifacts import RuleArtifacts
from ..integrations.scoring_receipts import (ScoringReceipts, run_isolated_scoring, ReceiptConflict,
                                             ReceiptBusy, ReaderDeleted, LostLease, StoredFailure)
from ..integrations.scoring_contract import validate_slate
from ..integrations.grounded_rank import validate_grounded_model
from ..integrations.scoring_response import SUPPORTED_POLICIES, SERIALIZER, score_response, validate_response
from ..integrations.checked_query import ProofBudgetExceeded
from ..integrations.grounded_proofs import ProofSearchExhausted
from ..integrations.scoring_worker import WorkerFailure

_USER = re.compile(r"[1-9][0-9]*\Z")
_MAX_REQUEST_BYTES = 2 * 1024 * 1024
_ERASURE_PREFIX = "/v1/recommendation/readers/"
_ERASURE_SUFFIX = "/erasure"


def _erasure_user(path):
    if path.query or not path.path.startswith(_ERASURE_PREFIX) or not path.path.endswith(_ERASURE_SUFFIX):
        return None
    user = path.path[len(_ERASURE_PREFIX):-len(_ERASURE_SUFFIX)]
    return user if _USER.fullmatch(user) and len(user) <= 19 and int(user) <= 9223372036854775807 else None


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _nonfinite(_value):
    raise ValueError("non-finite JSON number")


def handler_for(*, artifacts, receipts, owner, token):
    if (not isinstance(token, str) or len(token.encode()) < 32 or not owner
            or any(character in token for character in "\r\n")):
        raise ValueError("stable owner and bearer token of at least 32 bytes are required")

    capacity = threading.BoundedSemaphore(1)

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(20)

        def log_message(self, *_args):
            pass

        def send_json(self, status, payload):
            data = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def authorized(self):
            supplied = self.headers.get("Authorization", "")
            if not hmac.compare_digest(supplied.encode(), f"Bearer {token}".encode()):
                self.send_error_json(401, "unauthorized", "Authentication failed")
                return False
            return True

        def send_error_json(self, status, code, message):
            request_id = self.headers.get("X-Request-ID", "")
            if not re.fullmatch(r"[A-Za-z0-9._:-]{1,200}", request_id):
                request_id = uuid.uuid4().hex
            self.send_json(status, {"error": {"code": code, "message": message, "request_id": request_id}})

        def do_GET(self):
            if not self.authorized():
                return
            prefix = "/v1/recommendation/rule-libraries/"
            path = urlsplit(self.path)
            if path.path.startswith(_ERASURE_PREFIX):
                user = _erasure_user(path)
                if user is None:
                    return self.send_error_json(400, "invalid_user_id", "Invalid reader ID")
                try:
                    result = receipts.get_erasure(owner=owner, user_id=user)
                except (psycopg.Error, RuntimeError):
                    return self.send_error_json(503, "database_unavailable", "Erasure storage unavailable")
                if result is None:
                    return self.send_error_json(404, "erasure_not_found", "Erasure not found")
                return self.send_json(200, result)
            if path.query or not path.path.startswith(prefix):
                return self.send_error_json(404, "not_found", "Rule library not found")
            try:
                result = artifacts.get(owner=owner, artifact_id=path.path[len(prefix):])
            except ValueError:
                return self.send_error_json(400, "invalid_artifact_id", "Invalid rule library ID")
            except (psycopg.Error, RuntimeError):
                return self.send_error_json(503, "rule_library_unavailable", "Rule library unavailable")
            if result is None:
                return self.send_error_json(404, "not_found", "Rule library not found")
            if (result[0].get("scoring_policy_version") not in SUPPORTED_POLICIES
                    or result[0].get("serializer_version") != SERIALIZER):
                return self.send_error_json(503, "rule_library_unavailable", "Rule library is not supported by this service")
            try:
                validate_grounded_model(result[1])
            except ValueError:
                return self.send_error_json(503, "rule_library_unavailable", "Rule library features are not supported by this service")
            self.send_json(200, result[0])

        def do_PUT(self):
            if not self.authorized():
                return
            user = _erasure_user(urlsplit(self.path))
            if user is None:
                return self.send_error_json(404, "not_found", "Endpoint not found")
            if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
                return self.send_error_json(400, "request_validation_failed", "JSON content type required")
            try:
                length = int(self.headers.get("Content-Length", ""))
                if not 1 <= length <= 1024:
                    raise ValueError("invalid request size")
                body = json.loads(self.rfile.read(length), object_pairs_hook=_object, parse_constant=_nonfinite)
                if body != {"contract_version": "mindplex-reader-erasure.v1"}:
                    raise ValueError("invalid erasure request")
                result = receipts.start_erasure(owner=owner, user_id=user)
            except (ValueError, TypeError, UnicodeDecodeError):
                return self.send_error_json(400, "request_validation_failed", "Invalid erasure request")
            except (psycopg.Error, RuntimeError):
                return self.send_error_json(503, "database_unavailable", "Erasure storage unavailable")
            self.send_json(200 if result["state"] == "completed" else 202, result)

        def do_DELETE(self):
            if not self.authorized():
                return
            prefix = "/v1/recommendation/users/"
            path = urlsplit(self.path)
            user = path.path[len(prefix):] if path.path.startswith(prefix) else ""
            if (path.query or not _USER.fullmatch(user) or len(user) > 19
                    or int(user) > 9223372036854775807):
                return self.send_error_json(400, "invalid_user_id", "Invalid reader ID")
            try:
                receipts.delete_reader(owner=owner, user_id=user)
            except (psycopg.Error, RuntimeError):
                return self.send_error_json(503, "database_unavailable", "Deletion storage unavailable")
            self.send_json(200, {"status": "deleted", "user_id": user})

        def do_POST(self):
            started = time.monotonic()
            if not self.authorized():
                return
            if self.path != "/v1/recommendation/score-slates":
                return self.send_error_json(404, "not_found", "Endpoint not found")
            if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
                return self.send_error_json(400, "request_validation_failed", "JSON content type required")
            try:
                length = int(self.headers.get("Content-Length", ""))
                if length < 1:
                    raise ValueError("missing request body")
                if length > _MAX_REQUEST_BYTES:
                    return self.send_error_json(413, "request_too_large", "Request exceeds size limit")
                request = json.loads(self.rfile.read(length), object_pairs_hook=_object, parse_constant=_nonfinite)
                if (not isinstance(request, dict) or not isinstance(request.get("rule_library"), dict)
                        or self.headers.get("Idempotency-Key") != request.get("score_run_id")):
                    raise ValueError("invalid request identity")
                user = request.get("user_id")
                if not isinstance(user, str) or not _USER.fullmatch(user) or len(user) > 19 or int(user) > 9223372036854775807:
                    raise ValueError("invalid reader ID")
                receipts.ensure_reader_active(owner=owner, user_id=user)
                artifact = artifacts.get(owner=owner, artifact_id=request["rule_library"].get("artifact_id"))
                if artifact is None:
                    return self.send_error_json(503, "rule_library_unavailable", "Rule library unavailable")
                validate_slate(request, artifact[0])
            except ReaderDeleted:
                return self.send_error_json(410, "reader_erased", "Reader has been erased")
            except (ValueError, TypeError, UnicodeDecodeError, OverflowError):
                return self.send_error_json(400, "request_validation_failed", "Invalid scoring request")
            except (psycopg.Error, RuntimeError):
                return self.send_error_json(503, "rule_library_unavailable", "Rule library unavailable")
            if request["scoring_policy_version"] not in SUPPORTED_POLICIES or request["serializer_version"] != SERIALIZER:
                return self.send_error_json(422, "reasoning_failed", "Unsupported scoring policy or serializer")
            try:
                validate_grounded_model(artifact[1])
            except ValueError:
                return self.send_error_json(503, "rule_library_unavailable", "Rule library features are not supported by this service")
            if not capacity.acquire(blocking=False):
                return self.send_error_json(429, "capacity_exceeded", "Scoring capacity is occupied")
            try:
                remaining = int(request["limits"]["execution_timeout_ms"] - (time.monotonic() - started) * 1000)
                if remaining < 1:
                    raise TimeoutError("deadline expired before scoring")
                descriptor, model = artifact
                score = partial(score_response, descriptor=descriptor, model=model)
                validate = partial(validate_response, descriptor=descriptor)
                response = run_isolated_scoring(receipts, owner=owner, request=request, score=score,
                                                validate=validate, lease_ms=remaining, remaining_ms=remaining,
                                                operation_started=started)
                self.send_json(200, response)
            except ReceiptConflict:
                self.send_error_json(409, "idempotency_conflict", "Run ID belongs to a different operation")
            except ReceiptBusy:
                self.send_error_json(429, "operation_in_progress", "Operation is already running")
            except ReaderDeleted:
                self.send_error_json(410, "reader_erased", "Reader has been erased")
            except (ProofBudgetExceeded, ProofSearchExhausted):
                self.send_error_json(413, "limit_exceeded", "Proof search budget exhausted")
            except TimeoutError:
                self.send_error_json(504, "reasoning_timeout", "Scoring deadline expired")
            except StoredFailure as error:
                code = error.failure.get("code", "reasoning_failed")
                self.send_error_json(413 if code == "limit_exceeded" else 422, code, "Previous scoring attempt failed")
            except (psycopg.Error, LostLease):
                self.send_error_json(503, "database_unavailable", "Scoring storage is unavailable")
            except (WorkerFailure, ValueError, RuntimeError):
                self.send_error_json(422, "reasoning_failed", "Scoring could not complete")
            finally:
                capacity.release()

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7072)
    args = parser.parse_args()
    dsn = os.environ.get("SCORER_DATABASE_URL", "")
    token = os.environ.get("SCORER_SERVICE_TOKEN", "")
    owner = os.environ.get("SCORER_SERVICE_OWNER", "")
    if not dsn or not 1 <= args.port <= 65535:
        parser.error("SCORER_DATABASE_URL and a valid port are required")
    try:
        deletion_key = bytes.fromhex(os.environ.get("SCORER_DELETION_KEY_HEX", ""))
        receipts = ScoringReceipts(dsn, deletion_key=deletion_key)
        artifacts = RuleArtifacts(dsn)
        handler = handler_for(artifacts=artifacts, receipts=receipts, owner=owner, token=token)
    except ValueError as error:
        parser.error(str(error))
    receipts.initialize()
    artifacts.initialize()
    server = ThreadingHTTPServer((args.host, args.port), handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
