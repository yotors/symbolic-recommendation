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
from ..integrations.publication_jobs import PublicationJobs, JobBusy, JobConflict
from ..integrations.publication_service import JobDispatcher, validate_build
from ..integrations.counted_mining import (InsufficientLabelledData, validate_request as validate_mining_request)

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


def handler_for(*, artifacts, receipts, owner, token, jobs=None, publication_token=None, mining_template=None,
                signing_key=None, job_memory_mb=4096):
    if (not isinstance(token, str) or len(token.encode()) < 32 or not owner
            or any(character in token for character in "\r\n")):
        raise ValueError("stable owner and bearer token of at least 32 bytes are required")

    if jobs is not None and (not isinstance(publication_token, str) or len(publication_token.encode()) < 32
            or any(character in publication_token for character in "\r\n")
            or hmac.compare_digest(publication_token.encode(), token.encode()) or not isinstance(mining_template, dict)
            or not isinstance(signing_key, bytes) or len(signing_key) < 32
            or type(job_memory_mb) is not int or not 512 <= job_memory_mb <= 16384):
        raise ValueError("publication requires a separate token, frozen template and shared signing key")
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

        def authorized(self, *, publication=False):
            supplied = self.headers.get("Authorization", "")
            required = publication_token if publication and jobs is not None else token
            if not hmac.compare_digest(supplied.encode(), f"Bearer {required}".encode()):
                self.send_error_json(401, "unauthorized", "Authentication failed")
                return False
            return True

        def send_error_json(self, status, code, message):
            request_id = self.headers.get("X-Request-ID", "")
            if not re.fullmatch(r"[A-Za-z0-9._:-]{1,200}", request_id):
                request_id = uuid.uuid4().hex
            self.send_json(status, {"error": {"code": code, "message": message, "request_id": request_id}})

        @staticmethod
        def job_path(path):
            for prefix, kind in (("/v1/recommendation/mining-jobs/", "mining"),
                                 ("/v1/recommendation/rule-library-builds/", "build")):
                if path.path.startswith(prefix) and not path.query:
                    return kind, path.path[len(prefix):]
            return None

        def job_response(self, kind, job_id, view):
            state = view["state"]
            if state == "cancelled":
                return {"contract_version":"mindplex-mining.v1", "mining_run_id":job_id,
                        "state":"cancelled", "result":None, "error":None}
            identity = view["identity"] or {}
            if kind == "mining":
                return {**identity, "state":"running" if state == "cancelling" else state,
                        "deadline_at":view["deadline_at"], "result":view["result"], "error":view["error"]}
            return {**identity, "state":state, "deadline_at":view["deadline_at"],
                    "descriptor":view["result"], "error":view["error"]}

        def read_job(self, kind, job_id):
            if jobs is None:
                return self.send_error_json(503, "capacity_exceeded", "Job service is not configured")
            try:
                view = jobs.get(owner=owner, kind=kind, job_id=job_id)
            except ValueError:
                return self.send_error_json(400, "request_validation_failed", "Invalid job ID")
            except (psycopg.Error, RuntimeError):
                return self.send_error_json(503, "database_unavailable", "Job storage unavailable")
            if view is None:
                return self.send_error_json(404, "not_found", "Job not found")
            return self.send_json(200, self.job_response(kind, job_id, view))

        def submit_job(self, kind):
            if jobs is None:
                return self.send_error_json(503, "capacity_exceeded", "Job service is not configured")
            if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
                return self.send_error_json(400, "request_validation_failed", "JSON content type required")
            try:
                length = int(self.headers.get("Content-Length", ""))
                if length > _MAX_REQUEST_BYTES:
                    return self.send_error_json(413, "request_too_large", "Request exceeds size limit")
                if length < 1:
                    raise ValueError("empty body")
                request = json.loads(self.rfile.read(length), object_pairs_hook=_object, parse_constant=_nonfinite)
                if kind == "mining":
                    validate_mining_request(request)
                    job_id = request["mining_run_id"]
                else:
                    validate_build(request, signing_key, owner)
                    job_id = request["publication_id"]
                if self.headers.get("Idempotency-Key") != job_id:
                    raise ValueError("idempotency key mismatch")
                view = jobs.submit(owner=owner,kind=kind,job_id=job_id,request=request,
                                   duration_ms=request["limits"]["max_duration_ms"],
                                   context={"memory_mb":job_memory_mb, **({"template":mining_template}
                                           if kind == "mining" else {})})
            except InsufficientLabelledData:
                return self.send_error_json(422, "insufficient_labelled_data", "Insufficient labelled data")
            except JobConflict:
                return self.send_error_json(409, "idempotency_conflict", "Job ID belongs to another request")
            except JobBusy:
                return self.send_error_json(429, "capacity_exceeded", "Job admission capacity occupied")
            except (ValueError, TypeError, KeyError, UnicodeDecodeError, OverflowError):
                return self.send_error_json(400, "request_validation_failed", "Invalid job request")
            except (psycopg.Error, RuntimeError):
                return self.send_error_json(503, "database_unavailable", "Job storage unavailable")
            status = 202 if view["state"] in ("queued", "running", "cancelling") else 200
            return self.send_json(status, self.job_response(kind, job_id, view))

        def do_GET(self):
            job = self.job_path(urlsplit(self.path))
            if not self.authorized(publication=job is not None):
                return
            if job is not None:
                return self.read_job(*job)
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
            job = self.job_path(urlsplit(self.path))
            if not self.authorized(publication=job is not None):
                return
            if job is not None:
                if job[0] != "mining":
                    return self.send_error_json(404, "not_found", "Endpoint not found")
                if jobs is None:
                    return self.send_error_json(503, "capacity_exceeded", "Job service is not configured")
                try:
                    state = jobs.cancel(owner=owner, job_id=job[1])
                    deadline = time.monotonic() + 3
                    while state == "cancelling" and time.monotonic() < deadline:
                        time.sleep(.05)
                        state = jobs.get(owner=owner,kind="mining",job_id=job[1])["state"]
                    if state != "cancelled":
                        return self.send_error_json(503, "operation_in_progress", "Worker cleanup is pending")
                    return self.send_json(200, self.job_response("mining",job[1],{"state":"cancelled"}))
                except ValueError:
                    return self.send_error_json(400, "request_validation_failed", "Invalid job ID")
                except (psycopg.Error, RuntimeError):
                    return self.send_error_json(503, "database_unavailable", "Job storage unavailable")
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
            job_kind = {"/v1/recommendation/mining-jobs":"mining",
                        "/v1/recommendation/rule-library-builds":"build"}.get(self.path)
            if not self.authorized(publication=job_kind is not None):
                return
            if job_kind is not None:
                return self.submit_job(job_kind)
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
        publication_settings = [os.environ.get(name, "") for name in
            ("SCORER_MINING_TEMPLATE", "SCORER_PUBLISH_TOKEN", "SCORER_BUNDLE_SIGNING_KEY_HEX")]
        jobs = dispatcher = None
        extra = {}
        if any(publication_settings):
            if not all(publication_settings):
                raise ValueError("publication configuration is incomplete")
            from pathlib import Path
            from ..integrations.rule_artifacts import _verify_model_digest
            path, publication_token, key_hex = publication_settings
            template_path = Path(path)
            if template_path.stat().st_size > 16 * 1024 * 1024:
                raise ValueError("mining template exceeds size limit")
            template = json.loads(template_path.read_text(encoding="utf-8"), object_pairs_hook=_object, parse_constant=_nonfinite)
            _verify_model_digest(template)
            signing_key = bytes.fromhex(key_hex)
            memory_mb = int(os.environ.get("SCORER_JOB_ADDRESS_SPACE_MB", "4096"))
            jobs = PublicationJobs(dsn)
            dispatcher = JobDispatcher(jobs, owner=owner, signing_key=signing_key, memory_mb=memory_mb)
            extra = {"jobs":jobs, "publication_token":publication_token,
                     "mining_template":template, "signing_key":signing_key, "job_memory_mb":memory_mb}
        handler = handler_for(artifacts=artifacts, receipts=receipts, owner=owner, token=token, **extra)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    receipts.initialize()
    artifacts.initialize()
    if jobs is not None:
        jobs.initialize()
    server = ThreadingHTTPServer((args.host, args.port), handler)
    if dispatcher is not None:
        dispatcher.start()
    try:
        server.serve_forever()
    finally:
        server.server_close()
        if dispatcher is not None:
            dispatcher.stop()


if __name__ == "__main__":
    main()
