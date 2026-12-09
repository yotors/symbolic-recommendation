"""Publish immutable rule libraries after source and native-model validation."""

from copy import deepcopy
import hashlib
import hmac
import json
import math
import re
import struct

import psycopg
from psycopg.types.json import Jsonb
import rfc8785

from .rule_hash import source_facts_hash

_TOKEN = re.compile(r"[A-Za-z0-9._:-]{1,200}\Z")
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_CTV_TAIL = re.compile(rf"\(CTV\s+\(STV\s+({_NUMBER})\s+({_NUMBER})\)\s+"
                       rf"\(STV\s+({_NUMBER})\s+({_NUMBER})\)\)\)\Z")


def _same_database_real(left, right):
    """Compare values as PostgreSQL REAL (IEEE 754 binary32)."""
    if any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1
           for value in (left, right)):
        return False
    return struct.pack("!f", left) == struct.pack("!f", right)


def _verify_sources(model, rows, version):
    """Require each active source row to contain its exact compiled rule.

    This version deliberately accepts only full named MeTTa statements in the
    source row's object; it must not infer a mapping from similarly named rules.
    """
    if model.get("source_rule_version") != version:
        raise ValueError("model and source rule versions differ")
    points, pairs = model.get("point_rules"), model.get("pair_rules")
    point_sources = model.get("compiled_point_rules")
    pair_sources = model.get("compiled_pair_rules")
    if (not isinstance(points, list) or not isinstance(pairs, list)
            or not isinstance(point_sources, list) or len(point_sources) != len(points)
            or not isinstance(pair_sources, list) or len(pair_sources) < len(pairs)):
        raise ValueError("invalid compiled model rules")
    expected = {}
    for rule, source, pair in [*(zip(points, point_sources, [False] * len(points))),
                               *(zip(pairs, pair_sources[:len(pairs)], [True] * len(pairs)))]:
        if not isinstance(rule, dict) or not isinstance(source, str):
            raise ValueError("invalid compiled rule")
        identifier = rule.get("variant_id") if pair else rule.get("id")
        strength = rule.get("proof_strength", rule.get("strength")) if pair else rule.get("strength")
        confidence = rule.get("proof_confidence", rule.get("confidence")) if pair else rule.get("confidence")
        if not isinstance(identifier, str) or not _TOKEN.fullmatch(identifier) or identifier in expected:
            raise ValueError("invalid or duplicate compiled rule ID")
        negative_strength = 0.5 if pair and "proof_strength" in rule else rule.get("negative_strength")
        negative_confidence = 0.0 if pair and "proof_strength" in rule else rule.get("negative_confidence")
        ctv = _CTV_TAIL.search(source)
        metadata = (strength, confidence, negative_strength, negative_confidence)
        if (not source.startswith(f"(: {identifier} ") or ctv is None
                or any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1
                       for value in metadata)
                or tuple(map(float, ctv.groups())) != tuple(map(float, metadata))):
            raise ValueError("compiled rule ID or CTV does not match its metadata")
        expected[identifier] = (source, strength, confidence)
    if len(expected) != len(rows):
        raise ValueError("source and compiled rule counts differ")
    for row in rows:
        actual = expected.pop(row["subject"], None)
        if (actual is None or actual[0] != row["object"]
                or not _same_database_real(actual[1], row["stvStrength"])
                or not _same_database_real(actual[2], row["stvConfidence"])):
            raise ValueError("source row does not match compiled rule and truth value")
    if expected:
        raise ValueError("compiled rules lack matching source rows")


def _validate_native_model(model):
    from .mindplex import MindplexScorer
    scorer = MindplexScorer(model)
    scorer.close()


def _verify_model_digest(model):
    payload = {key: value for key, value in model.items() if key != "model_sha256"}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                       ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    if not hmac.compare_digest(str(model.get("model_sha256", "")), digest):
        raise ValueError("model digest does not match its content")


def prepare_source_rows(model, *, version, source="recommendation-miner@v1"):
    """Prepare candidate rows; the backend assigns IDs on staging/activation."""
    if not isinstance(model, dict) or not isinstance(source, str) or not source:
        raise ValueError("invalid candidate rule metadata")
    points, pairs = model.get("point_rules"), model.get("pair_rules")
    point_sources, pair_sources = model.get("compiled_point_rules"), model.get("compiled_pair_rules")
    if not all(isinstance(value, list) for value in (points, pairs, point_sources, pair_sources)):
        raise ValueError("invalid model rules")
    if len(point_sources) != len(points) or len(pair_sources) < len(pairs) or not 1 <= len(points) + len(pairs) <= 1000:
        raise ValueError("invalid model source count")
    rows = []
    for rule, statement, pair in [*(zip(points, point_sources, [False] * len(points))),
                                  *(zip(pairs, pair_sources[:len(pairs)], [True] * len(pairs)))]:
        if not isinstance(rule, dict):
            raise ValueError("invalid model rule")
        rows.append({"linkType": "Implication", "subject": rule.get("variant_id") if pair else rule.get("id"),
                     "predicate": None, "object": statement,
                     "stvStrength": rule.get("proof_strength", rule.get("strength")) if pair else rule.get("strength"),
                     "stvConfidence": rule.get("proof_confidence", rule.get("confidence")) if pair else rule.get("confidence"),
                     "source": source, "ruleStatus": "candidate", "ruleVersion": version})
    _verify_sources(model, rows, version)
    _verify_model_digest(model)
    # Validate the row schema and STVs without claiming these temporary IDs
    # are the IDs the backend will assign during activation.
    checked = [{**row, "id": str(index), "namespace": "rules:global", "ruleStatus": "active"}
               for index, row in enumerate(rows, 1)]
    source_facts_hash(checked, version=version, count=len(checked))
    return rows


class RuleArtifacts:
    """Owner-scoped, immutable model packages in shared PostgreSQL."""

    def __init__(self, dsn):
        self.dsn = dsn

    def initialize(self):
        with psycopg.connect(self.dsn, connect_timeout=2) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS scoring_rule_artifacts (
                    owner_id text NOT NULL, artifact_id text NOT NULL,
                    descriptor jsonb NOT NULL, package jsonb NOT NULL,
                    PRIMARY KEY (owner_id, artifact_id)
                )
            """)

    @staticmethod
    def prepare(*, rows, version, model, serializer_version, scoring_policy_version,
                requires_history_content=True, provenance=None, bindings=None):
        """Build and validate a package without mutating durable storage."""
        if (not isinstance(model, dict) or not isinstance(rows, list)
                or not isinstance(serializer_version, str) or not _TOKEN.fullmatch(serializer_version)
                or not isinstance(scoring_policy_version, str) or not _TOKEN.fullmatch(scoring_policy_version)
                or requires_history_content is not True):
            raise ValueError("invalid artifact metadata")
        model, rows = deepcopy(model), deepcopy(rows)
        source_hash = source_facts_hash(rows, version=version, count=len(rows))
        _verify_sources(model, rows, version)
        _verify_model_digest(model)
        _validate_native_model(model)
        metadata = {"namespace": "rules:global", "version": version,
                    "source_facts_hash": source_hash, "rule_count": len(rows),
                    "rule_ids": sorted(row["subject"] for row in rows),
                    "requires_history_content": requires_history_content,
                    "contract_version": "mindplex-recommendation.v1",
                    "vocabulary_version": "mindplex-facts.v1",
                    "serializer_version": serializer_version,
                    "scoring_policy_version": scoring_policy_version}
        package = {"metadata": metadata, "model": model}
        if provenance is not None or bindings is not None:
            if not isinstance(provenance, dict) or not isinstance(bindings, list):
                raise ValueError("invalid publication provenance or bindings")
            package["provenance"] = deepcopy(provenance)
            package["bindings"] = deepcopy(bindings)
        sha = hashlib.sha256(rfc8785.dumps(package)).hexdigest()
        artifact_id = "sha256-" + sha
        descriptor = {**metadata, "artifact_id": artifact_id, "sha256": "sha256:" + sha, "status": "ready"}
        return descriptor, package

    @staticmethod
    def insert_prepared(db, *, owner, descriptor, package, enforce_version=False):
        """Atomically persist a verified package in the caller's transaction."""
        if not isinstance(owner, str) or not owner or not isinstance(package, dict):
            raise ValueError("invalid artifact owner or package")
        digest = "sha256:" + hashlib.sha256(rfc8785.dumps(package)).hexdigest()
        expected = {**package["metadata"], "artifact_id": "sha256-" + digest[7:],
                    "sha256": digest, "status": "ready"}
        if descriptor != expected:
            raise ValueError("artifact package digest mismatch")
        if enforce_version:
            version = descriptor["version"]
            db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (f"artifact:{owner}:{version}",))
            existing = db.execute("""SELECT artifact_id FROM scoring_rule_artifacts
                WHERE owner_id=%s AND descriptor->>'version'=%s""", (owner, str(version))).fetchall()
            if any(row[0] != descriptor["artifact_id"] for row in existing):
                raise ValueError("artifact_conflict")
        inserted = db.execute("""INSERT INTO scoring_rule_artifacts (owner_id,artifact_id,descriptor,package)
            VALUES (%s,%s,%s,%s) ON CONFLICT (owner_id,artifact_id) DO NOTHING RETURNING artifact_id""",
            (owner, descriptor["artifact_id"], Jsonb(descriptor), Jsonb(package))).fetchone()
        if not inserted:
            existing = db.execute("""SELECT descriptor,package FROM scoring_rule_artifacts
                WHERE owner_id=%s AND artifact_id=%s""", (owner,descriptor["artifact_id"])).fetchone()
            if not existing or existing[0] != descriptor or existing[1] != package:
                raise RuntimeError("stored artifact content mismatch")

    def publish(self, *, owner, rows, version, model, serializer_version,
                scoring_policy_version, requires_history_content=True):
        if not isinstance(owner, str) or not owner:
            raise ValueError("invalid artifact owner")
        descriptor, package = self.prepare(rows=rows, version=version, model=model,
            serializer_version=serializer_version, scoring_policy_version=scoring_policy_version,
            requires_history_content=requires_history_content)
        with psycopg.connect(self.dsn, connect_timeout=2) as db:
            self.insert_prepared(db, owner=owner, descriptor=descriptor, package=package)
        return descriptor

    def get(self, *, owner, artifact_id):
        if not isinstance(artifact_id, str) or not re.fullmatch(r"sha256-[0-9a-f]{64}", artifact_id):
            raise ValueError("invalid artifact ID")
        with psycopg.connect(self.dsn, connect_timeout=2) as db:
            row = db.execute("""
                SELECT descriptor, package FROM scoring_rule_artifacts
                WHERE owner_id = %s AND artifact_id = %s
            """, (owner, artifact_id)).fetchone()
        if row is None:
            return None
        descriptor, package = row
        digest = "sha256:" + hashlib.sha256(rfc8785.dumps(package)).hexdigest()
        expected = {**package["metadata"], "artifact_id": artifact_id, "sha256": digest, "status": "ready"}
        if (not hmac.compare_digest(digest, str(descriptor.get("sha256", "")))
                or artifact_id != "sha256-" + digest[7:] or descriptor != expected):
            raise RuntimeError("stored artifact digest mismatch")
        return descriptor, package["model"]
