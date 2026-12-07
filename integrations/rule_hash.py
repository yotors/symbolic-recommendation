"""Canonical identities for the Mindplex scoring contract."""

import hashlib
import math
import re
from copy import deepcopy

import rfc8785

_FIELDS = frozenset({
    "id", "namespace", "linkType", "subject", "predicate", "object",
    "ruleStatus", "ruleVersion", "stvStrength", "stvConfidence", "source",
})


def operation_hash(request):
    """Fingerprint the complete operation; array order remains significant."""
    return "sha256:" + hashlib.sha256(rfc8785.dumps(request)).hexdigest()


def scoring_input_hash(request):
    """Hash normalized reasoning input, excluding operation identity and limits."""
    if not isinstance(request, dict):
        raise ValueError("invalid scoring request")
    normalized = deepcopy(request)
    for key in ("score_run_id", "input_snapshot_id", "limits", "input_hash"):
        normalized.pop(key, None)
    try:
        candidates = normalized["candidate_post_ids"]
        if not isinstance(candidates, list) or any(not isinstance(value, str) or not re.fullmatch(r"[1-9][0-9]{0,18}", value) or int(value) > 9223372036854775807 for value in candidates):
            raise ValueError("invalid candidate IDs")
        if len(candidates) != len(set(candidates)):
            raise ValueError("duplicate candidate IDs")
        normalized["candidate_post_ids"] = sorted(candidates, key=int)
        seen = set()
        for key in ("user_facts", "candidate_content_facts", "history_content_facts"):
            facts = normalized[key]
            if not isinstance(facts, list):
                raise ValueError("invalid fact array")
            for fact in facts:
                value = fact["id"]
                if (not isinstance(value, str) or not re.fullmatch(r"[1-9][0-9]{0,18}", value)
                        or int(value) > 9223372036854775807 or value in seen):
                    raise ValueError("invalid or duplicate fact ID")
                seen.add(value)
            normalized[key] = sorted(facts, key=lambda fact: int(fact["id"]))
    except (KeyError, TypeError) as error:
        raise ValueError("missing or malformed scoring input") from error
    return operation_hash(normalized)


def source_facts_hash(rows, *, version, count):
    """Hash a complete active global rule library using mindplex-rule-source-hash.v1."""
    if (type(version) is not int or not 1 <= version <= 2_147_483_647
            or type(count) is not int or not 1 <= count <= 1000
            or not isinstance(rows, list) or len(rows) != count):
        raise ValueError("invalid rule version or count")
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or row.keys() != _FIELDS:
            raise ValueError("invalid rule row fields")
        identifier = row["id"]
        if (not isinstance(identifier, str) or not re.fullmatch(r"[1-9][0-9]*", identifier)
                or int(identifier) > 9_223_372_036_854_775_807 or identifier in ids):
            raise ValueError("invalid or duplicate rule id")
        ids.add(identifier)
        if (row["namespace"] != "rules:global" or row["linkType"] != "Implication"
                or row["predicate"] is not None or row["ruleStatus"] != "active"
                or type(row["ruleVersion"]) not in (int, float) or row["ruleVersion"] != version):
            raise ValueError("invalid global rule")
        for field in ("subject", "object", "source"):
            if not isinstance(row[field], str) or not row[field]:
                raise ValueError("invalid rule text")
        for field in ("stvStrength", "stvConfidence"):
            value = row[field]
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("invalid rule truth value")
    ordered = sorted(rows, key=lambda row: int(row["id"]))
    return "sha256:" + hashlib.sha256(rfc8785.dumps(ordered)).hexdigest()
