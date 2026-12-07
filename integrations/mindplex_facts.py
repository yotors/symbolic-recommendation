"""Validate and serialize scoped Mindplex v1 facts for PeTTaChainer."""

import json
import math
import re

_FACT_FIELDS = {"id", "namespace", "linkType", "subject", "predicate", "object",
                "stvStrength", "stvConfidence", "source", "ruleStatus", "ruleVersion"}
_ACTIONS = {"viewed", "shared", "liked", "disliked", "saved", "skipped", "completed",
            "substantially_consumed", "partially_consumed", "bounced"}
_SUMMARIES = {"open_rate", "completion_rate", "like_rate", "dislike_rate", "save_rate", "share_rate", "skip_rate"}


def _id(value):
    return (isinstance(value, str) and re.fullmatch(r"[1-9][0-9]{0,18}", value)
            and int(value) <= 9223372036854775807)


def _label(value):
    kind, separator, name = value.partition(":")
    return bool(separator and ((kind in {"topic", "category"} and _id(name))
                or (kind == "format" and name) or (kind == "length" and name in {"short", "medium", "long"})))


def serialize_facts(*, user_id, candidate_ids, history_ids, user_facts, candidate_facts, history_facts):
    """Return named assertions with input STVs; reject incomplete or foreign scopes."""
    if (not _id(user_id) or not isinstance(candidate_ids, list) or not 1 <= len(candidate_ids) <= 50
            or not isinstance(history_ids, list) or len(history_ids) > 50
            or any(not _id(value) for value in candidate_ids + history_ids)
            or len(set(candidate_ids)) != len(candidate_ids) or len(set(history_ids)) != len(history_ids)
            or set(candidate_ids) & set(history_ids)):
        raise ValueError("invalid reader or post scope")
    if (not all(isinstance(group, list) for group in (user_facts, candidate_facts, history_facts))
            or len(user_facts) > 500 or len(candidate_facts) + len(history_facts) > 2000):
        raise ValueError("fact input exceeds limits")
    assertions, seen = [], set()
    reader = "user:" + user_id
    for group, scope in ((user_facts, None), (candidate_facts, set(candidate_ids)),
                         (history_facts, set(history_ids))):
        for fact in group:
            if not isinstance(fact, dict) or fact.keys() != _FACT_FIELDS or not _id(fact["id"]) or fact["id"] in seen:
                raise ValueError("invalid or duplicate fact")
            seen.add(fact["id"])
            for key in ("namespace", "linkType", "subject", "object", "source"):
                value = fact[key]
                if (not isinstance(value, str) or not 1 <= len(value) <= 1024
                        or any(ord(character) < 32 or 0xD800 <= ord(character) <= 0xDFFF for character in value)):
                    raise ValueError("invalid fact text")
            if fact["ruleStatus"] is not None or fact["ruleVersion"] is not None:
                raise ValueError("rule supplied as an input fact")
            for key in ("stvStrength", "stvConfidence"):
                value = fact[key]
                if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError("invalid input truth value")
            link, predicate, subject, obj = fact["linkType"], fact["predicate"], fact["subject"], fact["object"]
            if scope is None:
                if fact["namespace"] != reader or subject != reader or link != "Evaluation" or not isinstance(predicate, str):
                    raise ValueError("reader fact outside scope")
                if (predicate in _ACTIONS and (not obj.startswith("post:") or not _id(obj[5:]))) or (
                    predicate in _SUMMARIES and not _label(obj)
                ) or predicate not in _ACTIONS | _SUMMARIES:
                    raise ValueError("unsupported reader fact")
            else:
                if (fact["namespace"] != "content" or not subject.startswith("post:")
                        or subject[5:] not in scope):
                    raise ValueError("content fact outside scope")
                if not ((link == "Inheritance" and predicate is None and _label(obj))
                        or (link == "Evaluation" and predicate == "authored_by"
                            and obj.startswith("user:") and _id(obj[5:]))):
                    raise ValueError("unsupported content fact")
            quote = lambda value: json.dumps(value, ensure_ascii=False)
            body = (f"(Inheritance {quote(subject)} {quote(obj)})" if link == "Inheritance" else
                    f"(Evaluation {quote(predicate)} {quote(subject)} {quote(obj)})")
            assertions.append(f'(: input_fact_{fact["id"]} {body} '
                              f'(STV {fact["stvStrength"]} {fact["stvConfidence"]}))')
    return assertions


def candidate_workspace(**inputs):
    """Ground directly observed candidate labels using PeTTa implications.

    The returned mapping identifies the input row supporting each label. It
    contains only direct categorical observations; it does not claim that an
    aggregate history feature or a pairwise decision has been derived.
    """
    statements = serialize_facts(**inputs)
    features = {}
    predicates = {"topic": "Topic", "category": "Subcategory", "format": "Format"}
    for fact in inputs["candidate_facts"]:
        if fact["linkType"] != "Inheritance":
            continue
        kind, _, value = fact["object"].partition(":")
        if kind not in predicates:
            continue
        post_id = fact["subject"][5:]
        case = "candidate_" + post_id
        feature_value = value if kind == "format" else fact["object"]
        quote = lambda value: json.dumps(value, ensure_ascii=False)
        body = (f'(Inheritance {quote(fact["subject"])} {quote(fact["object"])})')
        conclusion = f'({predicates[kind]} {case} {quote(feature_value)})'
        statements.append(
            f'(: (no_inverse project_fact_{fact["id"]}) (Implication {body} {conclusion}) '
            '(CTV (STV 1.0 1.0) (STV 0.0 1.0)))'
        )
        features.setdefault(post_id, []).append({"predicate": predicates[kind],
                                                "value": feature_value, "fact_id": fact["id"]})
    return statements, features


def pair_workspace(candidate_ids, statements, features):
    """Add native comparisons only when each candidate has one unambiguous label."""
    if (not isinstance(candidate_ids, list) or len(candidate_ids) > 50
            or any(not _id(value) for value in candidate_ids)
            or len(candidate_ids) != len(set(candidate_ids)) or not isinstance(statements, list)
            or not isinstance(features, dict)):
        raise ValueError("invalid pair workspace input")
    result = list(statements)
    for left in candidate_ids:
        for right in candidate_ids:
            if left == right:
                continue
            pair = f"pair_{left}_{right}"
            for predicate in ("Topic", "Subcategory"):
                values = [{item["value"] for item in features.get(post, [])
                           if item["predicate"] == predicate} for post in (left, right)]
                if any(len(value) != 1 for value in values):
                    continue
                left_value, right_value = (json.dumps(next(iter(value)), ensure_ascii=False) for value in values)
                comparison = "Pair_Same_Topic" if predicate == "Topic" else "Pair_Same_Subcategory"
                result.append(
                    f'(: (no_inverse compare_{predicate}_{left}_{right}) '
                    f'(Implication (And ({predicate} candidate_{left} {left_value}) '
                    f'({predicate} candidate_{right} {right_value})) '
                    f'({comparison} {pair} (if (== {left_value} {right_value}) "same" "different"))) '
                    '(CTV (STV 1.0 1.0) (STV 0.0 1.0)))'
                )
    return result
