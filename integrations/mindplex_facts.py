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


def history_workspace(*, statements, features, user_id, candidate_ids, history_ids,
                      user_facts, history_facts, needed_features=None, recent_history_ids=None):
    """Derive affinity from a complete, unambiguous selected view history.

    For recency inputs, recent_history_ids contains timestamped selections in
    newest-first order. None preserves the original legacy policy. A partial or mixed-action history is not a
    complete view history, so no aggregate is asserted in that case. The
    snapshot selection is bounded; these features describe that selection,
    not the reader's entire lifetime history.
    """
    result = list(statements)
    size_bytes = sum(len(statement.encode("utf-8")) for statement in result)
    def append(statement):
        nonlocal size_bytes
        size_bytes += len(statement.encode("utf-8"))
        if size_bytes > 2 * 1024 * 1024:
            raise ValueError("serialized history workspace exceeds limit")
        result.append(statement)
    needed = ({"long_affinity", "recent_affinity", "pair_long_affinity", "pair_recent_affinity"}
              if needed_features is None else set(needed_features))
    if not history_ids or not needed:
        return result
    views = {}
    topics = {}
    for fact in user_facts:
        if fact["predicate"] == "viewed" and fact["object"].startswith("post:"):
            views.setdefault(fact["object"][5:], []).append(fact)
    for fact in history_facts:
        if fact["linkType"] == "Inheritance" and fact["object"].startswith("topic:"):
            topics.setdefault(fact["subject"][5:], []).append(fact)
    if any(len(views.get(post, [])) != 1 or len(topics.get(post, [])) != 1
           for post in history_ids):
        return result
    quote = lambda value: json.dumps(value, ensure_ascii=False)
    def history_premises(selected):
        return [term for post in selected for term in (
            f'(Evaluation "viewed" {quote("user:" + user_id)} {quote("post:" + post)})',
            f'(Inheritance {quote("post:" + post)} {quote(topics[post][0]["object"])})')]

    recent = history_ids[:5] if recent_history_ids is None else recent_history_ids
    if not isinstance(recent, list) or len(recent) > 5 or not set(recent) <= set(history_ids):
        raise ValueError("invalid recent history selection")
    windows = [(name, window, selected) for name, window, selected in
               (("Long_Affinity", "long", history_ids), ("Recent_Affinity", "recent", recent))
               if selected and (name.lower() in needed or "pair_" + name.lower() in needed)]
    for _, window, selected in windows:
        append(f'(: (no_inverse selected_history_{window}) '
               f'(Implication (And {" ".join(history_premises(selected))}) (Viewed_History history_{window})) '
               '(CTV (STV 1.0 1.0) (STV 0.0 1.0)))')

    candidate_topics = {}
    for candidate in candidate_ids:
        values = [item for item in features.get(candidate, []) if item["predicate"] == "Topic"]
        if len(values) != 1:
            continue
        topic = quote(values[0]["value"])
        candidate_topics[candidate] = topic
        for name, window, selected in windows:
            if name.lower() not in needed:
                continue
            premises = [f'(Topic candidate_{candidate} {topic})', f'(Viewed_History history_{window})']
            labels = " ".join(quote(topics[post][0]["object"]) for post in selected)
            value = f'(recommendation-affinity {topic} (quote ({labels})))'
            append(
                f'(: (no_inverse history_{name}_{candidate}) '
                f'(Implication (And {" ".join(premises)}) '
                f'({name} candidate_{candidate} {value})) '
                '(CTV (STV 1.0 1.0) (STV 0.0 1.0)))'
            )
    for left in candidate_topics:
        for right in candidate_topics:
            if left == right:
                continue
            left_topic, right_topic = candidate_topics[left], candidate_topics[right]
            for name, window, selected in windows:
                if "pair_" + name.lower() not in needed:
                    continue
                labels = " ".join(quote(topics[post][0]["object"]) for post in selected)
                comparison = f'(recommendation-affinity-comparison {left_topic} {right_topic} (quote ({labels})))'
                premises = [f'(Topic candidate_{left} {left_topic})', f'(Topic candidate_{right} {right_topic})',
                            f'(Viewed_History history_{window})']
                append(
                    f'(: (no_inverse history_pair_{name}_{left}_{right}) '
                    f'(Implication (And {" ".join(premises)}) '
                    f'(Pair_{name} pair_{left}_{right} {comparison})) '
                    '(CTV (STV 1.0 1.0) (STV 0.0 1.0)))'
                )
    return result


def pair_workspace(candidate_ids, statements, features, needed_features=None):
    """Add native comparisons only when each candidate has one unambiguous label."""
    if (not isinstance(candidate_ids, list) or len(candidate_ids) > 50
            or any(not _id(value) for value in candidate_ids)
            or len(candidate_ids) != len(set(candidate_ids)) or not isinstance(statements, list)
            or not isinstance(features, dict)):
        raise ValueError("invalid pair workspace input")
    result = list(statements)
    size_bytes = sum(len(statement.encode("utf-8")) for statement in result)
    needed = ({"pair_same_topic", "pair_same_subcategory"} if needed_features is None
              else set(needed_features))
    for left in candidate_ids:
        for right in candidate_ids:
            if left == right:
                continue
            pair = f"pair_{left}_{right}"
            for predicate in ("Topic", "Subcategory"):
                if ("pair_same_topic" if predicate == "Topic" else "pair_same_subcategory") not in needed:
                    continue
                values = [{item["value"] for item in features.get(post, [])
                           if item["predicate"] == predicate} for post in (left, right)]
                if any(len(value) != 1 for value in values):
                    continue
                left_value, right_value = (json.dumps(next(iter(value)), ensure_ascii=False) for value in values)
                comparison = "Pair_Same_Topic" if predicate == "Topic" else "Pair_Same_Subcategory"
                statement = (
                    f'(: (no_inverse compare_{predicate}_{left}_{right}) '
                    f'(Implication (And ({predicate} candidate_{left} {left_value}) '
                    f'({predicate} candidate_{right} {right_value})) '
                    f'({comparison} {pair} (if (== {left_value} {right_value}) "same" "different"))) '
                    '(CTV (STV 1.0 1.0) (STV 0.0 1.0)))'
                )
                size_bytes += len(statement.encode("utf-8"))
                if size_bytes > 2 * 1024 * 1024:
                    raise ValueError("serialized pair workspace exceeds limit")
                result.append(statement)
    return result
