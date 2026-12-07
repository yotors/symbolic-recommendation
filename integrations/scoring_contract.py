"""Validate the Mindplex v1 scoring request before native execution."""

from datetime import datetime, timedelta
import hmac
import re

from .mindplex_facts import candidate_workspace, history_workspace
from .rule_hash import scoring_input_hash

_TOKEN = re.compile(r"[A-Za-z0-9._:-]{1,200}\Z")
_HASH = re.compile(r"sha256:[0-9a-f]{64}\Z")
_FIELDS = {"contract_version", "score_run_id", "user_id", "input_snapshot_id", "input_hash",
           "vocabulary_version", "serializer_version", "scoring_policy_version", "input_policy_version",
           "rule_library", "hydration", "candidate_post_ids", "user_facts", "candidate_content_facts",
           "history_content_facts", "limits"}
_READ = {"query_version", "watermark", "data_watermark", "fact_count", "truncated"}


def _timestamp(value):
    if not isinstance(value, str) or not re.match(r"\d{4}-\d{2}-\d{2}T", value):
        return False
    try:
        instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return instant.tzinfo is not None and instant.utcoffset() == timedelta(0)
    except ValueError:
        return False


def _read(value, *, expected, complete, extra=frozenset(), allow_selection=False):
    if not isinstance(value, dict) or value.keys() != _READ | extra:
        raise ValueError("invalid hydration metadata")
    if (not isinstance(value["query_version"], str) or not value["query_version"]
            or not _timestamp(value["watermark"]) or type(value["fact_count"]) is not int
            or not 0 <= value["fact_count"] <= 2**53 - 1
            or (value["fact_count"] < expected if allow_selection else value["fact_count"] != expected)
            or type(value["truncated"]) is not bool
            or (complete and value["truncated"])):
        raise ValueError("invalid or truncated hydration")
    watermark = value["data_watermark"]
    if watermark is not None and (not isinstance(watermark, str) or not re.fullmatch(r"[1-9][0-9]{0,18}", watermark)
                                  or int(watermark) > 9223372036854775807):
        raise ValueError("invalid data watermark")


def validate_slate(request, descriptor, *, needed_features=frozenset()):
    """Return the grounded input workspace after rejecting invalid v1 input."""
    if not isinstance(request, dict) or request.keys() != _FIELDS or not isinstance(descriptor, dict):
        raise ValueError("invalid request fields")
    for field in ("score_run_id", "input_snapshot_id", "serializer_version", "scoring_policy_version"):
        value = request[field]
        if not isinstance(value, str) or not _TOKEN.fullmatch(value):
            raise ValueError("invalid request identifier")
    if (request["contract_version"] != "mindplex-recommendation.v1"
            or request["vocabulary_version"] != "mindplex-facts.v1"
            or request["input_policy_version"] not in {"history-by-post-id.v1", "history-by-recency.v1"}):
        raise ValueError("unsupported contract or vocabulary")
    for key in ("contract_version", "vocabulary_version", "serializer_version", "scoring_policy_version"):
        if descriptor.get(key) != request[key]:
            raise ValueError("artifact compatibility mismatch")
    library = request["rule_library"]
    if (not isinstance(library, dict) or library.keys() != {"namespace", "version", "artifact_id", "sha256"}
            or descriptor.get("status") != "ready"
            or library["namespace"] != "rules:global" or type(library["version"]) is not int
            or not 1 <= library["version"] <= 2147483647
            or not isinstance(library["artifact_id"], str) or not _TOKEN.fullmatch(library["artifact_id"])
            or library["artifact_id"] in {".", ".."}
            or not isinstance(library["sha256"], str) or not _HASH.fullmatch(library["sha256"])
            or type(descriptor.get("requires_history_content")) is not bool
            or type(descriptor.get("rule_count")) is not int or not 1 <= descriptor["rule_count"] <= 1000
            or any(library[key] != descriptor.get(key) for key in library)):
        raise ValueError("rule library mismatch")
    if (not isinstance(request["input_hash"], str) or not _HASH.fullmatch(request["input_hash"])
            or not hmac.compare_digest(request["input_hash"], scoring_input_hash(request))):
        raise ValueError("input hash mismatch")
    limits = request["limits"]
    if (not isinstance(limits, dict) or limits.keys() != {"execution_timeout_ms", "max_derivations"}
            or type(limits["execution_timeout_ms"]) is not int or not 1 <= limits["execution_timeout_ms"] <= 15000
            or type(limits["max_derivations"]) is not int or not 0 <= limits["max_derivations"] <= 20000):
        raise ValueError("invalid execution limits")
    hydration = request["hydration"]
    if not isinstance(hydration, dict) or hydration.keys() != {"user", "candidate_content", "history_content", "rules", "candidates"}:
        raise ValueError("invalid hydration metadata")
    _read(hydration["user"], expected=len(request["user_facts"]), complete=True)
    _read(hydration["candidate_content"], expected=len(request["candidate_content_facts"]), complete=True)
    _read(hydration["rules"], expected=descriptor.get("rule_count"), complete=True)
    selected = hydration["candidates"]
    if (not isinstance(selected, dict) or selected.keys() != {"query_version", "selected_at"}
            or not isinstance(selected["query_version"], str) or not selected["query_version"]
            or not _timestamp(selected["selected_at"])):
        raise ValueError("invalid candidate snapshot")
    history = hydration["history_content"]
    recency = request["input_policy_version"] == "history-by-recency.v1"
    extra = {"selected_fact_count", "selected_post_ids", "omitted_post_ids", "selection_limited"}
    _read(history, expected=len(request["history_content_facts"]), complete=False,
          extra=extra | ({"post_interactions"} if recency else set()), allow_selection=True)
    if (type(history["selected_fact_count"]) is not int
            or history["selected_fact_count"] != len(request["history_content_facts"])
            or not isinstance(history["selected_post_ids"], list) or not isinstance(history["omitted_post_ids"], list)
            or type(history["selection_limited"]) is not bool):
        raise ValueError("invalid history selection")
    omitted = history["omitted_post_ids"]
    selected_ids = history["selected_post_ids"]
    if (any(not isinstance(value, str) or not re.fullmatch(r"[1-9][0-9]{0,18}", value)
            or int(value) > 9223372036854775807 for value in omitted + selected_ids)
            or len(omitted) != len(set(omitted)) or set(omitted) & set(selected_ids)
            or (not history["selection_limited"] and
                (history["truncated"] or omitted or history["fact_count"] != history["selected_fact_count"]))):
        raise ValueError("invalid omitted history IDs")
    candidates = set(request["candidate_post_ids"])
    eligible = sorted({fact["object"][5:] for fact in request["user_facts"]
                       if isinstance(fact, dict) and isinstance(fact.get("object"), str)
                       and re.fullmatch(r"post:[1-9][0-9]{0,18}", fact["object"])
                       and fact["object"][5:] not in candidates}, key=int) if descriptor["requires_history_content"] else []
    # Preserve the v1 scorer for exact replay. The corrected v2 policy must
    # not infer recency from a legacy numeric-ID ordering.
    recent_ids = ([] if not recency and request["scoring_policy_version"] == "grounded-balanced-rank.v2"
                  else None)
    if recency:
        interactions = history["post_interactions"]
        if not isinstance(interactions, list) or len(interactions) > 500:
            raise ValueError("invalid post interactions")
        ids, dated, previous = [], [], None
        for entry in interactions:
            if not isinstance(entry, dict) or entry.keys() != {"post_id", "last_interaction_at"}:
                raise ValueError("invalid post interaction")
            post, stamp = entry["post_id"], entry["last_interaction_at"]
            if (not isinstance(post, str) or not re.fullmatch(r"[1-9][0-9]{0,18}", post)
                    or int(post) > 9223372036854775807 or (stamp is not None and not _timestamp(stamp))):
                raise ValueError("invalid post interaction")
            instant = datetime.fromisoformat(stamp.replace("Z", "+00:00")) if stamp is not None else None
            if previous is not None:
                prev_time, prev_id = previous
                if ((prev_time is None and instant is not None)
                        or (prev_time is not None and instant is not None and prev_time < instant)
                        or (prev_time == instant and prev_id >= int(post))):
                    raise ValueError("post interactions are not in recency order")
            previous = (instant, int(post))
            ids.append(post)
            if instant is not None:
                dated.append(post)
        if (len(ids) != len(set(ids)) or set(ids) != set(eligible) or set(ids) & candidates
                or selected_ids != ids[:50] or omitted != ids[50:]):
            raise ValueError("history selection differs from post interactions")
        order = {"post:" + post: index for index, post in enumerate(selected_ids)}
        previous_row = None
        for fact in request["history_content_facts"]:
            if not isinstance(fact, dict) or fact.get("subject") not in order or not isinstance(fact.get("id"), str):
                raise ValueError("history facts outside selected posts")
            row = (order[fact["subject"]], int(fact["id"]))
            if previous_row is not None and previous_row >= row:
                raise ValueError("history facts are not in selected-post order")
            previous_row = row
        selected_set = set(selected_ids)
        recent_ids = [post for post in dated if post in selected_set][:5]
    elif selected_ids != eligible[:50] or omitted != eligible[50:]:
        raise ValueError("legacy history selection differs from reader facts")
    if not descriptor.get("requires_history_content") and (
            history["selected_post_ids"] or history["omitted_post_ids"] or request["history_content_facts"]):
        raise ValueError("artifact does not accept history content")
    inputs = {"user_id": request["user_id"], "candidate_ids": request["candidate_post_ids"],
              "history_ids": history["selected_post_ids"], "user_facts": request["user_facts"],
              "candidate_facts": request["candidate_content_facts"],
              "history_facts": request["history_content_facts"]}
    statements, features = candidate_workspace(**inputs)
    # Partial source hydration may omit competing topic observations. Do not
    # assert aggregate history features from an incomplete set of facts.
    history_features = (frozenset() if history["truncated"] or history["fact_count"] != history["selected_fact_count"]
                        else needed_features)
    return history_workspace(statements=statements, features=features, needed_features=history_features, **{
        key: inputs[key] for key in ("user_id", "candidate_ids", "history_ids", "user_facts", "history_facts")
    }, recent_history_ids=recent_ids), features
