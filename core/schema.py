"""Validate the names of explicitly declared pre-exposure observations."""
import re


def validate_features(features):
    features = tuple(features)
    reserved = {"action", "observed_action", "engagement", "label", "outcome", "relevant",
                "click", "clicked", "is_clicked", "is_click", "is_positive", "is_negative"}
    if (not features
            or any(not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name)
                   or name in reserved or name.startswith("pair_") for name in features)
            or len(set(features)) != len(features)):
        raise ValueError("feature schema must contain unique safe, pre-exposure predicate names")
    return features


def target_mapping(schema):
    fields = {"positive_actions", "negative_actions", "evaluation_relevant", "positive_is_engagement"}
    if not fields.intersection(schema):
        return None
    positive, negative = schema.get("positive_actions"), schema.get("negative_actions")
    if (not isinstance(positive, list) or not isinstance(negative, list)
            or not positive or not negative
            or any(not isinstance(value, str) or not value for value in positive + negative)
            or len(set(positive)) != len(positive) or len(set(negative)) != len(negative)
            or set(positive) & set(negative)
            or schema.get("evaluation_relevant") != "positive_actions"
            or schema.get("positive_is_engagement") is not True):
        raise ValueError("target mapping requires disjoint action labels, matching relevance, and positive_is_engagement=true")
    return {"positive_actions": sorted(positive), "negative_actions": sorted(negative),
            "evaluation_relevant": "positive_actions", "positive_is_engagement": True}
