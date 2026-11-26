"""Project labelled, pre-snapshotted slate cases into the existing miner input."""
import hashlib
import json
import math
from collections.abc import Mapping

from .schema import validate_features
from .training_cases import LabelledSlate


# Only immutable candidate metadata needed by the existing article reader.
_ARTICLE_FIELDS = {"title", "topic", "category", "subcategory", "format"}


def _versioned_article_id(post_id: str, version: str) -> str:
    identity = json.dumps([post_id, version], ensure_ascii=False, separators=(",", ":"))
    return "post_version_" + hashlib.sha256(identity.encode()).hexdigest()


def miner_cases(labelled: LabelledSlate, *, article_versions: Mapping,
                candidate_contexts: Mapping) -> tuple[list[dict], list[dict]]:
    """Return article snapshots and click/skip events for one real slate.

    `article_versions` is keyed by (post_id, content_version); `candidate_contexts`
    contains only pre-display feature snapshots keyed by post_id. The caller owns
    provenance and feature construction; missing snapshots fail closed.
    """
    if not isinstance(labelled, LabelledSlate):
        raise TypeError("a labelled slate is required")
    slate = labelled.slate
    cases = {case.post_id: case for case in labelled.cases}
    exposures = {item.post_id: item for item in slate.exposures}
    if len(cases) != len(labelled.cases) or set(cases) != set(exposures):
        raise ValueError("case identities must match the slate")
    articles, events = [], []
    for exposure in slate.exposures:
        case = cases[exposure.post_id]
        if case.label == "unknown":
            continue
        if case.label not in {"opened", "not_opened"} or case.label_at is None:
            raise ValueError("invalid final outcome")
        snapshot = article_versions.get((exposure.post_id, exposure.content_version))
        context = candidate_contexts.get(exposure.post_id)
        if not isinstance(snapshot, Mapping) or not isinstance(context, Mapping):
            raise ValueError("final cases need matching article and feature snapshots")
        if set(snapshot) - _ARTICLE_FIELDS:
            raise ValueError("unsupported article snapshot fields")
        if any(not isinstance(value, str) for value in snapshot.values()):
            raise ValueError("article snapshot values must be strings")
        if not snapshot.get("format") or not (snapshot.get("topic") or snapshot.get("category")):
            raise ValueError("article snapshot needs a format and topic or category")
        if context:
            validate_features(context.keys())
        if any(value is not None and (isinstance(value, bool)
               or not isinstance(value, (str, int, float))
               or (isinstance(value, float) and not math.isfinite(value)))
               for value in context.values()):
            raise ValueError("feature snapshot values must be scalar")
        identifier = _versioned_article_id(exposure.post_id, exposure.content_version)
        articles.append({"id": identifier, **snapshot})
        # This marker forces the existing scorer to consume the supplied
        # snapshot, even when it has no history features, instead of deriving
        # features from a later mutable user profile.
        events.append({**context, "history_size_bucket": context.get("history_size_bucket", "unknown"),
                       "user": slate.user_id, "article": identifier,
                       "action": "click" if case.label == "opened" else "skip",
                       "impression": slate.slate_id, "history": list(slate.history),
                       "source_post_id": exposure.post_id,
                       "content_version": exposure.content_version})
    return articles, events
