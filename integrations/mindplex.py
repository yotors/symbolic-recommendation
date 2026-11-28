"""Bounded Mindplex hydration adapter for an isolated serving-model scorer.

The backend owns candidate selection and facts; this module never writes to its
knowledge database. Source fact confidence is retained in the input snapshot,
not reinterpreted as a learned recommendation probability.
"""
from __future__ import annotations

import datetime as dt
import os
from collections import Counter


SCHEMA = "mindplex-hydration-v1"
MAX_CANDIDATES = 40
MAX_HISTORY = 50


def _positive_id(value, name):
    if type(value) is not int or value < 1 or value > 2**53 - 1:
        raise ValueError(f"{name} must be a positive safe integer")
    return value


def _instant(value):
    if not isinstance(value, str):
        raise ValueError("history timestamps must be ISO strings")
    try:
        result = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("history timestamps must be ISO strings") from error
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError("history timestamps must include a timezone")
    return result.astimezone(dt.timezone.utc)


def _facts(result, name):
    if not isinstance(result, dict) or result.get("truncated") is not False:
        raise ValueError(f"{name} hydration is missing or truncated")
    facts = result.get("facts")
    snapshot = result.get("snapshot")
    if not isinstance(facts, list) or not isinstance(snapshot, dict):
        raise ValueError(f"{name} hydration is invalid")
    ids = snapshot.get("factIds")
    if (not isinstance(ids, list) or len(ids) != len(facts)
            or ids != [fact.get("id") for fact in facts if isinstance(fact, dict)]
            or len(ids) != len(set(ids)) or snapshot.get("truncated") is not False):
        raise ValueError(f"{name} snapshot does not match facts")
    if (not isinstance(result.get("queryVersion"), str)
            or snapshot.get("queryVersion") != result.get("queryVersion")
            or snapshot.get("watermark") != result.get("watermark")
            or snapshot.get("dataWatermark") != result.get("dataWatermark")):
        raise ValueError(f"{name} snapshot metadata does not match")
    if any(type(fact_id) is not int or fact_id < 1 for fact_id in ids):
        raise ValueError(f"{name} contains invalid fact IDs")
    if result.get("factCount") != len(facts):
        raise ValueError(f"{name} fact count does not match")
    return facts


def project_hydration(payload):
    """Create candidate metadata and a chronological, timestamped read history."""
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise ValueError("unsupported Mindplex hydration schema")
    user_id = _positive_id(payload.get("userId"), "userId")
    user_name = f"user:{user_id}"
    user_facts = _facts(payload.get("userFacts"), "user")
    candidate_result = payload.get("candidateFacts")
    candidate_facts = _facts(candidate_result, "candidate")
    if len(user_facts) > 500 or len(candidate_facts) > 2000:
        raise ValueError("hydration fact count exceeds backend limits")
    ids = candidate_result.get("postIds")
    if not isinstance(ids, list) or len(ids) > MAX_CANDIDATES:
        raise ValueError("invalid candidate slate")
    ids = [_positive_id(value, "postId") for value in ids]
    if len(ids) != len(set(ids)) or candidate_result["snapshot"].get("candidatePostIds") != ids:
        raise ValueError("candidate slate differs from hydration snapshot")
    histories = payload.get("history", [])
    if not isinstance(histories, list) or len(histories) > MAX_HISTORY:
        raise ValueError("invalid history")
    seen, history = set(), []
    viewed = set()
    for fact in user_facts:
        if fact.get("namespace") != user_name or fact.get("subject") != user_name:
            raise ValueError("user facts belong to a different reader")
        if (fact.get("linkType") == "Evaluation" and fact.get("predicate") == "viewed"
                and fact.get("stvStrength") == 1 and fact.get("stvConfidence") == 1):
            viewed.add(fact.get("object"))
    watermark = _instant(payload.get("asOf"))
    for item in histories:
        if not isinstance(item, dict):
            raise ValueError("invalid history item")
        post_id = _positive_id(item.get("postId"), "history postId")
        timestamp = _instant(item.get("observedAt"))
        if post_id in seen or f"post:{post_id}" not in viewed or timestamp > watermark:
            raise ValueError("history is duplicated, unverified, or later than snapshot")
        seen.add(post_id)
        history.append((timestamp, post_id))
    history.sort(key=lambda row: (row[0], row[1]))
    history_ids = [post_id for _, post_id in history]
    content = list(candidate_facts)
    history_results = payload.get("historyFacts", [])
    if not isinstance(history_results, list) or len(history_results) > 1:
        raise ValueError("invalid history facts")
    for result in history_results:
        history_facts = _facts(result, "history")
        if len(history_facts) > 2000:
            raise ValueError("history fact count exceeds backend limit")
        content.extend(history_facts)
    all_ids = set(ids) | set(history_ids)
    labels = {post_id: {"topic": [], "category": [], "format": [], "length": []}
              for post_id in all_ids}
    for fact in content:
        subject = fact.get("subject")
        if fact.get("namespace") != "content" or not isinstance(subject, str) or not subject.startswith("post:"):
            raise ValueError("invalid content fact scope")
        try:
            post_id = int(subject[5:])
        except ValueError as error:
            raise ValueError("invalid content subject") from error
        if post_id not in labels or subject != f"post:{post_id}":
            raise ValueError("content facts include an unrequested post")
        if fact.get("linkType") != "Inheritance":
            continue
        if fact.get("stvStrength") != 1 or fact.get("stvConfidence") != 1:
            continue
        value = fact.get("object")
        if not isinstance(value, str) or ":" not in value:
            raise ValueError("invalid content label")
        kind, value = value.split(":", 1)
        if kind in labels[post_id]:
            labels[post_id][kind].append(value)
    posts = payload.get("posts")
    if not isinstance(posts, list):
        raise ValueError("post metadata is missing")
    by_id = {}
    for post in posts:
        if not isinstance(post, dict):
            raise ValueError("invalid post metadata")
        post_id = _positive_id(post.get("id"), "metadata postId")
        if post_id not in all_ids or post_id in by_id or not isinstance(post.get("title"), str):
            raise ValueError("post metadata is missing, duplicated or out of scope")
        if len(post["title"]) > 2000:
            raise ValueError("post title exceeds limit")
        by_id[post_id] = post
    if set(by_id) != all_ids:
        raise ValueError("post metadata does not cover the requested posts")
    articles = []
    for post_id in sorted(all_ids):
        item = labels[post_id]
        if post_id in ids and len(set(item["format"])) != 1:
            raise ValueError("candidate lacks a unique derived format fact")
        topic = sorted(set(item["topic"]))
        category = sorted(set(item["category"]))
        article = {"id": f"post:{post_id}", "title": by_id[post_id]["title"],
                   "topic": f"topic:{topic[0]}" if topic else "unknown",
                   "subcategory": f"category:{category[0]}" if category else "unknown",
                   "format": item["format"][0] if item["format"] else "unknown"}
        articles.append(article)
    return {"user": user_name, "candidates": [f"post:{post_id}" for post_id in ids],
            "articles": articles, "history": [f"post:{post_id}" for post_id in history_ids],
            "snapshot": {"asOf": payload["asOf"], "user": payload["userFacts"]["snapshot"],
                         "candidates": candidate_result["snapshot"],
                         "candidateSelection": candidate_result.get("selection"),
                         "history": [result["snapshot"] for result in history_results],
                         "historyEntries": payload.get("history", []), "posts": posts},
            "limitations": ["user history contains only retained timestamped views",
                            "user summary STVs, skips, entities and embeddings are not applied",
                            "multiple taxonomy labels are reduced to one per type",
                            "backend reads are not a cross-database atomic snapshot"]}


def _empty_dataset(model):
    """Match the frozen model's declared schema without inventing observations."""
    schema = {}
    if model.get("recommendation_schema_id") is not None:
        schema["schema_id"] = model["recommendation_schema_id"]
    features = model.get("declared_context_features", [])
    if features:
        schema["pre_exposure_features"] = features
    mapping = model.get("target_mapping")
    if mapping is not None:
        if not isinstance(mapping, dict):
            raise ValueError("invalid model target mapping")
        schema.update(mapping)
    data = {"articles": [], "users": {}, "events": [], "tests": []}
    if schema:
        data["recommendation_schema"] = schema
    return data


class MindplexScorer:
    """Reuse one isolated reasoner; swap bounded reader state only under its lock."""

    def __init__(self, model):
        os.environ.setdefault("RECOMMENDATION_DISABLE_DEFAULT_LAB", "1")
        from ..app.server import Lab
        self.lab = Lab(data=_empty_dataset(model), symbolic_only=bool(model.get("symbolic_only")),
                       serving_model=model, serving_only=True)

    def close(self):
        self.lab.close()

    def score(self, payload):
        job = project_hydration(payload)
        if not job["candidates"]:
            return {"userId": payload["userId"], "recommendations": [],
                    "snapshot": job["snapshot"], "limitations": job["limitations"],
                    "modelSha256": self.lab._serving_model_sha256, "ruleVersion": self.lab.version}
        lab = self.lab
        with lab.lock:
            old_articles, old_users, old_popularity = lab._articles, lab.data["users"], lab._popularity
            try:
                lab._articles = {article["id"]: article for article in job["articles"]}
                lab.data["users"] = {job["user"]: {"history": job["history"], "negative_history": []}}
                lab._popularity = Counter()
                rows = lab.score(job["user"], job["candidates"], limit=0, cache_result=False)
                if {row["article"]["id"] for row in rows} != set(job["candidates"]):
                    raise RuntimeError("scorer returned an incomplete slate")
                return {"userId": payload["userId"], "recommendations": rows,
                        "snapshot": job["snapshot"], "limitations": job["limitations"],
                        "modelSha256": lab._serving_model_sha256, "ruleVersion": lab.version}
            finally:
                lab._articles, lab.data["users"], lab._popularity = old_articles, old_users, old_popularity
