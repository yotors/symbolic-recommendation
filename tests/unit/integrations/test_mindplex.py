import copy

import pytest

from recommendation.integrations.mindplex import project_hydration


def snapshot(facts, *, post_ids=None):
    result = {"queryVersion": "test@v1", "watermark": "2026-11-28T12:00:00Z",
              "dataWatermark": max([f["id"] for f in facts], default=None),
              "factCount": len(facts), "truncated": False, "facts": facts,
              "snapshot": {"queryVersion": "test@v1", "factIds": [f["id"] for f in facts],
                           "watermark": "2026-11-28T12:00:00Z", "dataWatermark": max([f["id"] for f in facts], default=None),
                           "truncated": False}}
    if post_ids is not None:
        result["postIds"] = post_ids
        result["snapshot"]["candidatePostIds"] = post_ids
    return result


def content(id_, post, label):
    return {"id": id_, "namespace": "content", "linkType": "Inheritance", "subject": f"post:{post}",
            "predicate": None, "object": label, "stvStrength": 1, "stvConfidence": 1, "source": "content-sync"}


def fixture():
    viewed = {"id": 1, "namespace": "user:7", "subject": "user:7", "linkType": "Evaluation",
              "predicate": "viewed", "object": "post:30", "stvStrength": 1, "stvConfidence": 1, "source": "user-sync"}
    return {"schema": "mindplex-hydration-v1", "userId": 7, "asOf": "2026-11-28T12:00:00Z",
            "userFacts": snapshot([viewed]),
            "candidateFacts": snapshot([content(2, 10, "format:article"), content(3, 10, "topic:2"),
                                        content(4, 20, "format:news"), content(5, 20, "category:5")], post_ids=[10, 20]),
            "historyFacts": [snapshot([content(6, 30, "format:article"), content(7, 30, "topic:2")])],
            "history": [{"postId": 30, "observedAt": "2026-11-28T11:00:00Z"}],
            "posts": [{"id": 10, "title": "First"}, {"id": 20, "title": "Second"}, {"id": 30, "title": "Prior"}]}


def test_projects_backend_facts_without_fabricating_activity():
    result = project_hydration(fixture())
    assert result["user"] == "user:7"
    assert result["candidates"] == ["post:10", "post:20"]
    assert result["history"] == ["post:30"]
    assert result["articles"][0]["topic"] == "topic:2"
    assert result["articles"][1]["subcategory"] == "category:5"


@pytest.mark.parametrize("mutate", [
    lambda p: p["userFacts"].update(truncated=True),
    lambda p: p["userFacts"]["facts"][0].update(subject="user:8"),
    lambda p: p["history"][0].update(observedAt="2026-11-29T00:00:00Z"),
    lambda p: p["candidateFacts"]["snapshot"].update(candidatePostIds=[20, 10]),
    lambda p: p["candidateFacts"]["facts"][0].update(subject="post:99"),
    lambda p: p["posts"].pop(),
    lambda p: p["candidateFacts"]["snapshot"].update(queryVersion="other"),
    lambda p: p["candidateFacts"]["facts"][0].update(stvConfidence=0.3),
])
def test_rejects_unsafe_or_incomplete_snapshots(mutate):
    payload = copy.deepcopy(fixture())
    mutate(payload)
    with pytest.raises(ValueError):
        project_hydration(payload)


def test_empty_dataset_preserves_frozen_model_schema():
    from recommendation.integrations.mindplex import _empty_dataset
    mapping = {"positive_actions": ["open"], "negative_actions": ["skip"],
               "evaluation_relevant": "positive_actions", "positive_is_engagement": True}
    data = _empty_dataset({"recommendation_schema_id": "mindplex-v1",
                           "declared_context_features": ["custom_feature"], "target_mapping": mapping})
    assert data["recommendation_schema"] == {"schema_id": "mindplex-v1",
                                                "pre_exposure_features": ["custom_feature"], **mapping}
