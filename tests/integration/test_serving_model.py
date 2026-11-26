import copy
import json
import unittest

from recommendation.app.server import Lab, SERVING_MODEL_SCHEMA_LEGACY, fixture


class ServingModelTest(unittest.TestCase):
    def test_round_trip_skips_mining_and_preserves_ranking(self):
        source=Lab(data=fixture())
        self.addCleanup(source.close)
        model=json.loads(json.dumps(source.serving_model()))
        self.assertEqual(model["metta_string_encoding"], "unicode")

        replica=Lab(data=fixture(),serving_model=model)
        self.addCleanup(replica.close)

        self.assertEqual(replica._startup_mode,"serving_model")
        self.assertEqual(
            replica._serving_model_sha256,model["model_sha256"]
        )
        self.assertEqual(replica.last_mining["execution"],"serving_model_load")
        self.assertEqual(
            json.loads(json.dumps(replica.mined_rules)),model["point_rules"]
        )
        self.assertEqual(
            json.loads(json.dumps(replica.pair_rules)),model["pair_rules"]
        )

        def signature(rows):
            return [
                (row["article"]["id"],Lab._ranking_signature(row))
                for row in rows
            ]

        self.assertEqual(signature(replica.score("u1")),
                         signature(source.score("u1")))

    def test_model_is_deterministic_and_tamper_evident(self):
        source=Lab(data=fixture())
        self.addCleanup(source.close)
        first=source.serving_model()
        self.assertEqual(first,source.serving_model())

        tampered=copy.deepcopy(first)
        tampered["point_rules"][0]["strength"]=0.0
        with self.assertRaisesRegex(ValueError,"digest"):
            Lab(data=fixture(),serving_model=tampered)

    def test_legacy_ascii_snapshot_still_loads(self):
        source=Lab(data=fixture())
        self.addCleanup(source.close)
        prior_v2=json.loads(json.dumps(source.serving_model()))
        prior_v2.pop("declared_context_features")
        prior_v2.pop("target_mapping")
        prior_v2.pop("recommendation_schema_id")
        prior_v2.pop("model_sha256")
        prior_v2["model_sha256"]=Lab._serving_model_digest(prior_v2)
        previous=Lab(data=fixture(),serving_model=prior_v2)
        self.addCleanup(previous.close)
        self.assertEqual(previous._metta_string_encoding,"unicode")
        legacy=json.loads(json.dumps(source.serving_model()))
        legacy["schema"]=SERVING_MODEL_SCHEMA_LEGACY
        legacy.pop("metta_string_encoding")
        legacy.pop("declared_context_features")
        legacy.pop("target_mapping")
        legacy.pop("recommendation_schema_id")
        legacy.pop("model_sha256")
        legacy["model_sha256"]=Lab._serving_model_digest(legacy)
        replica=Lab(data=fixture(),serving_model=legacy)
        self.addCleanup(replica.close)
        self.assertEqual(replica._metta_string_encoding,"legacy_ascii")
        self.assertEqual(replica._metta_string("ø"),'"\\u00f8"')

    def test_unicode_topic_survives_mining_and_serving_snapshot(self):
        data=fixture()
        for article in data["articles"]:
            if article["topic"]=="ai": article["topic"]="økonomi"
        for user, topics in data["users"].items():
            data["users"][user]=["økonomi" if topic=="ai" else topic for topic in topics]
        source=Lab(data=data)
        self.addCleanup(source.close)
        self.assertTrue(any(("topic","økonomi") in rule["premises"] for rule in source.mined_rules))
        model=json.loads(json.dumps(source.serving_model(),ensure_ascii=False))
        replica=Lab(data=data,serving_model=model)
        self.addCleanup(replica.close)
        self.assertEqual(replica._metta_string_encoding,"unicode")
        self.assertTrue(replica.score("u1"))

    def test_unicode_legacy_snapshot_keeps_its_original_encoding(self):
        data=fixture()
        for article in data["articles"]:
            if article["topic"]=="ai": article["topic"]="økonomi"
        for user, topics in data["users"].items():
            data["users"][user]=["økonomi" if topic=="ai" else topic for topic in topics]
        source=Lab(data=data)
        self.addCleanup(source.close)
        source._metta_string_encoding="legacy_ascii"
        source.mine()
        legacy=json.loads(json.dumps(source.serving_model()))
        self.assertEqual(legacy["schema"],SERVING_MODEL_SCHEMA_LEGACY)
        replica=Lab(data=data,serving_model=legacy)
        self.addCleanup(replica.close)
        self.assertEqual(replica._metta_string_encoding,"legacy_ascii")
        self.assertEqual([Lab._ranking_signature(row) for row in replica.score("u1")],
                         [Lab._ranking_signature(row) for row in source.score("u1")])

    def test_declared_categorical_fact_is_mined_proved_and_persisted(self):
        data=fixture()
        data["recommendation_schema"]={"schema_id":"source-v1","pre_exposure_features":["source_kind"]}
        missing_id=copy.deepcopy(data)
        missing_id["recommendation_schema"].pop("schema_id")
        with self.assertRaisesRegex(ValueError,"requires schema_id"):
            Lab(data=missing_id)
        excluded=fixture()
        excluded["recommendation_schema"]={"schema_id":"source-v1","pre_exposure_features":["entity_role"]}
        with self.assertRaisesRegex(ValueError,"strict-symbolic"):
            Lab(data=excluded,symbolic_only=True)
        for event in data["events"]:
            event["source_kind"]="agency" if event["article"] in {"n1","n2"} else "other_source"
        source=Lab(data=data)
        self.addCleanup(source.close)
        sample=data["events"][0]
        ordinary={key:value for key,value in sample.items() if key!="source_kind"}
        expected=source.contextual_features(sample["user"],source.article(sample["article"]),ordinary)
        self.assertEqual({key:value for key,value in source.event_features(sample).items() if key!="source_kind"},expected)
        rule=next(rule for rule in source.mined_rules if ("source_kind","agency") in rule["premises"])
        contexts={"n1":{"source_kind":"agency"},"n3":{"source_kind":"other_source"}}
        rows=source.score("u1",candidates=["n1","n3"],contexts=contexts,limit=0)
        by_article={row["article"]["id"]:row for row in rows}
        self.assertIn(rule["id"],{item["id"] for item in by_article["n1"]["rules"]})
        changed={"n1":{"source_kind":"other_source"},"n3":{"source_kind":"other_source"}}
        changed_rows=source.score("u1",candidates=["n1","n3"],contexts=changed,limit=0)
        changed_by_article={row["article"]["id"]:row for row in changed_rows}
        self.assertNotIn(rule["id"],{item["id"] for item in changed_by_article["n1"]["rules"]})
        self.assertNotEqual(by_article["n1"]["score"],changed_by_article["n1"]["score"])
        model=json.loads(json.dumps(source.serving_model()))
        self.assertEqual(model["declared_context_features"],["source_kind"])
        replica=Lab(data=data,serving_model=model)
        self.addCleanup(replica.close)
        self.assertEqual([Lab._ranking_signature(row) for row in replica.score("u1",candidates=["n1","n3"],contexts=contexts,limit=0)],
                         [Lab._ranking_signature(row) for row in rows])
        with self.assertRaisesRegex(ValueError,"feature schema"):
            Lab(data=fixture(),serving_model=model)
        incompatible=copy.deepcopy(data)
        incompatible["recommendation_schema"]["schema_id"]="other-v1"
        with self.assertRaisesRegex(ValueError,"schema_id"):
            Lab(data=incompatible,serving_model=model)
        with self.assertRaisesRegex(ValueError,"categorical string"):
            source.score("u1",candidates=["n1"],contexts={"n1":{"source_kind":["agency"]}})

    def test_custom_outcome_mapping_is_explicit_and_preserves_source_actions(self):
        canonical=Lab(data=fixture())
        self.addCleanup(canonical.close)
        data=fixture()
        data["recommendation_schema"]={"schema_id":"reader-v1","positive_actions":["read"],"negative_actions":["dismiss"],
                                       "evaluation_relevant":"positive_actions","positive_is_engagement":True}
        for event in data["events"]:
            event["action"]="read" if event["action"]=="click" else "dismiss"
        source=Lab(data=data)
        self.addCleanup(source.close)
        self.assertEqual([(row["article"]["id"],Lab._ranking_signature(row)) for row in source.score("u1")],
                         [(row["article"]["id"],Lab._ranking_signature(row)) for row in canonical.score("u1")])
        self.assertEqual(data["events"][0]["action"],"read")
        self.assertEqual(source.data["events"][0]["action"],"click")
        self.assertEqual(source.data["events"][0]["observed_action"],"read")
        model=json.loads(json.dumps(source.serving_model()))
        replica=Lab(data=data,serving_model=model)
        self.addCleanup(replica.close)
        self.assertEqual(replica._target_mapping,source._target_mapping)
        source.event("u1","n1","dismiss")
        self.assertEqual(source.data["events"][-1]["action"],"skip")
        self.assertEqual(source.data["events"][-1]["observed_action"],"dismiss")
        restarted=Lab(data=source.data,serving_model=model)
        self.addCleanup(restarted.close)
        self.assertEqual(restarted.data["events"][-1]["observed_action"],"dismiss")
        with self.assertRaisesRegex(ValueError,"unmapped outcome"):
            source.event("u1","n1","view")
        with self.assertRaisesRegex(ValueError,"target mapping"):
            Lab(data=fixture(),serving_model=model)


if __name__ == "__main__":
    unittest.main()
