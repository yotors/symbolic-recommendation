import copy
import hashlib
import json
import struct

import pytest

from recommendation.integrations.rule_artifacts import _verify_sources, prepare_source_rows


def test_staging_rows_preserve_rule_ctv_and_require_a_valid_model_digest():
    rule = {"id": "mined_1", "strength": 0.8, "confidence": 0.9,
            "negative_strength": 0.2, "negative_confidence": 0.7}
    statement = ('(: mined_1 (Implication (Topic $x "topic:3") (Engagement $x "click")) '
                 '(CTV (STV 0.8 0.9) (STV 0.2 0.7)))')
    model = {"source_rule_version": 3, "point_rules": [rule], "pair_rules": [],
             "compiled_point_rules": [statement], "compiled_pair_rules": []}
    model["model_sha256"] = hashlib.sha256(json.dumps(model, sort_keys=True, separators=(",", ":"),
                                                       ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    rows = prepare_source_rows(model, version=3)
    assert rows == [{"linkType": "Implication", "subject": "mined_1", "predicate": None,
                     "object": statement, "stvStrength": 0.8, "stvConfidence": 0.9,
                     "source": "recommendation-miner@v1", "ruleStatus": "candidate", "ruleVersion": 3}]
    assert "id" not in rows[0]  # Active row IDs must come from the backend.
    altered = copy.deepcopy(model)
    altered["point_rules"][0]["confidence"] = 0.1
    with pytest.raises(ValueError):
        prepare_source_rows(altered, version=3)
    with pytest.raises(ValueError):
        prepare_source_rows(model, version=4)
    stored = {**rows[0], "stvStrength": struct.unpack("!f", struct.pack("!f", 0.8))[0],
              "stvConfidence": struct.unpack("!f", struct.pack("!f", 0.9))[0]}
    _verify_sources(model, [stored], 3)
    stored["stvStrength"] = 0.81
    with pytest.raises(ValueError, match="does not match"):
        _verify_sources(model, [stored], 3)


def test_source_ctv_survives_canonical_number_spelling():
    statement = ('(: mined_1 (Implication (Topic $x "topic:3") (Engagement $x "click")) '
                 '(CTV (STV 1.0 0.5) (STV 0.0 1.0)))')
    model = {'source_rule_version': 1, 'point_rules': [{'id':'mined_1', 'strength':1,
             'confidence':0.5, 'negative_strength':0, 'negative_confidence':1}], 'pair_rules':[],
             'compiled_point_rules':[statement], 'compiled_pair_rules':[]}
    row = {'subject':'mined_1', 'object':statement, 'stvStrength':1.0, 'stvConfidence':0.5}
    _verify_sources(model, [row], 1)
    model['point_rules'][0]['negative_strength'] = .1
    with pytest.raises(ValueError, match='CTV'):
        _verify_sources(model, [row], 1)
