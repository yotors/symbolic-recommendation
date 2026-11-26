import pytest
import random
from petta import PeTTa

from recommendation.core.ctv_calibration import CTVObservation, calibrate_ctv
from recommendation.mining.petta_pair_calibration import PairCalibrationWorkspace


def test_grouped_pair_calibration_matches_full_population_and_folds():
    population = [
        {'impression': 'a', 'temporal_fold': 0, 'search_weight': 0.25, 'positive': True, 'attrs': {'x': 'left', 'y': 'topic:α'}},
        {'impression': 'a', 'temporal_fold': 0, 'search_weight': 0.25, 'positive': False, 'attrs': {'x': 'right', 'y': 'topic:α'}},
        {'impression': 'a', 'temporal_fold': 0, 'search_weight': 0.25, 'positive': True, 'attrs': {'x': 'unknown', 'y': 'topic:α'}},
        {'impression': 'a', 'temporal_fold': 0, 'search_weight': 0.25, 'positive': False, 'attrs': {'y': 'topic:α'}},
        {'impression': 'b', 'temporal_fold': 1, 'search_weight': 0.5, 'positive': True, 'attrs': {'x': 'left', 'y': 'other'}},
        {'impression': 'b', 'temporal_fold': 1, 'search_weight': 0.5, 'positive': False, 'attrs': {'x': 'left', 'y': 'topic:α'}},
        {'impression': 'c', 'temporal_fold': 2, 'search_weight': 0.5, 'positive': True, 'attrs': {'x': 'UNKNOWN', 'y': 'other'}},
        {'impression': 'c', 'temporal_fold': 2, 'search_weight': 0.5, 'positive': False, 'attrs': {'x': 'right', 'y': 'other'}},
    ]
    rules = [{'premises': (('x', 'left'),)}, {'premises': (('x', 'left'), ('y', 'topic:α'))},
             {'premises': (('x', 'unknown'),)}, {'premises': (('y', 'other'),)}]
    workspace = PairCalibrationWorkspace(PeTTa(), population, rules, evidence_k=20)
    try:
        for rule in rules:
            actual, petta_ctv, folds, matched_counts = workspace.calibrate(rule, 20.0)
            coverage = workspace.coverage(rule)
            assert sum(matched_counts) == len(coverage)
            def observations(cases):
                for case in cases:
                    attrs = case['attrs']
                    yield CTVObservation(case['impression'],
                        all(attrs.get(p) == v for p, v in rule['premises']), bool(case['positive']),
                        all(attrs.get(p) is not None and str(attrs[p]).lower() not in
                            {'unknown', 'incomparable', 'left_known', 'right_known'} for p, _ in rule['premises']),
                        case['search_weight'])
            expected = calibrate_ctv(observations(population), evidence_k=20, rule_kind='pair_preference')
            expected_petta = calibrate_ctv(observations(population), evidence_k=800, rule_kind='pair_preference')
            assert coverage == {i for i, case in enumerate(population)
                                if all(case['attrs'].get(p) == v for p, v in rule['premises'])}
            def check(a, b):
                for name in ('target_base_rate', 'applicable_target_base_rate', 'activation_given_applicable'):
                    assert getattr(a, name) == pytest.approx(getattr(b, name), abs=1e-12)
                assert a.raw == b.raw
                for branch in ('positive', 'negative', 'applicability', 'activation', 'weighted'):
                    for field in getattr(a, branch).__dataclass_fields__:
                        actual_value = getattr(getattr(a, branch), field)
                        expected_value = getattr(getattr(b, branch), field)
                        assert actual_value == pytest.approx(expected_value, abs=1e-12)
            check(actual, expected)
            check(petta_ctv, expected_petta)
            for fold in range(3):
                cases = [case for case in population if case['temporal_fold'] == fold]
                check(folds[fold], calibrate_ctv(observations(cases), evidence_k=20, rule_kind='pair_preference_fold'))
    finally:
        workspace.close()


def test_rejects_unequal_within_impression_weights():
    cases = [{'impression': 'a', 'temporal_fold': 0, 'search_weight': w, 'positive': True, 'attrs': {'x': 'left'}}
             for w in (0.25, 0.75)]
    with pytest.raises(ValueError, match='equal within-impression'):
        PairCalibrationWorkspace(PeTTa(), cases, [{'premises': (('x', 'left'),)}], evidence_k=20)


def test_rejects_rules_with_duplicate_feature_predicates():
    cases = [{'impression': 'a', 'temporal_fold': 0, 'search_weight': 1.0,
              'positive': True, 'attrs': {'x': 'left'}}]
    with pytest.raises(ValueError, match='unique predicates'):
        PairCalibrationWorkspace(PeTTa(), cases,
            [{'premises': (('x', 'left'), ('x', 'right'))}], evidence_k=20)


def test_cache_requires_exact_population_rules_and_selection_context():
    cases = [{'impression': 'a', 'temporal_fold': 0, 'search_weight': 0.5,
              'positive': target, 'attrs': {'x': value}}
             for target, value in ((True, 'left'), (False, 'right'))]
    rule = {'premises': (('x', 'left'),)}
    runtime = PeTTa()
    with PairCalibrationWorkspace(runtime, cases, [rule], evidence_k=20, selection_context=[1]) as first:
        result = first.calibrate(rule, 20)
        coverage = first.coverage(rule)
        saved = first.snapshot()
        space = first.space
    assert runtime.process_metta_string(f'!(collapse (match {space} $atom $atom))') == ['()']
    with PairCalibrationWorkspace(runtime, cases, [rule], evidence_k=20, previous=saved, selection_context=[1]) as cached:
        assert cached.cache_hit
        assert cached.calibrate(rule, 20) == result
        assert cached.coverage(rule) == coverage
    changed = [{**case, 'attrs': dict(case['attrs'])} for case in cases]
    changed[0]['attrs']['x'] = 'right'
    with PairCalibrationWorkspace(runtime, changed, [rule], evidence_k=20, previous=saved, selection_context=[1]) as updated:
        assert not updated.cache_hit
        assert updated.coverage(rule) == set()
    with PairCalibrationWorkspace(runtime, cases, [rule], evidence_k=20, previous=saved, selection_context=[2]) as policy_changed:
        assert not policy_changed.cache_hit


def test_grouped_calibration_parity_on_varied_impressions():
    rng = random.Random(19)
    population = []
    for impression in range(50):
        size = rng.randint(2, 30)
        for index in range(size):
            attrs = {p: rng.choice(('left', 'right', 'unknown', 'incomparable')) for p in ('x', 'y')}
            if rng.random() < 0.1: attrs.pop('y')
            population.append({'impression': str(impression), 'temporal_fold': impression % 3,
                               'search_weight': 1 / size, 'positive': bool(index % 2), 'attrs': attrs})
    rules = [{'premises': (('x', value),)} for value in ('left', 'right', 'unknown')]
    rules += [{'premises': (('x', left), ('y', right))}
              for left in ('left', 'right') for right in ('left', 'right')]
    with PairCalibrationWorkspace(PeTTa(), population, rules, evidence_k=20) as workspace:
        for rule in rules:
            actual, _, folds, counts = workspace.calibrate(rule, 20)
            def reference(group, kind):
                return calibrate_ctv((CTVObservation(
                    case['impression'],
                    all(case['attrs'].get(p) == v for p, v in rule['premises']),
                    case['positive'],
                    all(case['attrs'].get(p) is not None and case['attrs'][p].lower() not in
                        {'unknown', 'incomparable', 'left_known', 'right_known'} for p, _ in rule['premises']),
                    case['search_weight']) for case in group), evidence_k=20, rule_kind=kind)
            expected = reference(population, 'pair_preference')
            assert actual.raw == expected.raw
            assert actual.positive.strength == pytest.approx(expected.positive.strength, abs=1e-12)
            assert actual.negative.strength == pytest.approx(expected.negative.strength, abs=1e-12)
            assert actual.positive.effective_impressions == pytest.approx(expected.positive.effective_impressions, abs=1e-10)
            assert sum(counts) == len(workspace.coverage(rule))
            for fold in range(3):
                expected_fold = reference([c for c in population if c['temporal_fold'] == fold], 'pair_preference_fold')
                assert folds[fold].positive.strength == pytest.approx(expected_fold.positive.strength, abs=1e-12)
