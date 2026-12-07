from recommendation.app.server import IsolatedPeTTaChainer
from recommendation.mining.rule_parser import proof_tv
from recommendation.integrations.checked_query import ProofBudgetExceeded
import pytest


def test_checked_query_reports_unfinished_agenda_without_losing_native_proofs():
    engine = IsolatedPeTTaChainer()
    try:
        engine.replace(['(: f (A x) (STV 0.7 0.6))',
                        '(: r (Implication (A $x) (B $x)) '
                        '(CTV (STV 0.8 0.9) (STV 0.2 0.8)))'])
        root = '(: $proof (B x) $tv)'
        zero = engine.query_many_checked([root], steps=0, timeout_sec=10)
        assert zero["steps_used"] == 0 and zero["pending_agenda"] > 0
        bounded = engine.query_many_checked([root], steps=1, timeout_sec=10)
        assert bounded["steps_used"] <= 1
        assert bounded["pending_agenda"] > 0 and bounded["results"] == [[]]
        checked = engine.query_many_checked([root, '(: $proof (Z x) $tv)'], steps=100, timeout_sec=10)
        assert checked["pending_agenda"] == 0
        assert checked["steps_used"] <= 100 and checked["allocated_proof_ids"] > 0
        assert checked["results"][0] and checked["results"][1] == []
        ordinary = engine.query_many([root], steps=100, timeout_sec=10)[0]
        assert ordinary and proof_tv(checked["results"][0][0]) == proof_tv(ordinary[0])
        assert "f" in checked["results"][0][0] and "r" in checked["results"][0][0]
    finally:
        engine.close()


def test_native_proof_limit_stops_allocation_and_retires_worker():
    statements = ['(: f (A x) (STV 0.7 0.6))',
                  '(: r (Implication (A $x) (B $x)) (CTV (STV 0.8 0.9) (STV 0.2 0.8)))']
    root = '(: $proof (B x) $tv)'
    engine = IsolatedPeTTaChainer()
    try:
        engine.replace(statements)
        baseline = engine.query_many_checked([root], steps=100, timeout_sec=10)
        count = baseline["allocated_proof_ids"]
        assert count > 1
        exact = engine.query_many_checked([root], steps=100, timeout_sec=10, max_proof_nodes=count)
        assert 0 < exact["allocated_proof_ids"] <= count and exact["results"] == baseline["results"]
        with pytest.raises(ProofBudgetExceeded) as caught:
            engine.query_many_checked([root], steps=100, timeout_sec=10, max_proof_nodes=1)
        assert caught.value.allocated == 1
        assert engine.pid is None
        engine.replace(statements)
        with pytest.raises(ProofBudgetExceeded) as caught:
            engine.query_many_checked([root], steps=100, timeout_sec=10, max_proof_nodes=0)
        assert caught.value.allocated == 0 and engine.pid is None
    finally:
        engine.close()
