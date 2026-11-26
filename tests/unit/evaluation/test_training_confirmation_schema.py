from unittest.mock import patch

from recommendation.app.server import Lab


def test_training_confirmation_uses_declared_features():
    lab = object.__new__(Lab)
    lab._context_features = ("topic", "source_kind")
    with patch("recommendation.evaluation.training_gate.run_training_confirmation", return_value={}) as run:
        assert lab.training_confirmation({}) == {}
    assert run.call_args.kwargs["context_features"] == ("topic", "source_kind")
