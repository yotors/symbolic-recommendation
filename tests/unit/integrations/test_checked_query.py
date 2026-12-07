import pytest

from recommendation.integrations import checked_query


def test_checked_query_rejects_unknown_native_runtime(monkeypatch):
    monkeypatch.setitem(checked_query._SOURCE_HASHES, "backward_chainer.metta", "0" * 64)
    with pytest.raises(RuntimeError, match="unsupported PeTTaChainer"):
        checked_query.query_many_checked(object(), ['(: $proof (A x) $tv)'], 10)
