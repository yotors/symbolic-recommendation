import pytest

from recommendation.cli import mindplex_worker as worker


def test_batch_preserves_order_and_isolates_failures(monkeypatch):
    class Scorer:
        def score(self, payload):
            if payload["userId"] == 2:
                raise RuntimeError("sensitive")
            return {"userId": payload["userId"]}
    monkeypatch.setattr(worker, "fetch_hydration", lambda _url, _token, user_id: {"userId": user_id})
    result = worker.score_users(Scorer(), "http://localhost", "token", [1, 2, 3])
    assert [item["userId"] for item in result] == [1, 2, 3]
    assert [item["error"] for item in result] == [None, "RuntimeError", None]
    assert "sensitive" not in str(result)


def test_refuses_other_user_hydration(monkeypatch):
    monkeypatch.setattr(worker, "fetch_hydration", lambda *_: {"userId": 2})
    result = worker.score_users(object(), "http://localhost", "token", [1])
    assert result[0]["result"] is None and result[0]["error"] == "ValueError"


@pytest.mark.parametrize("ids", [[], [1, 1], [True], [-1], list(range(1, 22))])
def test_rejects_invalid_batch(ids):
    with pytest.raises(ValueError):
        worker.score_users(object(), "http://localhost", "token", ids)


def test_backend_transport_requires_https_off_loopback():
    assert worker._backend_url("http://127.0.0.1:3000/") == "http://127.0.0.1:3000"
    assert worker._backend_url("https://backend.example") == "https://backend.example"
    with pytest.raises(ValueError):
        worker._backend_url("http://backend.example")
    with pytest.raises(ValueError):
        worker._backend_url("https://user:pass@backend.example")
