"""Production scorer-pool routing and launch contracts."""

from types import SimpleNamespace

import pytest

from recommendation.app.production_pool import (
    GatewayState,
    ScorerPool,
    Worker,
    cookie_shard,
    stable_shard,
)
from recommendation.app.server import Lab, _scorer_worker_command


def test_stable_shard_is_repeatable_and_bounded():
    first = [stable_shard(f"user-{index}", 4) for index in range(100)]
    second = [stable_shard(f"user-{index}", 4) for index in range(100)]
    assert first == second
    assert set(first).issubset({0, 1, 2, 3})
    assert len(set(first)) == 4


@pytest.mark.parametrize(
    ("header", "workers", "expected"),
    [
        ("a=1; recommendation_shard=2; b=3", 4, 2),
        ("recommendation_shard=4", 4, None),
        ("recommendation_shard=bad", 4, None),
        (None, 4, None),
    ],
)
def test_cookie_shard_rejects_invalid_routes(header, workers, expected):
    assert cookie_shard(header, workers) == expected


def test_worker_command_preserves_immutable_model_and_dataset():
    args = SimpleNamespace(
        max_train_cases=20_000,
        max_eval_impressions=500,
        seed=7,
        symbolic_data=None,
        semantic_data=None,
        replay_data="dataset/replay.json.gz",
        config_file=None,
        serving_model="model.json",
        text_embeddings=None,
        fixture=False,
        mind="dataset/MIND.zip",
        workers=2,
        serving_only=False,
    )
    command = _scorer_worker_command(args, 7171)
    assert command[:3] == (__import__("sys").executable, "-m", "recommendation")
    assert command[command.index("--port") + 1] == "7171"
    assert command[command.index("--workers") + 1] == "1"
    assert command[command.index("--replay-data") + 1] == "dataset/replay.json.gz"
    assert command[command.index("--serving-model") + 1] == "model.json"
    assert "--serving-only" in command
    assert "--mind" not in command


def test_worker_command_preserves_chronological_sources():
    args = SimpleNamespace(max_train_cases=20000, max_eval_impressions=None, seed=7,
        replay_data=None, config_file=None, serving_model="model.json", text_embeddings=None,
        training_behaviors="train.zip", evaluation_behaviors="dev.zip", max_eval_users=50,
        eval_user_cohort="unseen", fixture=False, mind="mind.zip", workers=2, serving_only=False)
    command = _scorer_worker_command(args, 7171)
    assert command[command.index("--training-behaviors") + 1] == "train.zip"
    assert command[command.index("--evaluation-behaviors") + 1] == "dev.zip"
    assert command[command.index("--max-eval-users") + 1] == "50"
    assert command[command.index("--eval-user-cohort") + 1] == "unseen"
    assert "--max-eval-impressions" not in command


def test_stable_shard_rejects_empty_pool():
    with pytest.raises(ValueError, match="workers must be positive"):
        stable_shard("user", 0)


def test_serving_only_lab_refuses_mining():
    lab=object.__new__(Lab)
    lab.serving_only=True
    with pytest.raises(ValueError,match="cannot mine"):
        lab.mine()


def test_session_route_expires_when_worker_restarts():
    worker=Worker(index=0,port=7171,command=("scorer",))
    state=GatewayState(ScorerPool([worker]),backend_timeout=1)
    state.remember_session("session-1",0)
    assert state.session_shard("session-1")==(0,False)
    worker.restarts+=1
    assert state.session_shard("session-1")==(0,True)
    assert state.session_shard("session-1")==(None,False)


def test_main_passes_official_sources_to_mind_loader(monkeypatch):
    from recommendation.app import server

    captured = {}
    class FakeLab:
        def __init__(self, **kwargs):
            captured["lab"] = kwargs
        def dataset_info(self):
            return {}
        def close(self):
            pass
    class FakeHTTP:
        def __init__(self, *args):
            pass
        def serve_forever(self):
            pass
        def server_close(self):
            pass
    def load(path, **kwargs):
        captured["path"] = path
        captured["load"] = kwargs
        return {"events": []}
    monkeypatch.setattr(server, "LAB", None)
    monkeypatch.setattr(server, "Lab", FakeLab)
    monkeypatch.setattr(server, "ProductionHTTPServer", FakeHTTP)
    monkeypatch.setattr(server, "load_mind", load)
    monkeypatch.setattr("sys.argv", ["recommendation", "--mind", "mind.zip",
        "--training-behaviors", "train.zip", "--evaluation-behaviors", "dev.zip",
        "--max-eval-users", "50", "--eval-user-cohort", "unseen"])
    server.main()
    assert captured["path"] == "mind.zip"
    assert captured["load"]["training_behaviors_path"] == "train.zip"
    assert captured["load"]["evaluation_behaviors_path"] == "dev.zip"
    assert captured["load"]["max_eval_impressions"] is None
    assert captured["load"]["max_eval_users"] == 50
    assert captured["load"]["eval_user_cohort"] == "unseen"
