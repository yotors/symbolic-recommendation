from types import SimpleNamespace

import pytest

from recommendation.cli import stress_probe


def test_memory_guard_stops_low_headroom_or_excess_rss(monkeypatch):
    monkeypatch.setattr(stress_probe, "_available_mib", lambda: 8000)
    monkeypatch.setattr(stress_probe, "_process_tree", lambda _: [SimpleNamespace(rss_kib=2048 * 1024)])
    stress_probe._guard(4000, 4000)
    with pytest.raises(RuntimeError, match="memory guard"):
        stress_probe._guard(9000, 4000)
    with pytest.raises(RuntimeError, match="memory guard"):
        stress_probe._guard(4000, 1000)
