import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from recommendation.integrations.scoring_worker import WorkerFailure, run_isolated


def _success(request):
    return {"results": request["items"]}


def _fail(_request):
    raise RuntimeError("private data must not be exposed")


def _hang(request):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    Path(request["pid_path"]).write_text(str(child.pid))
    time.sleep(60)


def test_worker_returns_result_and_hides_internal_errors():
    assert run_isolated(_success, {"items": ["a"]}, timeout_ms=5000) == {"results": ["a"]}
    with pytest.raises(WorkerFailure, match="scoring worker failed") as error:
        run_isolated(_fail, {}, timeout_ms=5000)
    assert "private data" not in str(error.value)


@pytest.mark.skipif(os.name != "posix", reason="process-group cleanup is POSIX-specific")
def test_timeout_terminates_worker_and_descendant(tmp_path):
    pid_path = tmp_path / "child.pid"
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        run_isolated(_hang, {"pid_path": str(pid_path)}, timeout_ms=1500)
    assert time.monotonic() - start < 4
    pid = int(pid_path.read_text())
    for _ in range(30):
        stat = Path(f"/proc/{pid}/stat")
        if not stat.exists() or stat.read_text().split()[2] == "Z":
            break
        time.sleep(0.05)
    else:
        pytest.fail("timed-out worker left a running child process")
