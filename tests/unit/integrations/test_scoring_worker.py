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


def _exhaust_address_space(_request):
    return {'size': len(bytearray(256 * 1024 * 1024))}


@pytest.mark.skipif(os.name != 'posix', reason='resource limits are POSIX-specific')
def test_worker_address_space_limit_is_enforced():
    with pytest.raises(WorkerFailure):
        run_isolated(_exhaust_address_space, {}, timeout_ms=5000,
                     address_space_bytes=128 * 1024 * 1024)
    with pytest.raises(ValueError):
        run_isolated(_success, {'items': []}, timeout_ms=1000, address_space_bytes=0)


def _mark_started(request):
    Path(request['marker']).write_text('started')
    return {'ok':True}


def test_worker_waits_for_fenced_registration(tmp_path):
    marker=tmp_path/'should-not-start'
    def reject(_pid):
        raise RuntimeError('registration failed')
    with pytest.raises(RuntimeError,match='registration failed'):
        run_isolated(_mark_started, {'marker':str(marker)}, timeout_ms=5000,on_ready=reject)
    assert not marker.exists()
