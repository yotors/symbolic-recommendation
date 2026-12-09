"""Supervise one isolated scoring operation with an end-to-end deadline."""

import json
import multiprocessing as mp
import os
import signal
import time

import rfc8785

MAX_RESPONSE_BYTES = 2 * 1024 * 1024


class WorkerFailure(Exception):
    pass


class WorkerCleanupIncomplete(WorkerFailure):
    """The worker or its process group could not be confirmed terminated."""


def _worker(pipe, function, request):
    try:
        if os.name == "posix":
            os.setsid()
        pipe.send_bytes(b"ready")
        result = rfc8785.dumps(function(request))
        if len(result) > MAX_RESPONSE_BYTES:
            raise ValueError("scoring response exceeds limit")
        pipe.send_bytes(b"ok" + result)
    except BaseException as error:
        try:
            from .checked_query import ProofBudgetExceeded
            from .grounded_proofs import ProofSearchExhausted
            if isinstance(error, ProofBudgetExceeded):
                pipe.send_bytes(b"proof_budget:" + str(error.allocated).encode())
            elif isinstance(error, ProofSearchExhausted):
                pipe.send_bytes(b"search_budget")
            elif isinstance(error, TimeoutError):
                pipe.send_bytes(b"timeout")
            else:
                pipe.send_bytes(b"error")
        except (BrokenPipeError, OSError):
            pass
    finally:
        pipe.close()


def run_isolated(function, request, *, timeout_ms, ensure_active=None, max_timeout_ms=15000):
    """Return a JSON response or terminate the entire worker process group.

    The deadline starts before process creation, and cleanup is bounded. The
    worker is intentionally disposable; no user workspace is reused.
    """
    if (type(max_timeout_ms) is not int or not 1 <= max_timeout_ms <= 300000
            or type(timeout_ms) is not int or not 1 <= timeout_ms <= max_timeout_ms):
        raise ValueError("invalid scoring timeout")
    if os.name != "posix":
        raise RuntimeError("isolated scoring requires POSIX process groups")
    deadline = time.monotonic() + timeout_ms / 1000
    ctx = mp.get_context("spawn")
    receiver, sender = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_worker, args=(sender, function, request))
    ready = False

    def wait_for_message():
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("scoring worker timed out")
            if receiver.poll(min(remaining, 0.25) if ensure_active else remaining):
                return
            if ensure_active:
                ensure_active()

    try:
        process.start()
        sender.close()
        wait_for_message()
        try:
            ready = receiver.recv_bytes(16) == b"ready"
        except (EOFError, OSError) as error:
            raise WorkerFailure("scoring worker failed during startup") from error
        if not ready:
            raise WorkerFailure("scoring worker failed during startup")
        wait_for_message()
        try:
            response = receiver.recv_bytes(MAX_RESPONSE_BYTES + 2)
        except (EOFError, OSError) as error:
            raise WorkerFailure("scoring worker failed or returned an oversized response") from error
        if response.startswith(b"proof_budget:"):
            from .checked_query import ProofBudgetExceeded
            raise ProofBudgetExceeded(int(response.split(b":", 1)[1]))
        if response == b"search_budget":
            from .grounded_proofs import ProofSearchExhausted
            raise ProofSearchExhausted({})
        if response == b"timeout":
            raise TimeoutError("scoring worker timed out")
        if not response.startswith(b"ok"):
            raise WorkerFailure("scoring worker failed")
        return json.loads(response[2:])
    finally:
        receiver.close()
        sender.close()
        if process.pid is not None:
            kill_error = None
            group_exists = False
            if os.name == "posix":
                try:
                    # The child creates a session before reporting readiness.
                    # Try its group even if the ready message was lost.
                    os.killpg(process.pid, signal.SIGKILL)
                    group_exists = True
                except ProcessLookupError:
                    pass
                except OSError as error:
                    kill_error = error
            if not group_exists and process.is_alive():
                try:
                    process.kill()
                except OSError as error:
                    kill_error = error
            process.join(1)
            if process.is_alive() or kill_error is not None:
                raise WorkerCleanupIncomplete("scoring worker could not be terminated") from kill_error
            if group_exists:
                cleanup_deadline = time.monotonic() + 1
                while True:
                    try:
                        os.killpg(process.pid, 0)
                    except ProcessLookupError:
                        break
                    except OSError as error:
                        raise WorkerCleanupIncomplete("worker group cleanup could not be confirmed") from error
                    if time.monotonic() >= cleanup_deadline:
                        raise WorkerCleanupIncomplete("worker process group is still present")
                    time.sleep(.02)
