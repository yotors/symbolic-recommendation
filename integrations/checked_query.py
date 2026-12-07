"""Run an unpruned PeTTa batch with explicit search-agenda status."""

import hashlib
import inspect
from pathlib import Path
import re

from pettachainer.pettachainer import PeTTaChainer, _group_query_many_results
from pettachainer.pln_validator import check_query

_SOURCE_HASHES = {
    "backward_chainer.metta": "99db737aa53ad622da7f792051a64646e56544f46aff7188b34f24165d09fcb5",
    "query_runtime.metta": "7208678c3a54f1df6bcc4f61075de6c3af361eeecf1cebc1bb73abf441970595",
    "chainer_utils.metta": "15d6608e585c27ac930795891370682e94f0eca48356360d9a55fa8385656783",
    "backward_proof_store.metta": "726297578871466b77f4404dd04e704f911385faccf74e8307d9560abcea1cea",
    "chainer_types.metta": "7e39585ca18a0d74a639861ec81cab927f83058a8348e8f6aa9fe407ed0a0c1a",
}
_STATUS = re.compile(r"\(query-status ([0-9]+) ([0-9]+) ([0-9]+) \(([0-9 ]*)\)\)\Z")
_NEXT_PID = "(= (next-pid) (next-search-id bwd_pid))"
_LIMITED_NEXT_PID = (
    "(= (next-pid) (let* "
    "(($n (if-error-number (car-atom (collapse (catch (get-state bwd_pid)))) 0)) "
    "($limit (if-error-number (car-atom (collapse (catch (get-state recommendation_proof_limit)))) 0))) "
    "(if (< $n $limit) (next-search-id bwd_pid) (recommendation-proof-budget-exceeded))))"
)


class ProofBudgetExceeded(RuntimeError):
    def __init__(self, allocated):
        self.allocated = allocated
        super().__init__(f"native proof-node budget reached after {allocated} allocations")


def _install_proof_limit(engine):
    if getattr(engine, "_recommendation_proof_limit_loaded", False):
        return
    import janus_swi as janus
    janus.consult(str(Path(__file__).resolve().parents[1] / "miner/scoring_proof_budget.pl"))
    janus.query_once("register_fun('recommendation-proof-budget-exceeded')")
    engine.handler.process_metta_string("(: recommendation-proof-budget-exceeded (-[det]-> Number))")
    removed = engine.handler.process_metta_string(f"!(remove-atom &self {_NEXT_PID})")
    if removed != ["true"]:
        raise RuntimeError("could not install native proof-node limit")
    engine.handler.process_metta_string(_LIMITED_NEXT_PID)
    engine._recommendation_proof_limit_loaded = True


def query_many_checked(engine, atoms, steps, max_proof_nodes=None):
    """Return proof rows, consumed search expansions and pending agenda size.

    The PeTTa implementation is pinned because the checked runner mirrors its
    internal batch setup. An empty agenda is search status, not proof that the
    unrestricted logical theory has no other derivations.
    """
    if type(steps) is not int or not 0 <= steps <= 20000:
        raise ValueError("checked query steps must be between 0 and 20000")
    if max_proof_nodes is not None and (type(max_proof_nodes) is not int or not 0 <= max_proof_nodes <= 20000):
        raise ValueError("invalid native proof-node budget")
    if not isinstance(atoms, list) or len(atoms) > 20000:
        raise ValueError("invalid checked query batch")
    if not atoms:
        return {"results": [], "steps_used": 0, "pending_agenda": 0, "allocated_proof_ids": 0}
    if not getattr(engine, "_recommendation_checked_loaded", False):
        source_dir = Path(inspect.getfile(PeTTaChainer)).parent / "metta"
        for filename, expected in _SOURCE_HASHES.items():
            if hashlib.sha256((source_dir / filename).read_bytes()).hexdigest() != expected:
                raise RuntimeError("unsupported PeTTaChainer checked-query runtime")
        engine.handler.load_metta_file(str(Path(__file__).resolve().parents[1] / "miner/scoring_checked_query.metta"))
        engine._recommendation_checked_loaded = True
    for atom in atoms:
        if not isinstance(atom, str):
            raise ValueError("invalid checked query")
        engine._validate("query", atom, atom, check_query)
    if max_proof_nodes is not None:
        _install_proof_limit(engine)
        engine.handler.process_metta_string(f"!(change-state! recommendation_proof_limit {max_proof_nodes})")
    try:
        raw = engine.handler.process_metta_string(
            f'!(scoring-query-many-checked {steps} {engine.kb} ({" ".join(atoms)}))'
        )
    except Exception as error:
        if max_proof_nodes is not None and "recommendation_proof_budget" in str(error):
            values = engine.handler.process_metta_string("!(get-state bwd_pid)")
            if values != [str(max_proof_nodes)]:
                raise RuntimeError("native proof limit counter mismatch") from error
            raise ProofBudgetExceeded(max_proof_nodes) from error
        raise
    finally:
        if getattr(engine, "_recommendation_proof_limit_loaded", False):
            engine.handler.process_metta_string("!(change-state! recommendation_proof_limit 2147483647)")
    statuses, rows = [], []
    for item in raw:
        match = _STATUS.fullmatch(str(item))
        if match:
            used, pending, proof_ids, indices = match.groups()
            statuses.append((int(used), int(pending), int(proof_ids),
                             {int(value) for value in indices.split()}))
        else:
            rows.append(str(item))
    if len(statuses) != 1:
        raise RuntimeError("checked query did not return one valid search status")
    used, pending, proof_ids, compiled_indices = statuses[0]
    if used > steps:
        raise RuntimeError("checked query exceeded its expansion budget")
    if compiled_indices != set(range(len(atoms))):
        raise RuntimeError("checked query did not compile every root")
    return {"results": _group_query_many_results(rows, len(atoms)), "steps_used": used,
            "pending_agenda": pending, "allocated_proof_ids": proof_ids}
