"""Publish a verified local model and matching active source rows."""

import argparse
import json
import os
from pathlib import Path

from ..integrations.grounded_rank import validate_grounded_model
from ..integrations.rule_artifacts import RuleArtifacts, prepare_source_rows
from ..integrations.scoring_response import POLICY, SERIALIZER
from .scoring_control import _nonfinite, _object


def _read_json(path):
    path = Path(path)
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("input file exceeds 16 MiB")
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_object, parse_constant=_nonfinite)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="validated serving-model JSON")
    parser.add_argument("--source-rows", help="active source-rule rows JSON array")
    parser.add_argument("--prepare", action="store_true", help="print candidate rows without writing to a database")
    parser.add_argument("--version", required=True, type=int, help="source rule version")
    args = parser.parse_args()
    if args.prepare == bool(args.source_rows):
        parser.error("choose either --prepare or --source-rows")
    model = _read_json(args.model)
    validate_grounded_model(model)
    if args.prepare:
        rows = prepare_source_rows(model, version=args.version)
        print(json.dumps({"namespace": "rules:global", "version": args.version, "facts": rows},
                         sort_keys=True, separators=(",", ":")))
        return
    dsn, owner = os.environ.get("SCORER_DATABASE_URL", ""), os.environ.get("SCORER_SERVICE_OWNER", "")
    if not dsn or not owner:
        parser.error("SCORER_DATABASE_URL and SCORER_SERVICE_OWNER are required")
    rows = _read_json(args.source_rows)
    catalog = RuleArtifacts(dsn)
    catalog.initialize()
    descriptor = catalog.publish(owner=owner, rows=rows, version=args.version, model=model,
                                 serializer_version=SERIALIZER, scoring_policy_version=POLICY)
    print(json.dumps(descriptor, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
