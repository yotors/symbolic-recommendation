"""Prepare the tested PeTTa runtime copy without modifying its installation.

The patch is intentionally pinned to the inspected runtime translator. A new
PeTTa release needs review and fresh parity tests, not a fuzzy patch.
"""
import argparse
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

EXPECTED = "0a38f1cf930d1c468c1312df08a6dc64370d0da434d8ba4ee76b2bf38bb12059"
PATCHED = "8ea7d481fea847d62c37c368b7bed86138f8660758347cc83488f4d6616e2423"
PATCH = Path(__file__).resolve().parents[1] / "miner/petta-group-foldall.patch"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(source: Path, destination: Path):
    source, destination = source.resolve(), destination.resolve()
    if destination.exists():
        raise ValueError("destination already exists")
    if source == destination or source in destination.parents:
        raise ValueError("destination must be outside source")
    translator = source / "src/translator.pl"
    if not (source / "src/main.pl").is_file() or not (source / "python/helper.pl").is_file():
        raise ValueError("source is not a complete PeTTa runtime")
    if digest(translator) != EXPECTED:
        raise ValueError("unsupported PeTTa translator; review compatibility before patching")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".petta-build-") as directory:
        staged = Path(directory) / "runtime"
        shutil.copytree(source, staged)
        subprocess.run(["patch", "--batch", "--forward", "-p0", "-i", str(PATCH)],
                       cwd=staged, check=True, capture_output=True, text=True)
        if digest(staged / "src/translator.pl") != PATCHED:
            raise RuntimeError("patched translator checksum mismatch")
        staged.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="installed PeTTa _runtime directory")
    parser.add_argument("destination", type=Path, help="new runtime copy; must not exist")
    args = parser.parse_args()
    print(prepare(args.source, args.destination))


if __name__ == "__main__":
    main()
