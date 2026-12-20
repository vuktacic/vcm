"""Command-line entry point."""

import argparse
import sys
from pathlib import Path

from vcm import dataset

DATASET = Path("data/draftforge")
PARTS = Path("data/parts")
MANIFEST = Path("configs/smoke_parts.json")


def cmd_fetch(_args: argparse.Namespace) -> int:
    print("checking DraftForge files", flush=True)
    shards = dataset.ensure_shards(DATASET)
    if not MANIFEST.exists():
        dataset.write_manifest(dataset.select_parts(dataset.read_rows(shards)), MANIFEST)
        print(f"wrote {MANIFEST}", flush=True)
    parts = dataset.load_manifest(MANIFEST)
    dataset.extract(parts, shards, PARTS)
    print(f"{len(parts)} parts ready in {PARTS}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vcm", description="Engineering drawings to CAD.")
    commands = parser.add_subparsers(required=True, metavar="COMMAND")
    fetch = commands.add_parser("fetch", help="prepare the smoke-test parts")
    fetch.set_defaults(run=cmd_fetch)

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except dataset.DatasetError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
