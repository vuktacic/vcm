"""Command-line entry point."""

import argparse
import json
import shlex
import sys
from pathlib import Path

from vcm import codex, dataset
from vcm.build import build, mismatch
from vcm.sandbox import SandboxUnavailable

DATASET = Path("data/draftforge")
PARTS = Path("data/parts")
MANIFEST = Path("configs/smoke_parts.json")
REFERENCES = Path("runs/references")


def load_parts() -> list[dataset.Part]:
    parts = dataset.load_manifest(MANIFEST)
    if missing := [p.id for p in parts if not (PARTS / p.id / "meta.json").exists()]:
        raise dataset.DatasetError(f"{len(missing)} parts are not extracted; run `vcm fetch`")
    return parts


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


def cmd_references(_args: argparse.Namespace) -> int:
    parts = load_parts()
    matched = 0
    for number, part in enumerate(parts, 1):
        source, out = PARTS / part.id, REFERENCES / part.id
        out.mkdir(parents=True, exist_ok=True)
        result = build(source / "reference.py", out, "reference")
        check = json.loads((source / "meta.json").read_text())["check"]
        problem = result.detail or (result.measurements and mismatch(result.measurements, check))
        matched += not problem
        print(f"[{number}/{len(parts)}] {part.id}: {problem or 'match'}", flush=True)
    print(f"{matched}/{len(parts)} match")
    return 0 if matched == len(parts) else 1


def cmd_setup_codex(_args: argparse.Namespace) -> int:
    codex.write_profile()
    home = shlex.quote(str(codex.PROFILE))
    print(f"Clean Codex profile ready in {codex.PROFILE}\n")
    print("Log in to it once. Your normal Codex setup is not affected:\n")
    print(f"  HOME={home} CODEX_HOME={home} codex login")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vcm", description="Engineering drawings to CAD.")
    commands = parser.add_subparsers(required=True, metavar="COMMAND")
    fetch = commands.add_parser("fetch", help="prepare the smoke-test parts")
    fetch.set_defaults(run=cmd_fetch)
    references = commands.add_parser(
        "references", help="build the reference models and check their published sizes"
    )
    references.set_defaults(run=cmd_references)
    setup = commands.add_parser("setup-codex", help="create the clean Codex profile")
    setup.set_defaults(run=cmd_setup_codex)

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (dataset.DatasetError, SandboxUnavailable) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except codex.RunPaused as paused:
        print(f"paused: {paused}", file=sys.stderr)
        return 3
