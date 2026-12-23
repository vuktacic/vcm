"""Command-line entry point."""

import argparse
import json
import shlex
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vcm import (
    benchmark,
    codex,
    compare,
    dataset,
    ollama,
    openai_compat,
    score,
    sft_data,
    sft_ollama,
)
from vcm.benchmark import BENCHMARKS
from vcm.build import build, reference_problem
from vcm.check import best_file, check_pair, describe
from vcm.convert import InputError, convert
from vcm.demo import make_server
from vcm.model import Model, RunPaused
from vcm.ollama import Ollama
from vcm.openai_compat import OpenAICompat
from vcm.report import summarise
from vcm.sandbox import SandboxUnavailable
from vcm.smoke import ReferenceMismatch, rescore, run_parts
from vcm.validate import validate

DATASET = Path("data/draftforge")
PARTS = Path("data/parts")
MANIFEST = Path("configs/smoke_parts.json")
RUNS = Path("runs/smoke")
EVAL_RUNS = Path("runs/eval")
SFT_VAL_RUNS = Path("runs/sft/val_evals")
REFERENCES = Path("runs/references")


def load_parts(manifest: Path) -> list[dataset.Part]:
    parts = dataset.load_manifest(manifest)
    if missing := [p.id for p in parts if not (PARTS / p.id / "meta.json").exists()]:
        names = [name for name, b in BENCHMARKS.items() if b.manifest == manifest]
        option = f" --eval {names[0]}" if names else ""
        raise dataset.DatasetError(
            f"{len(missing)} parts are not extracted; run `vcm fetch{option}`"
        )
    return parts


def cmd_fetch(args: argparse.Namespace) -> int:
    print("checking DraftForge files", flush=True)
    name = args.eval
    manifest = BENCHMARKS[name].manifest if name else MANIFEST
    shards = dataset.ensure_shards(DATASET, benchmark.shards(name) if name else dataset.SHARDS)
    if not manifest.exists():
        if name:
            parts = benchmark.select(name, shards)
        else:
            parts = dataset.select_parts(dataset.read_rows(shards))
        dataset.write_manifest(parts, manifest)
        print(f"wrote {manifest}", flush=True)
    parts = dataset.load_manifest(manifest)
    dataset.extract(parts, shards, PARTS)
    if name:
        benchmark.require_frozen(name, parts, PARTS)
    print(f"{len(parts)} parts ready in {PARTS}")
    return 0


def _reference_problem(part: dataset.Part) -> str:
    """Build a reference model, then make sure it matches its published size and itself."""
    source, out = PARTS / part.id, REFERENCES / part.id
    out.mkdir(parents=True, exist_ok=True)
    result = build(source / "reference.py", out, "reference")
    check = json.loads((source / "meta.json").read_text())["check"]
    if problem := reference_problem(result, check):
        return problem
    solid = best_file(out, "reference")
    itself = check_pair(solid, solid, out / "check.log")
    return "" if itself.get("orientation_correct") else describe(itself)


def cmd_references(args: argparse.Namespace) -> int:
    parts = load_parts(BENCHMARKS[args.eval].manifest if args.eval else MANIFEST)
    matched = 0
    with ThreadPoolExecutor(4) as pool:
        problems = pool.map(_reference_problem, parts)
        for number, (part, problem) in enumerate(zip(parts, problems, strict=True), 1):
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


def cmd_convert(args: argparse.Namespace) -> int:
    out: Path = args.out
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise InputError(f"{out} is not empty; choose a new folder")
    existed = out.exists()
    print("asking Codex for a script, then building it; this can take a few minutes", flush=True)
    try:
        result = convert(
            args.drawing,
            out,
            _model(args) if getattr(args, "model", None) else None,
            max_repairs=getattr(args, "repairs", 0),
            verify=getattr(args, "verify", False),
        )
    except (RunPaused, KeyboardInterrupt):
        if (out / "response.json").exists():
            print(f"the model's reply is kept in {out}", flush=True)
        elif out.exists():
            # Everything inside is ours. Clear it so the same command can be repeated.
            for path in out.iterdir():
                path.unlink()
            if not existed:
                out.rmdir()
        raise
    for note in result["unresolved"]:
        print(f"unresolved: {note}")
    if result["outcome"] != "ok":
        print(f"failed: {result['outcome']}: {result['detail']}")
        return 1
    print(f"wrote {out / 'generated.py'} and {out / 'generated.step'}")
    print("This is a valid solid, but it has not been checked against the drawing.")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    for path in (args.reference, args.generated):
        if not path.is_file():
            raise InputError(f"file not found: {path}")
    with tempfile.TemporaryDirectory(prefix="vcm-") as tmp:
        result = check_pair(args.reference, args.generated, Path(tmp, "check.log"))
    print(describe(result))
    if result["status"] != "checked":
        return 2
    return 0 if result["orientation_correct"] else 1


def cmd_smoke(args: argparse.Namespace) -> int:
    run = run_parts(load_parts(MANIFEST), PARTS, RUNS, args.resume)
    print(summarise(run))
    print('"Valid" does not mean "correct"; compare the models in the report.')
    print(f"report: {run / 'report.html'}")
    return 0


def _model(args: argparse.Namespace) -> Model:
    if args.model == "codex":
        return codex.Codex()
    service, _, name = args.model.partition(":")
    if service == "ollama" and name:
        return Ollama(name, args.ollama_url, args.think)
    if service == "openai" and name:
        return OpenAICompat(name, args.api_url, args.think)
    raise InputError(f"unknown model {args.model}; use codex, ollama:NAME, or openai:NAME")


def cmd_validate_checker(args: argparse.Namespace) -> int:
    parts = load_parts(args.parts)
    found = validate(parts, PARTS, args.out)
    for verdict, count in sorted(found["totals"].items()):
        print(f"{verdict}: {count}")
    print(f"details: {args.out / 'summary.json'}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    if args.rebuild and not args.rescore:
        raise InputError("--rebuild needs --rescore RUN")
    if args.rescore:
        run = args.rescore
        rescore(run, PARTS if args.rebuild else None)
    elif not args.benchmark:
        raise InputError(f"say which benchmark: {' or '.join(BENCHMARKS)}")
    else:
        parts = load_parts(BENCHMARKS[args.benchmark].manifest)
        benchmark.require_frozen(args.benchmark, parts, PARTS)
        run = run_parts(
            parts,
            PARTS,
            EVAL_RUNS,
            args.resume,
            _model(args),
            kind="eval",
            benchmark=args.benchmark,
            max_repairs=args.repairs,
            verify=args.verify,
        )
    totals = score.totals(run)
    print(score.summarise(totals))
    print(f"report: {run / 'report.html'}")
    return 1 if totals["unfinished"] else 0


def cmd_sft_prepare(args: argparse.Namespace) -> int:
    families = tuple(args.families.split(",")) if args.families else sft_data.ALL_FAMILIES
    info = sft_data.prepare_bundle(
        DATASET,
        args.out,
        preset=args.preset,
        families=families,
        script_variant=args.script_variant,
        include_dirty=args.include_dirty,
        thinking_mode=args.thinking,
        seed=args.seed,
        parts_root=PARTS if PARTS.is_dir() else None,
    )
    c = info["counts"]
    a = info["audit"]
    print(
        f"prepared {args.preset} bundle in {args.out}: "
        f"{c['train_rows']} train ({c['train_parts']} parts), "
        f"{c['val_rows']} val ({c['val_parts']} parts)"
    )
    print(
        f"audit: excluded {a['excluded_forbidden_part']} forbidden, "
        f"{a['excluded_benchmark_twin']} benchmark twins, "
        f"{a['excluded_val_part']} val parts"
    )
    return 0


def cmd_sft_import_ollama(args: argparse.Namespace) -> int:
    record = sft_ollama.import_to_ollama(
        args.export_dir,
        args.name,
        require_mmproj=not args.allow_no_mmproj,
    )
    print(f"imported {record['ollama_name']} from {args.export_dir}")
    print(f"evaluate with: uv run vcm eval broad --model ollama:{record['ollama_name']}")
    return 0


def _ensure_extracted(parts: list[dataset.Part]) -> None:
    missing = [p for p in parts if not (PARTS / p.id / "meta.json").exists()]
    if not missing:
        return
    shards = sft_data.train_shards(DATASET, {p.family for p in missing})
    dataset.extract(missing, shards, PARTS)


def cmd_sft_eval_val(args: argparse.Namespace) -> int:
    if args.rebuild and not args.rescore:
        raise InputError("--rebuild needs --rescore RUN")
    if args.rescore:
        run = args.rescore
        rescore(run, PARTS if args.rebuild else None)
    else:
        parts = sft_data.ensure_val_manifest(DATASET, args.manifest)
        if args.per_family is not None:
            if args.per_family <= 0:
                raise InputError("--per-family must be positive")
            counts: dict[str, int] = {}
            trimmed: list[dataset.Part] = []
            for p in parts:
                if counts.get(p.family, 0) < args.per_family:
                    trimmed.append(p)
                    counts[p.family] = counts.get(p.family, 0) + 1
            parts = trimmed
        _ensure_extracted(parts)
        run = run_parts(
            parts,
            PARTS,
            SFT_VAL_RUNS,
            args.resume,
            _model(args),
            kind="eval",
            benchmark="sft_val",
            max_repairs=args.repairs,
            verify=args.verify,
        )
    totals = score.totals(run)
    print(score.summarise(totals))
    print(f"report: {run / 'report.html'}")
    return 1 if totals["unfinished"] else 0


def cmd_compare(args: argparse.Namespace) -> int:
    labels = args.label or []
    if labels and len(labels) != len(args.runs):
        raise InputError("--label must be given once per run (or omitted)")
    loaded = [
        compare.load_run(path, labels[i] if labels else None) for i, path in enumerate(args.runs)
    ]
    report = compare.compare_runs(loaded)
    md = compare.render_markdown(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    print(md, end="")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    try:
        server = make_server(RUNS.parent / "demo", args.port)
    except OSError as error:
        raise InputError(f"can't use port {args.port} ({error.strerror}); try --port") from error
    print(f"open http://localhost:{args.port} in your browser; Ctrl-C stops it", flush=True)
    server.serve_forever()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vcm", description="Engineering drawings to CAD.")
    commands = parser.add_subparsers(required=True, metavar="COMMAND")
    fetch = commands.add_parser("fetch", help="prepare the smoke-test parts")
    which_parts = {"choices": BENCHMARKS, "help": "a benchmark's 100 held-out parts instead"}
    fetch.add_argument("--eval", **which_parts)
    fetch.set_defaults(run=cmd_fetch)
    references = commands.add_parser(
        "references", help="build the reference models and check their published sizes"
    )
    references.add_argument("--eval", **which_parts)
    references.set_defaults(run=cmd_references)
    setup = commands.add_parser("setup-codex", help="create the clean Codex profile")
    setup.set_defaults(run=cmd_setup_codex)
    convert_one = commands.add_parser("convert", help="convert one PNG or JPEG drawing")
    convert_one.add_argument("drawing", type=Path)
    convert_one.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    convert_one.add_argument("--model", default="codex", help="codex, ollama:NAME, or openai:NAME")
    convert_one.add_argument("--ollama-url", default=ollama.URL, metavar="URL")
    convert_one.add_argument("--api-url", default=openai_compat.URL, metavar="URL")
    convert_one.add_argument("--think", action="store_true")
    convert_one.add_argument(
        "--repairs",
        type=int,
        default=0,
        help="retry failed scripts with their traceback up to N times (default: 0)",
    )
    convert_one.add_argument(
        "--verify",
        action="store_true",
        help="also show valid solids their own measurements; uses the --repairs turns",
    )
    convert_one.set_defaults(run=cmd_convert)
    check = commands.add_parser("check", help="check a STEP model against its reference")
    check.add_argument("reference", type=Path)
    check.add_argument("generated", type=Path)
    check.set_defaults(run=cmd_check)
    smoke = commands.add_parser("smoke", help="convert all the selected parts and report")
    smoke.add_argument("--resume", type=Path, metavar="RUN", help="continue a stopped run")
    smoke.set_defaults(run=cmd_smoke)
    evaluate = commands.add_parser("eval", help="convert and check a benchmark's held-out parts")
    evaluate.add_argument("benchmark", nargs="?", choices=BENCHMARKS)
    evaluate.add_argument("--model", default="codex", help="codex, ollama:NAME, or openai:NAME")
    evaluate.add_argument("--ollama-url", default=ollama.URL, metavar="URL")
    evaluate.add_argument("--api-url", default=openai_compat.URL, metavar="URL")
    evaluate.add_argument(
        "--think", action="store_true", help="let an Ollama/OpenAI-compat model think first"
    )
    evaluate.add_argument(
        "--repairs",
        type=int,
        default=0,
        help="retry failed scripts with their traceback up to N times (default: 0)",
    )
    evaluate.add_argument(
        "--verify",
        action="store_true",
        help="also show valid solids their own measurements; uses the --repairs turns",
    )
    which = evaluate.add_mutually_exclusive_group()
    which.add_argument("--resume", type=Path, metavar="RUN", help="continue a stopped run")
    which.add_argument(
        "--rescore", type=Path, metavar="RUN", help="check a saved run again, with no model calls"
    )
    evaluate.add_argument(
        "--rebuild", action="store_true", help="with --rescore, run the saved scripts again first"
    )
    evaluate.set_defaults(run=cmd_eval)
    trial = commands.add_parser(
        "validate-checker", help="test the checker on training parts with known answers"
    )
    trial.add_argument("--parts", type=Path, default=Path("configs/checker_parts.json"))
    trial.add_argument("--out", type=Path, default=Path("runs/checker/latest"))
    trial.set_defaults(run=cmd_validate_checker)
    sft = commands.add_parser("sft", help="prepare SFT datasets, import models, and check on val")
    sft_cmds = sft.add_subparsers(required=True, metavar="SFT_COMMAND")
    sft_prep = sft_cmds.add_parser("prepare", help="build a leak-audited SFT dataset bundle")
    sft_prep.add_argument("--preset", choices=sft_data.PRESETS, default="starter")
    sft_prep.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    sft_prep.add_argument(
        "--families", help="comma-separated family list (default: all 20 clean families)"
    )
    sft_prep.add_argument("--script-variant", choices=sft_data.SCRIPT_VARIANTS, default="canonical")
    sft_prep.add_argument(
        "--include-dirty", action="store_true", help="also add dirty copies of selected train parts"
    )
    sft_prep.add_argument("--thinking", choices=sft_data.THINKING_MODES, default="none")
    sft_prep.add_argument("--seed", type=int, default=sft_data.SFT_TRAIN_SEED)
    sft_prep.set_defaults(run=cmd_sft_prepare)

    sft_imp = sft_cmds.add_parser(
        "import-ollama", help="generate a Qwen3.5 Modelfile and register GGUF weights in Ollama"
    )
    sft_imp.add_argument("export_dir", type=Path, help="folder containing exported .gguf files")
    sft_imp.add_argument("--name", required=True, help="Ollama model tag, e.g. vcm-qwen3.5-2b-sft")
    sft_imp.add_argument(
        "--allow-no-mmproj",
        action="store_true",
        help="allow importing without a vision mmproj*.gguf file (text-only tests)",
    )
    sft_imp.set_defaults(run=cmd_sft_import_ollama)

    sft_val = sft_cmds.add_parser(
        "eval-val",
        help="convert and check the train-derived validation split (never touches benchmarks)",
    )
    sft_val.add_argument("--manifest", type=Path, default=sft_data.VAL_MANIFEST)
    sft_val.add_argument(
        "--per-family", type=int, help="limit to the first N validation parts per family"
    )
    sft_val.add_argument(
        "--model", default="ollama:qwen3.5:2b", help="codex, ollama:NAME, or openai:NAME"
    )
    sft_val.add_argument("--ollama-url", default=ollama.URL, metavar="URL")
    sft_val.add_argument("--api-url", default=openai_compat.URL, metavar="URL")
    sft_val.add_argument("--think", action="store_true")
    sft_val.add_argument(
        "--repairs",
        type=int,
        default=0,
        help="retry failed scripts with their traceback up to N times (default: 0)",
    )
    sft_val.add_argument(
        "--verify",
        action="store_true",
        help="also show valid solids their own measurements; uses the --repairs turns",
    )
    val_which = sft_val.add_mutually_exclusive_group()
    val_which.add_argument("--resume", type=Path, metavar="RUN", help="continue a stopped run")
    val_which.add_argument(
        "--rescore", type=Path, metavar="RUN", help="recheck without model calls"
    )
    sft_val.add_argument(
        "--rebuild", action="store_true", help="with --rescore, rerun scripts first"
    )
    sft_val.set_defaults(run=cmd_sft_eval_val)

    cmp_cmd = commands.add_parser(
        "compare", help="compare two or more eval runs on the same benchmark"
    )
    cmp_cmd.add_argument("runs", nargs="+", type=Path, help="baseline run first, then candidates")
    cmp_cmd.add_argument(
        "--label", action="append", help="friendly label for each run (repeat in order)"
    )
    cmp_cmd.add_argument("--out", type=Path, help="write Markdown report to this path")
    cmp_cmd.add_argument("--json", type=Path, help="write structured comparison JSON to this path")
    cmp_cmd.set_defaults(run=cmd_compare)

    demo = commands.add_parser("demo", help="open a one-page demo in the browser")
    demo.add_argument("--port", type=int, default=8000)
    demo.set_defaults(run=cmd_demo)

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (dataset.DatasetError, InputError, ReferenceMismatch, SandboxUnavailable) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except RunPaused as paused:
        print(f"paused: {paused}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print("stopped", file=sys.stderr)
        return 130
