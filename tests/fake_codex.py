"""Stand-in for the Codex CLI. conftest.py wraps it with a SCENARIO for each test.

Event shapes follow codex-rs/exec/src/exec_events.rs.
"""

import json
import os
import signal
import sys
import time
from pathlib import Path

USAGE = {
    "input_tokens": 9000,
    "cached_input_tokens": 0,
    "cache_write_input_tokens": 0,
    "output_tokens": 1200,
    "reasoning_output_tokens": 800,
}

MODELS = [
    {"slug": "gpt-other", "tool_mode": "code_mode_only"},
    {
        "slug": "gpt-6.3-astra",
        "tool_mode": "code_mode_only",
        "apply_patch_tool_type": "freeform",
        "experimental_supported_tools": ["clock"],
        "context_window": 272000,
    },
]


def emit(event):
    print(json.dumps(event), flush=True)


def item(kind, **fields):
    emit({"type": "item.completed", "item": {"id": "item_0", "type": kind, **fields}})


def main(scenario: dict, record: Path) -> int:
    args = sys.argv[1:]
    if args == ["--version"]:
        updated = record.with_name("updated")
        version = scenario.get("version", "codex-cli 0.0.0-fake")
        print(updated.read_text() if updated.exists() else version)
        return 0

    if args[:2] == ["debug", "models"]:
        print(json.dumps({"models": scenario.get("models", MODELS)}))
        return 0

    folder = Path(args[args.index("-C") + 1])
    with record.open("a") as f:
        call = {
            "args": args,
            "env": dict(os.environ),
            "files": sorted(p.name for p in folder.iterdir()),
            "prompt": sys.stdin.read(),
        }
        f.write(json.dumps(call) + "\n")
    calls = len(record.read_text().splitlines())
    # A list of steps is played one per call; a single step is repeated.
    steps = scenario["steps"]
    step = steps[min(calls, len(steps)) - 1]

    if "updates_to" in step:
        record.with_name("updated").write_text(step["updates_to"])
    emit({"type": "thread.started", "thread_id": "fake"})
    emit({"type": "turn.started"})
    if "warning" in step:
        emit({"type": "error", "message": step["warning"]})
    if step.get("hang"):
        time.sleep(60)
    if step.get("interrupt"):
        os.kill(os.getppid(), signal.SIGINT)
        time.sleep(20)
    for kind in step.get("items", []):
        item(kind)
    if "stderr" in step:
        print(step["stderr"], file=sys.stderr)
        return 1
    if "failure" in step:
        emit({"type": "error", "message": step["failure"]})
        emit({"type": "turn.failed", "error": {"message": step["failure"]}})
        return 1
    item("reasoning", text="looking at the drawing")
    item("agent_message", text=step["reply"])
    Path(args[args.index("-o") + 1]).write_text(step["reply"])
    emit({"type": "turn.completed", "usage": USAGE})
    return 0
