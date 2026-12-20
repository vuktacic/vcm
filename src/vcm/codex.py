"""One tool-free Codex call per drawing, from a profile isolated from the user's own."""

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from vcm.build import Outcome

MODEL = "gpt-6.3-astra"
EFFORT = "medium"
CALL_TIMEOUT_S = 900
PROFILE = Path.home() / ".local/share/vcm/codex-home"
PROMPT = Path(__file__).with_name("prompt.md")
SCHEMA = Path(__file__).with_name("response.schema.json")

INSTRUCTIONS = (
    "You are an expert mechanical CAD engineer. "
    "Answer from the attached drawing alone, without using tools.\n"
)
DISABLED_FEATURES = (
    "shell_tool",
    "view_image",
    "apps",
    "plugins",
    "memories",
    "image_generation",
    "browser_use",
    "computer_use",
    "goals",
    "tool_suggest",
    "sleep_tool",
    "hooks",
)
CONFIG = f"""\
# Written by vcm. Edits are overwritten.
model = "{MODEL}"
model_reasoning_effort = "{EFFORT}"
model_instructions_file = "PROFILE/instructions.md"
model_catalog_json = "PROFILE/model-catalog.json"
web_search = "disabled"
approval_policy = "never"
project_doc_max_bytes = 0

[features]
{"".join(f"{name} = false\n" for name in DISABLED_FEATURES)}
[agents]
enabled = false
"""
# Codex gives some models a code-running tool through their catalog entry, whatever the
# features above say, so the profile carries a copy of our model's entry without it.
TOOL_FREE_ENTRY = {
    "tool_mode": "direct",
    "apply_patch_tool_type": None,
    "experimental_supported_tools": [],
}

# Anything else in the event log means the model did more than look and answer.
TOOL_FREE_ITEMS = {"agent_message", "reasoning", "error"}

# A call that ends without an answer counts against the model only when the message blames
# the request or the output. Outages come in too many wordings to list, so the rest pause.
MODEL_FAULTS = (
    r"content policy|flagged|context (window|length)|invalid (content|output|prompt)"
    r"|max(imum)? output"
)
PAUSES = (
    (r"usage limit|rate limit|quota|\b429\b", "Codex usage limit reached"),
    (
        r"\b401\b|unauthorized|not logged in|codex login|refresh token|sign in again",
        "Codex is not logged in; run `vcm setup-codex`",
    ),
    (
        r"error sending request|stream disconnected|connection (refused|reset)|dns error",
        "lost the connection to Codex",
    ),
)


class RunPaused(Exception):
    """The call could not be made fairly, so it must not count against the model."""


@dataclass(frozen=True)
class ModelReply:
    outcome: Outcome
    detail: str = ""
    script: str | None = None
    unresolved: list[str] = field(default_factory=list)
    usage: dict = field(default_factory=dict)


def write_profile(codex_bin: str = "codex") -> None:
    """Write our configuration into PROFILE, leaving any saved login alone."""
    PROFILE.mkdir(parents=True, exist_ok=True, mode=0o700)  # Codex needs it to exist
    (PROFILE / "model-catalog.json").write_text(_tool_free_catalog(codex_bin))
    (PROFILE / "instructions.md").write_text(INSTRUCTIONS)
    (PROFILE / "config.toml").write_text(CONFIG.replace("PROFILE", str(PROFILE)))


def _tool_free_catalog(codex_bin: str) -> str:
    # --bundled keeps this fixed for a given CLI version.
    models = json.loads(_run_codex(codex_bin, "debug", "models", "--bundled"))["models"]
    entry = next((m for m in models if m["slug"] == MODEL), None)
    if entry is None:
        raise RunPaused(f"this version of the Codex CLI does not offer {MODEL}")
    return json.dumps({"models": [entry | TOOL_FREE_ENTRY]}, sort_keys=True)


def _run_codex(codex_bin: str, *args: str) -> str:
    """Output of a local Codex command that makes no model call."""
    try:
        return subprocess.run(
            [codex_bin, *args],
            capture_output=True,
            text=True,
            check=True,
            env=_environment(),
            timeout=30,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        raise RunPaused(f"the Codex CLI is not installed or does not start: {error}") from error


def _environment() -> dict[str, str]:
    kept = {k: os.environ[k] for k in ("PATH", "LANG") if k in os.environ}
    return {**kept, "HOME": str(PROFILE), "CODEX_HOME": str(PROFILE)}


def _sha256(*texts: str) -> str:
    return hashlib.sha256("\0".join(texts).encode()).hexdigest()


def settings(codex_bin: str = "codex") -> dict[str, str]:
    """Everything that must stay the same for two calls to be comparable."""
    write_profile(codex_bin)
    return {
        "model": MODEL,
        "effort": EFFORT,
        "cli_version": _run_codex(codex_bin, "--version"),
        "prompt_sha256": _sha256(PROMPT.read_text()),
        "profile_sha256": _sha256(
            CONFIG, INSTRUCTIONS, (PROFILE / "model-catalog.json").read_text()
        ),
        "schema_sha256": _sha256(SCHEMA.read_text()),
    }


def _read_events(path: Path) -> list[dict]:
    events = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _failure_message(events: list[dict], stderr: str) -> str:
    for event in reversed(events):
        if event.get("type") == "turn.failed":
            return event.get("error", {}).get("message", "")
        if event.get("type") == "error":
            return event.get("message", "")
    return stderr.strip()[-500:] or "Codex ended without an answer"


def _parse(text: str) -> tuple[str, list[str]]:
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("the reply is not a JSON object")
    script, unresolved = data.get("script"), data.get("unresolved")
    if not isinstance(script, str) or not script.strip():
        raise ValueError("the reply has no script")
    if not isinstance(unresolved, list) or not all(isinstance(u, str) for u in unresolved):
        raise ValueError("`unresolved` is not a list of strings")
    return script, unresolved


def generate(drawing: Path, out: Path, codex_bin: str = "codex") -> ModelReply:
    """Ask Codex once for a script. Raises RunPaused for account or network problems."""
    write_profile(codex_bin)
    events_path, stderr_path, response = (
        out / name for name in ("events.jsonl", "codex.stderr", "response.json")
    )
    image = f"drawing{drawing.suffix.lower()}"
    with tempfile.TemporaryDirectory(prefix="vcm-codex-") as folder:
        shutil.copyfile(drawing, Path(folder, image))
        command = [
            *(codex_bin, "exec", "--ephemeral", "--skip-git-repo-check", "--ignore-rules"),
            *("-s", "read-only", "-m", MODEL, "-C", folder),
            *("--output-schema", str(SCHEMA.resolve()), "-i", image),
            *("-o", str(response.resolve()), "--json", "-"),
        ]
        with (
            PROMPT.open("rb") as prompt,
            events_path.open("wb") as events_file,
            stderr_path.open("wb") as stderr_file,
        ):
            process = subprocess.Popen(
                command,
                stdin=prompt,
                stdout=events_file,
                stderr=stderr_file,
                cwd=folder,
                env=_environment(),
                start_new_session=True,
            )
            timed_out = False
            try:
                process.wait(CALL_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()

    events = _read_events(events_path)
    usage = next((e["usage"] for e in events if e.get("type") == "turn.completed"), {})
    items = [e["item"].get("type") for e in events if isinstance(e.get("item"), dict)]
    if tools := sorted({str(kind) for kind in items} - TOOL_FREE_ITEMS):
        return ModelReply(Outcome.TOOL_USE, f"used {', '.join(tools)}", usage=usage)
    if timed_out:
        detail = f"no answer after {CALL_TIMEOUT_S} s"
        if problems := [e.get("message", "") for e in events if e.get("type") == "error"]:
            raise RunPaused(f"{detail}; Codex last reported: {problems[-1]}")
        return ModelReply(Outcome.MODEL_CALL_FAILED, detail)
    if process.returncode != 0 or not usage:
        message = _failure_message(events, stderr_path.read_text(errors="replace"))
        for pattern, reason in PAUSES:
            if re.search(pattern, message, re.IGNORECASE):
                raise RunPaused(f"{reason} ({message})")
        if re.search(MODEL_FAULTS, message, re.IGNORECASE):
            return ModelReply(Outcome.MODEL_CALL_FAILED, message, usage=usage)
        raise RunPaused(f"Codex could not complete the call ({message})")
    try:
        script, unresolved = _parse(response.read_text())
    except (OSError, ValueError) as error:
        return ModelReply(Outcome.BAD_RESPONSE, str(error), usage=usage)
    return ModelReply(Outcome.OK, "", script, unresolved, usage)
