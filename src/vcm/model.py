"""What every model under test has in common: one drawing in, one script out.

The prompt and the reply's shape are shared, so scores from different models can be compared.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from vcm.build import Outcome

CALL_TIMEOUT_S = 900
PROMPT = Path(__file__).with_name("prompt.md")
SCHEMA = Path(__file__).with_name("response.schema.json")
INSTRUCTIONS = (
    "You are an expert mechanical CAD engineer. "
    "Answer from the attached drawing alone, without using tools.\n"
)
REPAIRABLE_OUTCOMES = frozenset(
    {
        Outcome.SCRIPT_ERROR,
        Outcome.INVALID_SOLID,
        Outcome.NO_RESULT,
        Outcome.BAD_RESPONSE,
    }
)
MAX_TRACEBACK_CHARS = 1600


def format_repair_message(outcome: Outcome, detail: str, traceback_text: str = "") -> str:
    """Build a concise user follow-up asking the model to fix a failed CAD script."""
    parts = [f"Your previous CadQuery script failed ({outcome})."]
    if detail:
        parts.append(f"Error summary: {detail}")
    tb = traceback_text.strip()
    if tb:
        if len(tb) > MAX_TRACEBACK_CHARS:
            tb = "...\n" + tb[-MAX_TRACEBACK_CHARS:]
        parts.append(f"Execution log / traceback:\n```\n{tb}\n```")
    if outcome is Outcome.INVALID_SOLID:
        parts.append(
            "Make sure `result` is a single valid closed 3D solid "
            "(union all touching bodies cleanly and avoid degenerate cuts or fillets)."
        )
    elif outcome is Outcome.NO_RESULT:
        parts.append("Make sure the script assigns the final CadQuery solid/Workplane to `result`.")
    parts.append(
        "Fix the error while preserving all dimensions from the engineering drawing, "
        "and return the complete corrected JSON object."
    )
    return "\n\n".join(parts)


class RunPaused(Exception):
    """The call could not be made fairly, so it must not count against the model."""


@dataclass(frozen=True)
class ModelReply:
    outcome: Outcome
    detail: str = ""
    script: str | None = None
    unresolved: list[str] = field(default_factory=list)
    usage: dict = field(default_factory=dict)  # input_tokens and output_tokens, at least


class Model(Protocol):
    def settings(self) -> dict:
        """Everything that must stay the same for two calls to be comparable.

        Always has "model", "effort", "prompt_sha256" and "schema_sha256".
        """

    def generate(self, drawing: Path, out: Path) -> ModelReply:
        """Ask once for a script, keeping the raw reply in out. May raise RunPaused."""


def sha256(*texts: str) -> str:
    return hashlib.sha256("\0".join(texts).encode()).hexdigest()


def parse_reply(text: str) -> tuple[str, list[str]]:
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("the reply is not a JSON object")
    script, unresolved = data.get("script"), data.get("unresolved")
    if not isinstance(script, str) or not script.strip():
        raise ValueError("the reply has no script")
    if not isinstance(unresolved, list) or not all(isinstance(u, str) for u in unresolved):
        raise ValueError("`unresolved` is not a list of strings")
    return script, unresolved
