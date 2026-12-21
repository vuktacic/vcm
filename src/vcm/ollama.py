"""One call per drawing to a model served by Ollama, such as a tuned or untuned Qwen."""

import base64
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from vcm import model
from vcm.build import Outcome
from vcm.model import ModelReply, RunPaused, parse_reply, sha256

URL = "http://127.0.0.1:11434"
# Sampling is left to the model's own settings, as its makers recommend. Greedy decoding makes
# Qwen repeat itself. The seed keeps a run repeatable.
OPTIONS = {"seed": 1, "num_ctx": 16384, "num_predict": 8192}


@dataclass(frozen=True)
class Ollama:
    name: str
    url: str = URL
    think: bool = False

    def _call(self, path: str, body: dict | None = None, timeout: float = 30):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            f"{self.url}{path}", data, {"Content-Type": "application/json"}
        )
        return urllib.request.urlopen(request, timeout=timeout)

    def settings(self) -> dict:
        try:
            with self._call("/api/version") as response:
                version = json.load(response)["version"]
            with self._call("/api/tags") as response:
                installed = {m["name"]: m["digest"] for m in json.load(response)["models"]}
            if self.name in installed:
                with self._call("/api/show", {"model": self.name}) as response:
                    shown = json.load(response).get("parameters", "")
        except OSError as error:
            raise RunPaused(f"can't reach Ollama at {self.url}: {error}") from error
        if self.name not in installed:
            raise RunPaused(f"Ollama has no model named {self.name}")
        return {
            "model": self.name,
            "effort": "thinking" if self.think else "no thinking",
            "weights_digest": installed[self.name],
            "cli_version": f"ollama {version}",
            "options": OPTIONS,
            "sampling": dict(line.split(None, 1) for line in shown.splitlines() if line.strip()),
            "prompt_sha256": sha256(model.INSTRUCTIONS, model.PROMPT.read_text()),
            "schema_sha256": sha256(model.SCHEMA.read_text()),
        }

    def _chat(self, messages: list[dict], out: Path) -> ModelReply:
        body = {
            "model": self.name,
            "stream": True,
            "think": self.think,
            "options": OPTIONS,
            "format": json.loads(model.SCHEMA.read_text()),
            "messages": messages,
        }
        text, last, deadline = "", {}, time.monotonic() + model.CALL_TIMEOUT_S
        try:
            with (
                self._call("/api/chat", body, model.CALL_TIMEOUT_S) as response,
                (out / "events.jsonl").open("wb") as events,
            ):
                for line in response:
                    events.write(line)
                    last = json.loads(line)
                    if "error" in last:
                        raise RunPaused(f"Ollama could not complete the call ({last['error']})")
                    text += last.get("message", {}).get("content", "")
                    if time.monotonic() > deadline:
                        detail = f"no answer after {model.CALL_TIMEOUT_S} s"
                        return ModelReply(Outcome.MODEL_CALL_FAILED, detail)
        except (OSError, ValueError) as error:
            raise RunPaused(f"lost the connection to Ollama ({error})") from error
        if not last.get("done"):
            raise RunPaused("Ollama stopped in the middle of an answer")
        (out / "response.json").write_text(text)
        usage = {
            "input_tokens": last.get("prompt_eval_count", 0),
            "output_tokens": last.get("eval_count", 0),
        }
        if last.get("done_reason") == "length":
            return ModelReply(Outcome.BAD_RESPONSE, "the reply ran out of room", usage=usage)
        try:
            script, unresolved = parse_reply(text)
        except ValueError as error:
            return ModelReply(Outcome.BAD_RESPONSE, str(error), usage=usage)
        return ModelReply(Outcome.OK, "", script, unresolved, usage)

    def _base_messages(self, drawing: Path) -> list[dict]:
        return [
            {"role": "system", "content": model.INSTRUCTIONS},
            {
                "role": "user",
                "content": model.PROMPT.read_text(),
                "images": [base64.b64encode(drawing.read_bytes()).decode()],
            },
        ]

    def generate(self, drawing: Path, out: Path) -> ModelReply:
        return self._chat(self._base_messages(drawing), out)

    def repair(self, drawing: Path, out: Path, *, history: list[dict[str, str]]) -> ModelReply:
        return self._chat([*self._base_messages(drawing), *history], out)
