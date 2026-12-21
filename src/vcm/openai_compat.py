"""One call per drawing to an OpenAI-compatible VLM server (vLLM, llama-server, etc.)."""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from vcm import model
from vcm.build import Outcome
from vcm.model import ModelReply, RunPaused, parse_reply, sha256

URL = "http://127.0.0.1:8000/v1"
# Mirrors Ollama's Qwen3.5 sampling settings so cloud bf16 and local GGUF evals align.
SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "presence_penalty": 1.5,
    "max_tokens": 8192,
    "seed": 1,
}


def _mime_type(drawing: Path) -> str:
    return "image/jpeg" if drawing.suffix.lower() in (".jpg", ".jpeg") else "image/png"


@dataclass(frozen=True)
class OpenAICompat:
    name: str
    url: str = URL
    think: bool = False
    api_key_env: str = "VCM_OPENAI_API_KEY"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if token := os.environ.get(self.api_key_env):
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _call(self, path: str, body: dict | None = None, timeout: float = 30):
        base = self.url.rstrip("/")
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(f"{base}{path}", data, self._headers())
        return urllib.request.urlopen(request, timeout=timeout)

    def settings(self) -> dict:
        try:
            with self._call("/models") as response:
                payload = json.load(response)
        except (OSError, ValueError) as error:
            raise RunPaused(f"can't reach OpenAI-compatible server at {self.url}: {error}") from (
                error
            )
        models = {m["id"]: m for m in payload.get("data", []) if isinstance(m, dict) and "id" in m}
        if self.name not in models:
            raise RunPaused(
                f"server at {self.url} has no model named {self.name} "
                f"(available: {', '.join(sorted(models)) or 'none'})"
            )
        return {
            "model": self.name,
            "backend": "openai-compat",
            "api_url": self.url.rstrip("/"),
            "effort": "thinking" if self.think else "no thinking",
            "sampling": dict(SAMPLING),
            "prompt_sha256": sha256(model.INSTRUCTIONS, model.PROMPT.read_text()),
            "schema_sha256": sha256(model.SCHEMA.read_text()),
        }

    def _base_messages(self, drawing: Path) -> list[dict]:
        encoded = base64.b64encode(drawing.read_bytes()).decode()
        data_uri = f"data:{_mime_type(drawing)};base64,{encoded}"
        return [
            {"role": "system", "content": model.INSTRUCTIONS},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": model.PROMPT.read_text()},
                ],
            },
        ]

    def _chat(self, messages: list[dict], out: Path) -> ModelReply:
        schema = json.loads(model.SCHEMA.read_text())
        body = {
            "model": self.name,
            **SAMPLING,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "vcm_cadquery", "strict": True, "schema": schema},
            },
            "chat_template_kwargs": {"enable_thinking": self.think},
            "messages": messages,
        }
        try:
            with self._call("/chat/completions", body, model.CALL_TIMEOUT_S) as response:
                raw_bytes = response.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:300]
            raise RunPaused(f"server HTTP {error.code}: {detail}") from error
        except OSError as error:
            raise RunPaused(f"lost the connection to {self.url} ({error})") from error

        (out / "events.jsonl").write_bytes(raw_bytes + b"\n")
        try:
            data = json.loads(raw_bytes)
        except ValueError as error:
            raise RunPaused(f"server returned invalid JSON ({error})") from error
        if "error" in data:
            raise RunPaused(f"server could not complete the call ({data['error']})")
        choices = data.get("choices") or []
        if not choices:
            raise RunPaused("server returned no choices")

        choice = choices[0]
        text = (choice.get("message") or {}).get("content") or ""
        (out / "response.json").write_text(text)
        raw_usage = data.get("usage") or {}
        usage = {
            "input_tokens": int(raw_usage.get("prompt_tokens", 0)),
            "output_tokens": int(raw_usage.get("completion_tokens", 0)),
        }
        if choice.get("finish_reason") == "length":
            return ModelReply(Outcome.BAD_RESPONSE, "the reply ran out of room", usage=usage)
        try:
            script, unresolved = parse_reply(text)
        except ValueError as error:
            return ModelReply(Outcome.BAD_RESPONSE, str(error), usage=usage)
        return ModelReply(Outcome.OK, "", script, unresolved, usage)

    def generate(self, drawing: Path, out: Path) -> ModelReply:
        return self._chat(self._base_messages(drawing), out)

    def repair(self, drawing: Path, out: Path, *, history: list[dict[str, str]]) -> ModelReply:
        return self._chat([*self._base_messages(drawing), *history], out)
