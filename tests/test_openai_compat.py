"""Tests for the OpenAI-compatible VLM server backend (vLLM / llama-server)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from conftest import BOX, reply

from vcm import cli
from vcm.build import Outcome
from vcm.model import RunPaused
from vcm.openai_compat import OpenAICompat


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, code: int, payload: dict):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            assert self.path == "/v1/models"
            self._send(200, {"object": "list", "data": [{"id": "vcm-qwen3.5-2b"}]})

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            length = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(length))
            self.server.calls.append((body, self.headers.get("Authorization")))
            code, payload = self.server.answer
            self._send(code, payload)

    with HTTPServer(("127.0.0.1", 0), Handler) as srv:
        srv.calls = []
        srv.answer = (200, {})
        srv.url = f"http://127.0.0.1:{srv.server_port}/v1"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        yield srv
        srv.shutdown()


def _ok_payload(content: str, finish_reason: str = "stop") -> tuple[int, dict]:
    return (
        200,
        {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {"prompt_tokens": 900, "completion_tokens": 120},
        },
    )


def test_openai_compat_settings_and_generate(server, drawing, tmp_path, monkeypatch):
    monkeypatch.setenv("VCM_OPENAI_API_KEY", "secret-token")
    backend = OpenAICompat("vcm-qwen3.5-2b", server.url, think=False)
    settings = backend.settings()
    assert settings["model"] == "vcm-qwen3.5-2b"
    assert settings["effort"] == "no thinking"
    assert "secret-token" not in json.dumps(settings)

    server.answer = _ok_payload(reply(BOX, ["check fillet"]))
    found = backend.generate(drawing, tmp_path)
    assert found.outcome is Outcome.OK
    assert found.script == BOX
    assert found.unresolved == ["check fillet"]
    assert found.usage == {"input_tokens": 900, "output_tokens": 120}

    (call, auth) = server.calls[0]
    assert auth == "Bearer secret-token"
    assert call["chat_template_kwargs"] == {"enable_thinking": False}
    assert call["response_format"]["type"] == "json_schema"
    user_content = call["messages"][1]["content"]
    assert user_content[0]["type"] == "image_url"
    assert user_content[0]["image_url"]["url"].startswith("data:image/png;base64,")


@pytest.mark.parametrize(
    ("payload", "detail"),
    [
        (_ok_payload("not json"), "Expecting value"),
        (_ok_payload(reply(BOX), finish_reason="length"), "ran out of room"),
    ],
)
def test_bad_replies_count_against_model(server, drawing, tmp_path, payload, detail):
    server.answer = payload
    found = OpenAICompat("vcm-qwen3.5-2b", server.url).generate(drawing, tmp_path)
    assert found.outcome is Outcome.BAD_RESPONSE and detail in found.detail


def test_server_failures_pause_the_run(server, drawing, tmp_path):
    with pytest.raises(RunPaused, match="no model named"):
        OpenAICompat("missing-model", server.url).settings()
    with pytest.raises(RunPaused, match="can't reach"):
        OpenAICompat("vcm-qwen3.5-2b", "http://127.0.0.1:9/v1").settings()

    server.answer = (500, {"error": "cuda oom"})
    with pytest.raises(RunPaused, match="HTTP 500"):
        OpenAICompat("vcm-qwen3.5-2b", server.url).generate(drawing, tmp_path)


def test_cli_parses_openai_model_spec():
    parser = cli.argparse.Namespace(
        model="openai:vcm-qwen3.5-2b",
        ollama_url="http://127.0.0.1:11434",
        api_url="http://127.0.0.1:8000/v1",
        think=True,
    )
    backend = cli._model(parser)
    assert isinstance(backend, OpenAICompat)
    assert backend.name == "vcm-qwen3.5-2b"
    assert backend.think is True
