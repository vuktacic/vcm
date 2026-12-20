"""A local model through the same evaluation as Codex, with a stand-in for the Ollama server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from conftest import BOX, reply

from vcm.build import Outcome
from vcm.convert import convert
from vcm.model import RunPaused
from vcm.ollama import Ollama


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, *lines):
            self.send_response(200)
            self.end_headers()
            for line in lines:
                self.wfile.write(json.dumps(line).encode() + b"\n")

        def do_GET(self):
            models = [{"name": "qwen-test", "digest": "abc"}]
            self._send({"version": "9.9", "models": models})

        def do_POST(self):
            length = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(length))
            if self.path == "/api/show":
                self._send({"parameters": "temperature                    1\ntop_k   20"})
                return
            self.server.calls.append(body)
            self._send(*self.server.answer)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.calls = []
        server.url = f"http://127.0.0.1:{server.server_port}"
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield server
        server.shutdown()


def says(text, reason="stop"):
    end = {"done": True, "done_reason": reason, "prompt_eval_count": 700, "eval_count": 90}
    return [{"message": {"content": text[:20]}}, {"message": {"content": text[20:]}}, end]


def test_a_local_model_makes_a_part(server, drawing, tmp_path):
    server.answer = says(reply(BOX, ["no scale"]))
    result = convert(drawing, tmp_path / "out", Ollama("qwen-test", server.url))
    assert result["outcome"] == "ok"
    assert result["unresolved"] == ["no scale"]
    assert result["usage"] == {"input_tokens": 700, "output_tokens": 90}
    assert result["settings"]["weights_digest"] == "abc"
    assert json.loads((tmp_path / "out/response.json").read_text())["script"] == BOX
    (call,) = server.calls
    # The model's own sampling settings, which its makers recommend, are used and recorded.
    assert "temperature" not in call["options"] and len(call["messages"][1]["images"]) == 1
    assert result["settings"]["sampling"] == {"temperature": "1", "top_k": "20"}


@pytest.mark.parametrize(
    ("answer", "detail"),
    [(says("not json"), "Expecting value"), (says(reply(), "length"), "ran out of room")],
)
def test_bad_answers_count_against_the_model(server, drawing, tmp_path, answer, detail):
    server.answer = answer
    found = Ollama("qwen-test", server.url).generate(drawing, tmp_path)
    assert found.outcome is Outcome.BAD_RESPONSE and detail in found.detail


def test_server_problems_pause_the_run(server, drawing, tmp_path):
    server.answer = [{"error": "out of memory"}]
    with pytest.raises(RunPaused, match="out of memory"):
        Ollama("qwen-test", server.url).generate(drawing, tmp_path)
    server.answer = [{"message": {"content": "half an"}}]
    with pytest.raises(RunPaused, match="middle"):
        Ollama("qwen-test", server.url).generate(drawing, tmp_path)
    with pytest.raises(RunPaused, match="no model named"):
        Ollama("other", server.url).settings()
    with pytest.raises(RunPaused, match="can't reach"):
        Ollama("qwen-test", "http://127.0.0.1:9").settings()
