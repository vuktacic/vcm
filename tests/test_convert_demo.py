"""The demo page's server: fake Codex, real sandbox."""

import base64
import json
import struct
import threading
import urllib.error
import urllib.request

import pytest

from vcm.demo import make_server

PNG = b"\x89PNG\r\n\x1a\n" + b"fake image data"


@pytest.fixture
def post(fake_codex, tmp_path):
    server = make_server(tmp_path / "demo", port=0, codex_bin=fake_codex.bin)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"

    def _post(body, headers=None):
        headers = {"X-VCM": "1"} if headers is None else headers
        request = urllib.request.Request(f"{url}/convert", data=body, headers=headers)
        return json.load(urllib.request.urlopen(request, timeout=60))

    _post.url = url
    yield _post
    server.shutdown()
    server.server_close()


def test_page_loads(post):
    assert b"<canvas" in urllib.request.urlopen(post.url).read()


def test_drawing_becomes_a_mesh(post):
    result = post(PNG)
    stl = base64.b64decode(result["stl"])
    (triangles,) = struct.unpack_from("<I", stl, 80)
    assert triangles == 12  # a box
    assert len(stl) == 84 + 50 * triangles
    assert result["size"] == [10, 20, 30]


@pytest.mark.parametrize(
    ("body", "step", "message"),
    [
        (b"%PDF-1.7", {}, "PDF"),
        (PNG, {"failure": "You've hit your usage limit."}, "usage limit"),
        (PNG, {"reply": '{"script": "1/0", "unresolved": []}'}, "ZeroDivisionError"),
    ],
)
def test_problems_are_explained(post, fake_codex, body, step, message):
    fake_codex.plays(step)
    assert message in post(body)["error"]


@pytest.mark.parametrize("headers", [{}, {"X-VCM": "1", "Host": "evil.example"}])
def test_other_websites_cannot_start_a_conversion(post, fake_codex, headers):
    with pytest.raises(urllib.error.HTTPError, match="403"):
        post(PNG, headers)
    assert fake_codex.calls == []
