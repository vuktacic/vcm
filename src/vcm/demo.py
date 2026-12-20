"""A one-page local demo: drawing in, spinning 3D part out."""

import base64
import json
import tempfile
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from vcm.codex import Codex
from vcm.convert import InputError, convert
from vcm.model import RunPaused
from vcm.sandbox import SandboxUnavailable, run_worker

PAGE = Path(__file__).with_name("demo.html")
MAX_UPLOAD = 20 * 1024 * 1024


def _convert(image: bytes, runs: Path, codex_bin: str) -> dict:
    out = runs / datetime.now().strftime("%Y-%m-%d-%H%M%S-%f")
    with tempfile.TemporaryDirectory(prefix="vcm-") as tmp:
        drawing = Path(tmp, "drawing")
        drawing.write_bytes(image)
        try:
            result = convert(drawing, out, Codex(codex_bin))
            if result["outcome"] != "ok":
                return {"error": f"{result['outcome']}: {result['detail']}"}
            run_worker("mesh", out / "generated.step", Path(tmp), out / "mesh.log")
        except InputError:
            kind = "PDFs aren't supported yet. " if image.startswith(b"%PDF") else ""
            return {"error": f"{kind}Please choose a PNG or JPEG drawing."}
        except (RunPaused, SandboxUnavailable) as error:
            return {"error": str(error)}
        stl = Path(tmp, "model.stl")
        if not stl.is_file():
            return {"error": "The part was made, but it could not be displayed."}
        box = result["measurements"]["bbox_mm"]
        return {
            "stl": base64.b64encode(stl.read_bytes()).decode(),
            "size": [round(box[i + 3] - box[i], 2) for i in range(3)],
        }


def make_server(runs: Path, port: int = 8000, codex_bin: str = "codex") -> HTTPServer:
    """A server only this computer can reach. It handles one conversion at a time."""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, content: bytes, kind: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def _is_local(self) -> bool:
            return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

        def do_GET(self) -> None:
            if self.path != "/" or not self._is_local():
                return self.send_error(404)
            self._send(PAGE.read_bytes(), "text/html; charset=utf-8")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            # Other sites can't add this header, so they can't spend the user's quota.
            if self.path != "/convert" or not self._is_local() or "X-VCM" not in self.headers:
                return self.send_error(403)
            if length > MAX_UPLOAD:
                return self.send_error(413)
            reply = _convert(self.rfile.read(length), runs, codex_bin)
            self._send(json.dumps(reply).encode(), "application/json")

        def log_message(self, *_args) -> None:
            pass

    return HTTPServer(("127.0.0.1", port), Handler)
