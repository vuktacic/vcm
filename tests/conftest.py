import json
import sys
from pathlib import Path

import pytest

from vcm import codex

BOX = "import cadquery as cq\nresult = cq.Workplane('XY').box(10, 20, 30, centered=False)\n"


def reply(script=BOX, unresolved=()):
    return json.dumps({"script": script, "unresolved": list(unresolved)})


class FakeCodex:
    def __init__(self, folder: Path):
        self.bin = str(folder / "codex")
        self.record = folder / "calls.jsonl"

    def plays(self, *steps, **overrides):
        scenario = {"steps": list(steps), **overrides}
        Path(self.bin).write_text(
            f"#!{sys.executable}\n"
            f"import sys\nsys.path.insert(0, {str(Path(__file__).parent)!r})\n"
            "import pathlib, fake_codex\n"
            f"sys.exit(fake_codex.main({scenario!r}, pathlib.Path({str(self.record)!r})))\n"
        )
        Path(self.bin).chmod(0o755)
        return self

    @property
    def calls(self):
        if not self.record.exists():
            return []
        return [json.loads(line) for line in self.record.read_text().splitlines()]


@pytest.fixture
def fake_codex(tmp_path, monkeypatch):
    monkeypatch.setattr(codex, "PROFILE", tmp_path / "profile")
    folder = tmp_path / "fake"
    folder.mkdir()
    return FakeCodex(folder).plays({"reply": reply()})


@pytest.fixture
def drawing(tmp_path):
    path = tmp_path / "part-42.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"fake image data")
    return path
