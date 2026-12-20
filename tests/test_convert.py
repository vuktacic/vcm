"""`vcm convert` from the command line: fake Codex, real sandbox."""

import json
import os
from pathlib import Path

import pytest
from conftest import reply

from vcm.cli import main


@pytest.fixture
def cli(fake_codex, monkeypatch):
    monkeypatch.setenv("PATH", f"{Path(fake_codex.bin).parent}:{os.environ['PATH']}")
    return lambda drawing, out: main(["convert", str(drawing), "--out", str(out)])


def test_convert_ok(cli, fake_codex, drawing, tmp_path, capsys):
    fake_codex.plays({"reply": reply(unresolved=["corner radius not shown"])})
    out = tmp_path / "new" / "out"
    assert cli(drawing, out) == 0
    assert (out / "generated.py").exists()
    assert (out / "generated.step").exists()
    assert (out / "drawing.png").read_bytes() == drawing.read_bytes()
    result = json.loads((out / "result.json").read_text())
    assert result["outcome"] == "ok"
    assert result["unresolved"] == ["corner radius not shown"]
    assert result["usage"]["output_tokens"] == 1200
    assert result["measurements"]["volume_mm3"] == pytest.approx(6000, abs=0.01)
    assert result["seconds"] > 0
    assert result["settings"]["model"] == "gpt-6.3-astra"
    printed = capsys.readouterr().out
    assert "corner radius not shown" in printed
    assert "not been checked against the drawing" in printed


def test_convert_named_failure(cli, fake_codex, drawing, tmp_path, capsys):
    fake_codex.plays({"reply": reply("raise ValueError('bad radius')")})
    assert cli(drawing, tmp_path / "out") == 1
    printed = capsys.readouterr().out
    assert "script_error" in printed and "bad radius" in printed
    result = json.loads((tmp_path / "out" / "result.json").read_text())
    assert result["outcome"] == "script_error"


def test_model_failure_skips_the_build(cli, fake_codex, drawing, tmp_path):
    fake_codex.plays({"items": ["command_execution"], "reply": reply()})
    assert cli(drawing, tmp_path / "out") == 1
    result = json.loads((tmp_path / "out" / "result.json").read_text())
    assert result["outcome"] == "tool_use"
    assert result["measurements"] is None
    assert not (tmp_path / "out" / "generated.step").exists()


def test_jpeg_with_wrong_extension(cli, fake_codex, tmp_path):
    photo = tmp_path / "scan.png"
    photo.write_bytes(b"\xff\xd8\xff\xe0 jpeg data")
    assert cli(photo, tmp_path / "out") == 0
    assert fake_codex.calls[0]["files"] == ["drawing.jpg"]


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("part.pdf", b"%PDF-1.7 ...", "PDF"),
        ("notes.png", b"just some text", "not a PNG or JPEG"),
        ("empty.png", b"", "not a PNG or JPEG"),
        ("missing.png", None, "not found"),
        ("folder.png", "folder", "not found"),
    ],
)
def test_rejects_bad_input(cli, fake_codex, tmp_path, capsys, name, content, message):
    path = tmp_path / name
    if content == "folder":
        path.mkdir()
    elif content is not None:
        path.write_bytes(content)
    assert cli(path, tmp_path / "out") == 2
    error = capsys.readouterr().err
    assert message in error and len(error.strip().splitlines()) == 1
    assert fake_codex.calls == []
    assert not (tmp_path / "out").exists()


def test_refuses_non_empty_out(cli, fake_codex, drawing, tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    (out / "generated.py").write_text("my own work")
    assert cli(drawing, out) == 2
    assert "not empty" in capsys.readouterr().err
    assert [p.name for p in out.iterdir()] == ["generated.py"]
    assert (out / "generated.py").read_text() == "my own work"
    assert fake_codex.calls == []


def test_paused_then_retried_with_the_same_command(cli, fake_codex, drawing, tmp_path, capsys):
    fake_codex.plays({"failure": "You've hit your usage limit."}, {"reply": reply()})
    out = tmp_path / "out"
    assert cli(drawing, out) == 3
    assert "usage limit" in capsys.readouterr().err
    assert not (out / "result.json").exists()
    assert cli(drawing, out) == 0


def test_missing_sandbox_is_found_before_the_model_call(
    cli, fake_codex, drawing, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("PATH", str(Path(fake_codex.bin).parent))
    assert cli(drawing, tmp_path / "out") == 2
    assert "bwrap" in capsys.readouterr().err
    assert fake_codex.calls == []


def test_interrupted_build_keeps_the_reply(cli, drawing, tmp_path, monkeypatch, capsys):
    def interrupted(*_args):
        raise KeyboardInterrupt

    monkeypatch.setattr("vcm.convert.build", interrupted)
    out = tmp_path / "out"
    assert cli(drawing, out) == 130
    assert "box(10, 20, 30" in (out / "response.json").read_text()
    assert str(out) in capsys.readouterr().out


def test_pause_with_the_current_folder_as_out(cli, fake_codex, drawing, tmp_path, monkeypatch):
    fake_codex.plays({"failure": "You've hit your usage limit."})
    out = tmp_path / "here"
    out.mkdir()
    monkeypatch.chdir(out)
    assert cli(drawing, ".") == 3
    assert list(out.iterdir()) == []
