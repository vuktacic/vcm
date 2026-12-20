"""The multi-part run from the command line: fake Codex, real sandbox."""

import json
import os
import re
import signal
from pathlib import Path

import pytest
from conftest import BOX, reply

from vcm import cli, codex, dataset
from vcm import smoke as vcm_smoke

PNG = b"\x89PNG\r\n\x1a\n" + b"fake image data"
OK = {"reply": reply()}
BROKEN = {"reply": reply("raise ValueError('bad radius')")}
LIMIT = {"failure": "You've hit your usage limit."}


@pytest.fixture
def smoke(fake_codex, tmp_path, monkeypatch):
    """Run `vcm smoke` on part-a, then part-b unless count=1. Both are 10 x 20 x 30 boxes."""
    sources = tmp_path / "parts"
    parts = [dataset.Part(f"part-{x}", f"part-{x}", "plate", "plate_holes") for x in "ab"]
    for part in parts:
        folder = sources / part.id
        folder.mkdir(parents=True)
        (folder / "drawing.png").write_bytes(PNG)
        (folder / "reference.py").write_text(BOX)
        check = {"volume_mm3": 6000.0, "bbox_mm": [0, 0, 0, 10, 20, 30]}
        (folder / "meta.json").write_text(json.dumps({"check": check}))
    monkeypatch.setattr(cli, "PARTS", sources)
    monkeypatch.setattr(cli, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(cli, "RUNS", tmp_path / "runs")
    monkeypatch.setenv("PATH", f"{Path(fake_codex.bin).parent}:{os.environ['PATH']}")

    def _smoke(*steps, resume=None, count=2):
        dataset.write_manifest(parts[:count], tmp_path / "manifest.json")
        if steps:
            fake_codex.plays(*steps)
        return cli.main(["smoke", *(["--resume", str(resume)] if resume else [])])

    return _smoke


@pytest.fixture
def only_run(tmp_path):
    def _only_run():
        (run,) = (tmp_path / "runs").iterdir()
        return run

    return _only_run


def outcome(run, part):
    return json.loads((run / "parts" / part / "result.json").read_text())["outcome"]


def test_failure_stays_in_total(smoke, only_run, capsys):
    assert smoke(OK, BROKEN) == 0
    run = only_run()
    assert (outcome(run, "part-a"), outcome(run, "part-b")) == ("ok", "script_error")
    summary = "2 parts · 1 produced a valid solid · 1 failed"
    assert summary in (run / "report.html").read_text()
    assert summary in capsys.readouterr().out


def test_report_shows_both_models(smoke, only_run):
    smoke({"reply": reply(BOX.replace("30", "15"))}, count=1)
    run = only_run()
    page = (run / "report.html").read_text()
    images = re.findall(r'<img[^>]* src="([^"]+)"', page)
    assert len(images) == 1 + 4 + 4  # drawing, reference views, generated views
    assert all((run / image).is_file() for image in images)
    assert "10 × 20 × 15" in page
    assert "-50.0%" in page


def test_run_records_its_settings(smoke, only_run):
    smoke(OK, count=1)
    record = json.loads((only_run() / "run.json").read_text())
    assert record["settings"]["model"] == "gpt-6.3-astra"
    assert record["settings"]["dataset_revision"] == dataset.REVISION
    assert record["settings"]["limits"] == {"wall_s": 60, "memory_mb": 3072, "file_mb": 100}
    assert re.fullmatch(r"[0-9a-f]{40}", record["git_commit"])
    assert isinstance(record["git_dirty"], bool)


def test_pause_and_resume(smoke, only_run, fake_codex, capsys):
    assert smoke(OK, LIMIT) == 3
    run = only_run()
    captured = capsys.readouterr()
    assert "usage limit" in captured.err
    assert f"--resume {run}" in captured.out + captured.err
    assert outcome(run, "part-a") == "ok"
    assert not (run / "parts/part-b/result.json").exists()
    assert "1 pending" in (run / "report.html").read_text()
    first_result = (run / "parts/part-a/result.json").read_bytes()

    fake_codex.record.unlink()
    assert smoke(OK, resume=run) == 0
    assert len(fake_codex.calls) == 1
    assert (run / "parts/part-a/result.json").read_bytes() == first_result
    assert outcome(run, "part-b") == "ok"
    assert "1 pending" not in (run / "report.html").read_text()


@pytest.fixture
def ctrl_c_works():
    """A test runner started in the background would otherwise ignore Ctrl-C."""
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous)


def test_interrupted_part_reruns(smoke, only_run, fake_codex, ctrl_c_works):
    assert smoke(OK, {"interrupt": True}) == 130
    run = only_run()
    assert outcome(run, "part-a") == "ok"
    fake_codex.record.unlink()
    assert smoke(OK, resume=run) == 0
    assert len(fake_codex.calls) == 1
    assert outcome(run, "part-b") == "ok"
    assert (run / "parts/part-b/interrupted-1/events.jsonl").exists()


def test_resume_refuses_changed_settings(
    smoke, only_run, fake_codex, monkeypatch, capsys, tmp_path
):
    smoke(LIMIT, count=1)
    run = only_run()
    fake_codex.record.unlink()
    changed = tmp_path / "prompt.md"
    changed.write_text("a different prompt")
    monkeypatch.setattr(codex, "PROMPT", changed)
    assert smoke(OK, resume=run, count=1) == 2
    assert "prompt_sha256" in capsys.readouterr().err
    assert fake_codex.calls == []


def test_resume_needs_a_run(smoke, tmp_path, capsys):
    assert smoke(OK, resume=tmp_path) == 2
    assert "not a smoke run" in capsys.readouterr().err


def test_bad_reference_stops_the_run(smoke, fake_codex, tmp_path, capsys):
    (tmp_path / "parts/part-a/reference.py").write_text(BOX.replace("30", "31"))
    assert smoke(OK) == 2
    assert "part-a" in capsys.readouterr().err
    assert fake_codex.calls == []


def test_report_escapes_text(smoke, only_run):
    smoke({"reply": reply(unresolved=["<script>alert(1)</script>"])}, count=1)
    page = (only_run() / "report.html").read_text()
    assert "&lt;script&gt;alert(1)" in page
    assert "<script" not in page


def test_report_says_valid_is_not_correct(smoke, only_run):
    smoke(OK, count=1)
    assert '"Valid" does not mean "correct".' in (only_run() / "report.html").read_text()


def test_codex_update_mid_run_stops(smoke, only_run, fake_codex, capsys):
    assert smoke({**OK, "updates_to": "codex-cli 9.9.9"}) == 2
    assert "cli_version" in capsys.readouterr().err
    run = only_run()
    assert outcome(run, "part-a") == "ok"
    assert len(fake_codex.calls) == 1
    assert "1 pending" in (run / "report.html").read_text()


def test_changed_drawing_refuses_resume(smoke, only_run, fake_codex, tmp_path, capsys):
    smoke(LIMIT)
    fake_codex.record.unlink()
    (tmp_path / "parts/part-b/drawing.png").write_bytes(PNG + b"edited")
    assert smoke(OK, resume=only_run()) == 2
    assert "drawings_sha256" in capsys.readouterr().err
    assert fake_codex.calls == []


def test_codex_update_while_building_the_reference(
    smoke, only_run, fake_codex, monkeypatch, capsys
):
    """The part was converted by a different version, so its result must not be used."""
    real = vcm_smoke.build

    def build_then_update(*args):
        fake_codex.record.with_name("updated").write_text("codex-cli 9.9.9")
        return real(*args)

    monkeypatch.setattr(vcm_smoke, "build", build_then_update)
    assert smoke(OK, count=1) == 2
    assert "cli_version" in capsys.readouterr().err
    part = only_run() / "parts/part-a"
    assert not (part / "result.json").exists()
    assert (part / "rejected-result.json").exists()
