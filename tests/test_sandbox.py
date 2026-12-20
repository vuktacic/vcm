"""These run real scripts in the real sandbox; nothing here is mocked."""

import subprocess
import tempfile
import uuid
from pathlib import Path

import pytest

from vcm.sandbox import Limits, SandboxUnavailable, run_worker

BOX = "import cadquery as cq\nresult = cq.Workplane('XY').box(1, 2, 3)\n"


@pytest.fixture
def run(tmp_path):
    def _run(source, **limits):
        script = tmp_path / "script.py"
        script.write_text(source)
        out = tmp_path / "out"
        out.mkdir()
        log = tmp_path / "log.txt"
        return run_worker("run_script", script, out, log, Limits(**limits)), out, log

    return _run


def test_box_exports_step(run):
    result, out, _ = run(BOX)
    assert (result.exit_code, result.timed_out, result.oom) == (0, False, False)
    assert (out / "model.step").read_text().startswith("ISO-10303-21")


def test_no_network(run):
    result, _, log = run("import socket\nsocket.create_connection(('1.1.1.1', 443), 5)\n" + BOX)
    assert result.exit_code == 10
    assert "Network is unreachable" in log.read_text()


def test_home_hidden(run):
    with tempfile.NamedTemporaryFile(dir=Path.home(), prefix=".vcm-test-") as secret:
        result, _, log = run(f"open({secret.name!r})\n" + BOX)
    assert result.exit_code == 10
    assert "FileNotFoundError" in log.read_text()


def test_environment_empty(run, monkeypatch):
    monkeypatch.setenv("VCM_SECRET", "do-not-leak")
    _, _, log = run("import os\nprint(dict(os.environ))\n" + BOX)
    text = log.read_text()
    assert "HOME" in text  # the dump itself worked
    assert "VCM_SECRET" not in text and "do-not-leak" not in text


def test_inputs_read_only(run, tmp_path):
    result, _, log = run("import sys\nopen(sys.argv[1], 'w')\n" + BOX)
    assert result.exit_code == 10
    assert "Read-only file system" in log.read_text()
    assert (tmp_path / "script.py").read_text().endswith(BOX)


def test_timeout_kills_everything(run):
    marker = f"vcm-{uuid.uuid4()}"
    source = (
        "import subprocess, sys\n"
        f"subprocess.Popen([sys.executable, '-c', 'while True: pass', {marker!r}])\n"
        "while True: pass\n"
    )
    result, _, _ = run(source, wall_s=3)
    assert result.timed_out
    assert result.seconds < 10
    assert subprocess.run(["pgrep", "-f", marker], capture_output=True).returncode == 1


def test_memory_limit(run):
    source = "b = bytearray(10**9)\nfor i in range(0, len(b), 4096): b[i] = 1\n" + BOX
    result, _, _ = run(source, memory_mb=600)
    assert result.oom or result.exit_code == 12
    assert not result.timed_out


def test_python_memory_error_has_its_own_code(run):
    result, _, _ = run("raise MemoryError\n")
    assert result.exit_code == 12


def test_endless_output_is_capped(run):
    result, _, log = run("while True: print('x' * 1000)\n", file_mb=5, wall_s=10)
    assert result.exit_code != 0 or result.timed_out
    assert 0 < log.stat().st_size <= 5 * 1024 * 1024


def test_missing_result(run):
    result, _, _ = run("x = 1\n")
    assert result.exit_code == 11


def test_script_exit_is_not_success(run):
    result, out, _ = run("raise SystemExit(0)\n")
    assert result.exit_code != 0
    assert not (out / "model.step").exists()


def test_never_runs_unsandboxed(run, monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    with pytest.raises(SandboxUnavailable, match="bwrap"):
        run(BOX)


def test_sandbox_start_failure_is_not_a_script_failure(run, monkeypatch):
    monkeypatch.setattr("sys.executable", "/nonexistent/python")
    with pytest.raises(SandboxUnavailable, match="No such file"):
        run(BOX)
