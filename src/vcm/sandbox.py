"""Run one of our worker scripts in Bubblewrap, with no network and hard limits."""

import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

WORKERS = Path(__file__).parent / "workers"
STARTED = ".started"  # written by each worker before it touches its input
KILLED = 128 + signal.SIGKILL


class SandboxUnavailable(Exception):
    """A tool the sandbox depends on is missing. Scripts are never run without it."""


@dataclass(frozen=True)
class Limits:
    wall_s: float = 60
    memory_mb: int = 3072
    file_mb: int = 100


@dataclass(frozen=True)
class SandboxResult:
    exit_code: int
    timed_out: bool
    oom: bool
    seconds: float


def require_tools() -> dict[str, str]:
    """Paths of the tools the sandbox needs."""
    tools = {name: shutil.which(name) for name in ("bwrap", "systemd-run", "prlimit")}
    if missing := [name for name, path in tools.items() if path is None]:
        raise SandboxUnavailable(f"required tools not found: {', '.join(missing)}")
    return tools


def _command(
    worker: str, input_file: Path, out_dir: Path, limits: Limits, modules: tuple[Path, ...]
) -> list[str]:
    tools = require_tools()
    sandboxed_input = f"/work/input{input_file.suffix}"
    # uv links the environment's python through a versionless alias folder, so the
    # interpreter must be visible both at that alias and at its real location.
    alias = Path(os.readlink(Path(sys.prefix, "bin", "python"))).parent.parent
    read_only = [
        ("/usr", "/usr"),
        (sys.prefix, sys.prefix),  # the virtual environment
        (alias, alias),
        (alias.resolve(), alias.resolve()),
        (WORKERS / f"{worker}.py", "/work/worker.py"),
        (input_file.resolve(), sandboxed_input),
        *((module, f"/work/{module.name}") for module in modules),
    ]
    environment = {"HOME": "/tmp", "NUMBA_CACHE_DIR": "/tmp", "LANG": "C.UTF-8"}
    return [
        *(tools["systemd-run"], "--user", "--scope", "--quiet", "--collect"),
        *("-p", f"MemoryMax={limits.memory_mb}M", "-p", "MemorySwapMax=0", "-p", "TasksMax=256"),
        *("-p", "OOMPolicy=kill"),
        *(tools["prlimit"], f"--fsize={limits.file_mb * 1024 * 1024}", "--core=0"),
        *(tools["bwrap"], "--unshare-all", "--die-with-parent", "--new-session", "--clearenv"),
        *(arg for k, v in environment.items() for arg in ("--setenv", k, v)),
        *("--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"),
        *("--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64"),
        *("--symlink", "usr/bin", "/bin"),
        *(str(arg) for src, dst in read_only for arg in ("--ro-bind", src, dst)),
        *("--bind", str(out_dir.resolve()), "/out", "--chdir", "/tmp"),
        *(sys.executable, "-I", "/work/worker.py", sandboxed_input, "/out"),
    ]


def run_worker(
    worker: str,
    input_file: Path,
    out_dir: Path,
    log: Path,
    limits: Limits | None = None,
    modules: tuple[Path, ...] = (),
) -> SandboxResult:
    """Run workers/<worker>.py on input_file, which may be a folder.

    out_dir is the only writable folder. modules are our own files the worker imports.
    """
    limits = limits or Limits()
    command = _command(worker, input_file, out_dir, limits, modules)
    started = time.monotonic()
    with log.open("wb") as output:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        timed_out = False
        try:
            process.wait(limits.wall_s)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            if process.poll() is None:
                # Bubblewrap's --die-with-parent takes everything inside down with it.
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    if not (out_dir / STARTED).exists() and not timed_out:
        detail = log.read_text(errors="replace")[-500:].strip()
        raise SandboxUnavailable(f"the sandbox did not start: {detail}")
    killed = process.returncode in (KILLED, -signal.SIGKILL)
    return SandboxResult(
        exit_code=process.returncode,
        timed_out=timed_out,
        oom=killed and not timed_out,
        seconds=round(time.monotonic() - started, 3),
    )
