"""A record of how a result was produced, written into every result file."""

from __future__ import annotations

import datetime as dt
import platform
import subprocess
from pathlib import Path

import numpy
import scipy

from . import __version__

ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str) -> str:
    try:
        out = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10, check=False
        )
        return out.stdout.strip()
    except OSError:
        return ""


def _cpu() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def record(config: dict | None = None) -> dict:
    try:
        import livetrace_rs  # noqa: F401

        rust = True
    except ImportError:
        rust = False
    return {
        "livetrace": __version__,
        "commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain", "--", "src", "rust/src")),
        "written": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "rust_step_available": rust,
        "machine": platform.platform(),
        "cpu": _cpu(),
        "config": config or {},
    }
