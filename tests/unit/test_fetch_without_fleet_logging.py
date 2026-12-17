"""The image has no fleet_logging package: fetch must still import and log JSON."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import NamedTuple

_BLOCK = "import sys; sys.modules['fleet_logging'] = None; "


class _Result(NamedTuple):
    returncode: int | None
    stdout: str
    stderr: str


async def _spawn(program: str) -> _Result:
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate(program.encode())
    return _Result(proc.returncode, out.decode(), err.decode())


def _run(code: str) -> _Result:
    # A fresh interpreter is the test; the program goes in on stdin so the argv stays literal.
    return asyncio.run(_spawn(_BLOCK + code))


def test_fetch_imports_without_fleet_logging():
    result = _run("import nba_predictor.data.fetch")
    assert result.returncode == 0, result.stderr


def test_fetch_help_runs_without_fleet_logging():
    code = "from nba_predictor.data import fetch; fetch._cli(['--help'])"
    result = _run(code)
    assert result.returncode == 0, result.stderr
    assert "--seasons" in result.stdout


def test_fallback_logs_one_json_line_with_pack_fields():
    code = (
        "from nba_predictor.observability.logging import setup; "
        "import logging; setup(); logging.info('hi')"
    )
    result = _run(code)
    lines = [ln for ln in result.stderr.splitlines() + result.stdout.splitlines() if ln.strip()]
    records = [json.loads(ln) for ln in lines]
    assert records, result.stderr
    required = {"schema_version", "ts", "level", "service", "event", "msg", "run_id"}
    for record in records:
        assert required <= record.keys()


def test_json_formatter_includes_exception_text():
    import logging

    from nba_predictor.observability.logging import _JsonFormatter

    try:
        raise ValueError("boom")
    except ValueError:
        record = logging.LogRecord("x", logging.ERROR, __file__, 1, "bad", None, sys.exc_info())
    entry = json.loads(_JsonFormatter().format(record))
    assert "ValueError: boom" in entry["exc"]
