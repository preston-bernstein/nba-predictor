"""The image has no fleet_logging package: fetch must still import and log JSON."""

from __future__ import annotations

import json
import subprocess
import sys

_BLOCK = "import sys; sys.modules['fleet_logging'] = None; "


def _run(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 -- no other option: ruff flags any non-literal argv, and a fresh interpreter is the test
        [sys.executable, "-c", _BLOCK + code], capture_output=True, text=True, check=False
    )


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
