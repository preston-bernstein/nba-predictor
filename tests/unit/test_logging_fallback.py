"""setup() must work when the private fleet_logging package is not installed."""

from __future__ import annotations

import builtins
import importlib
import logging
import sys

import pytest


def test_setup_falls_back_to_stdlib_when_fleet_logging_missing(monkeypatch):
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "fleet_logging" or name.startswith("fleet_logging."):
            raise ModuleNotFoundError("No module named 'fleet_logging'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    monkeypatch.delitem(sys.modules, "fleet_logging", raising=False)
    monkeypatch.delitem(sys.modules, "nba_predictor.observability.logging", raising=False)
    monkeypatch.setenv("LOG_LEVEL", "WARNING")

    try:
        mod = importlib.import_module("nba_predictor.observability.logging")
    except ImportError:
        pytest.fail(
            "nba_predictor.observability.logging must import without the optional logging package"
        )
    mod.setup()

    assert logging.getLogger().level == logging.WARNING


@pytest.fixture(autouse=True)
def _restore_root_logger():
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    yield
    root.setLevel(level)
    root.handlers[:] = handlers
