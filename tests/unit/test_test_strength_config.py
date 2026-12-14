"""The test run shuffles order and writes the coverage report the changed-line gate reads."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = tomllib.loads((ROOT / "pyproject.toml").read_text())


def test_no_pytest_run_switches_shuffling_off():
    assert "no:randomly" not in (ROOT / "pyproject.toml").read_text()


def test_pytest_writes_coverage_xml_for_every_run():
    addopts = CONFIG["tool"]["pytest"]["ini_options"]["addopts"]
    assert "--cov-report=xml" in addopts and "--cov=nba_predictor" in addopts


def test_coverage_reports_are_git_ignored():
    assert "coverage.xml" in (ROOT / ".gitignore").read_text().split()
