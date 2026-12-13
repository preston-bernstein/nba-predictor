"""The top-level package must not be named src, or mutmut refuses to mutate it."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _mutmut_config() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["mutmut"]


def test_package_is_not_named_src() -> None:
    assert (ROOT / "src" / "nba_predictor" / "__init__.py").is_file()
    assert not (ROOT / "src" / "__init__.py").exists()


def test_mutmut_targets_a_real_package() -> None:
    config = _mutmut_config()
    for path in config["source_paths"]:
        assert (ROOT / path / "__init__.py").is_file(), f"{path} is not a package"
        assert Path(path).name != "src"
