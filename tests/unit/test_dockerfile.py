"""The production image: no dev tools, a pinned base, a numeric non-root user."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = ROOT / "Dockerfile"


def _text() -> str:
    assert DOCKERFILE.is_file(), "Dockerfile is missing (Dockerfile.dev is the dev image)"
    return DOCKERFILE.read_text()


def test_base_image_is_pinned_by_digest() -> None:
    froms = re.findall(r"^FROM\s+(\S+)", _text(), flags=re.MULTILINE)
    assert froms
    assert all("@sha256:" in image for image in froms)


def test_runs_as_a_numeric_non_root_user() -> None:
    users = re.findall(r"^USER\s+(\S+)", _text(), flags=re.MULTILINE)
    assert users, "no USER line"
    uid = users[-1].split(":")[0]
    assert uid.isdigit()
    assert int(uid) != 0


def test_installs_no_dev_dependencies_and_no_build_tools() -> None:
    text = _text()
    assert "--no-dev" in text
    for tool in ("build-essential", "git", "curl", "apt-get"):
        assert tool not in text, f"{tool} does not belong in the production image"


def test_starts_the_service_on_port_5000() -> None:
    text = _text()
    assert "nba_predictor.service.app:app" in text
    assert "5000" in text
