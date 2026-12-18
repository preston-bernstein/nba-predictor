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
    for tool in ("build-essential", "git", "curl"):
        assert tool not in text, f"{tool} does not belong in the production image"
    # apt-get is allowed only to upgrade packages the base image already has.
    for line in re.findall(r"apt-get\s+(?:-o\s+\S+\s+)*install\b.*", text):
        assert "--only-upgrade" in line, "apt-get may only upgrade, never add packages"


def test_starts_the_service_on_port_5000() -> None:
    text = _text()
    assert "nba_predictor.service.app:app" in text
    assert "5000" in text


def test_patches_the_base_image_packages_that_trivy_flags() -> None:
    """The slim base lags Debian security fixes, so CI's fixable-HIGH scan needs this layer."""
    text = _text()
    patch = r"^RUN apt-get (?:-o \S+ )*update.*?(?=^\S)"
    run = re.search(patch, text, flags=re.MULTILINE | re.DOTALL)
    assert run, "no RUN layer that patches the base image"
    layer = run.group(0)
    for package in ("libc6", "libssl3t64", "openssl", "libzstd1", "login.defs", "passwd"):
        assert package in layer, f"{package} is not upgraded"
    assert "--only-upgrade" in layer
    assert "rm -rf /var/lib/apt/lists" in layer
    assert text.index(layer) < text.index("\nUSER "), "the patch layer must run before USER"


def test_apt_upgrades_are_pinned_from_a_snapshot_archive_not_waived() -> None:
    """A plain pin breaks on the next Debian release, so apt reads a fixed snapshot."""
    text = _text()
    assert "hadolint ignore" not in text
    assert re.search(r"snapshot\.debian\.org/archive/debian/\$\{DEBIAN_SNAPSHOT\}/", text)
    assert re.search(r"snapshot\.debian\.org/archive/debian-security/\$\{DEBIAN_SNAPSHOT\}/", text)
    install = re.search(r"apt-get install[^\n]*\\\n((?:\s+\S+.*\\\n)+)", text)
    assert install, "no apt-get install layer"
    lines = install.group(1).replace("\\", "").splitlines()
    packages = [word for line in lines for word in line.split()]
    assert packages and all("=" in package for package in packages)
