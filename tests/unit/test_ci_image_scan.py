"""CI builds the production image and fails on a fixable CRITICAL or HIGH finding."""

import re
from pathlib import Path

CI = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yaml"


def _text() -> str:
    return CI.read_text()


def _image_scan_job() -> str:
    match = re.search(r"\n  image-scan:\n(.*?)(?=\n  \S+:\n|\Z)", _text(), flags=re.DOTALL)
    assert match, "ci.yaml has no image-scan job"
    return match.group(1)


def test_image_scan_builds_the_image_and_scans_it() -> None:
    job = _image_scan_job()
    needles = (
        "docker build",
        "trivy image",
        "--ignore-unfixed",
        "--severity CRITICAL,HIGH",
        "--exit-code 1",
    )
    for needle in needles:
        assert needle in job, f"image-scan job has no {needle}"


def test_image_scan_installs_the_pinned_trivy_from_the_gate_bundle() -> None:
    assert "scripts/gates.sh install docker" in _image_scan_job()


def test_image_scan_has_read_only_permissions_and_no_persisted_credentials() -> None:
    job = _image_scan_job()
    assert re.search(r"permissions:\s*\n\s+contents:\s*read", job)
    assert "persist-credentials: false" in job


def test_every_action_is_pinned_to_a_full_sha() -> None:
    for name, ref in re.findall(r"uses:\s*(\S+)@(\S+)", _text()):
        assert re.fullmatch(r"[0-9a-f]{40}", ref), f"{name} is not pinned to a full SHA"
