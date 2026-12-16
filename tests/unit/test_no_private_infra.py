"""A public repo must not hold home-network addresses or internal names.

The patterns are generic shapes, not a list of real values, so this file never
embeds a sensitive literal. It scans tracked files only, so a local .env is safe.
"""

import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SELF = Path(__file__).resolve().relative_to(ROOT).as_posix()

# One RFC1918 address is allowed: it is not a real host and lets a test exercise
# private-address rejection.
SAFE_FIXTURE = "172.16.0.1"

PATTERNS = {
    "private IPv4 (RFC1918)": re.compile(
        r"\b(?:10(?:\.\d{1,3}){3}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}|192\.168(?:\.\d{1,3}){2})\b"
    ),
    "Tailscale CGNAT address": re.compile(
        r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])(?:\.\d{1,3}){2}\b"
    ),
    "internal domain or MagicDNS name": re.compile(r"houseoflight|\.ts\.net\b"),
    "SSH host alias": re.compile(
        r"\b(?:core|edge|agents|backup|media|apps|trading|vault|dev|ci|pve|nas|xps|pihole|desktop)-agent\b"
        r"|\b(?:gpu-vm|rex-dev)\b"
    ),
    "NAS volume path": re.compile(r"/volume\d\b"),
    "private registry": re.compile(r"\bzot\."),
}


def tracked_files():
    git = shutil.which("git") or "git"
    out = subprocess.run(  # noqa: S603 -- no other option: ruff flags a resolved git path, and a bare "git" trips S607
        [git, "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout
    return [name for name in out.splitlines() if name and name != SELF]


def line_findings(name, number, line):
    matches = [(label, hit) for label, pattern in PATTERNS.items() for hit in pattern.findall(line)]
    return [f"{name}:{number}: {label}" for label, hit in matches if hit != SAFE_FIXTURE]


def file_findings(name):
    try:
        text = (ROOT / name).read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return []
    return [
        f
        for number, line in enumerate(text.splitlines(), 1)
        for f in line_findings(name, number, line)
    ]


def test_no_private_infra_literals_in_tracked_files():
    found = [finding for name in tracked_files() for finding in file_findings(name)]
    assert not found, "private infra details in a public repo:\n" + "\n".join(found)
