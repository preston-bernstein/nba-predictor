"""The pre-commit hook and CI run every gate whose pack matches this repo."""

import contextlib
import io
import re
import runpy
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
HOOK = REPO / ".githooks" / "pre-commit"
WORKFLOWS = REPO / ".github" / "workflows"
PREFLIGHT = Path.home() / "dev/agent-config/skills/stack-grounding/scripts/preflight.py"

# Pack to its gate name in scripts/gates.sh.
GATE_OF: dict[str, str] = {
    "core": "core",
    "layout": "layout",
    "repo-governance": "repo-governance",
    "supply-chain": "supply-chain",
    "writing": "writing",
    "docker": "docker",
    "github-actions": "gha",
    "python-uv": "py",
    "logging": "logging",
    "shell": "shell",
    "core-logic": "core-logic",
    "git-workflow": "git-workflow",
}


def test_pre_commit_hook_runs_every_matching_gate() -> None:
    assert 'gates.sh" run --matching' in HOOK.read_text()


def test_ci_runs_every_matching_gate_through_the_reusable_workflow() -> None:
    text = (WORKFLOWS / "gates.yml").read_text()
    reusable = r"uses: preston-bernstein/ci-workflows/\.github/workflows/gates\.yml@[0-9a-f]{40}"
    assert re.search(reusable, text)


def test_workflow_sha_matches_the_gate_pin() -> None:
    """gates.sh run --matching fails when they differ; this fails earlier, on the dev machine."""
    uses = re.search(r"gates\.yml@([0-9a-f]{40})", (WORKFLOWS / "gates.yml").read_text())
    pin = re.search(r"^GATES_SHA=([0-9a-f]{40})$", (REPO / ".gates-pin").read_text(), re.MULTILINE)
    assert uses
    assert pin
    assert uses.group(1) == pin.group(1)


@pytest.mark.skipif(not PREFLIGHT.exists(), reason="needs the agent-config checkout")
def test_every_pack_preflight_reports_is_in_the_table(monkeypatch: pytest.MonkeyPatch) -> None:
    # preflight.py imports pack_index from its own folder, so put that folder on the import path.
    monkeypatch.syspath_prepend(str(PREFLIGHT.parent))
    monkeypatch.setattr(sys, "argv", [str(PREFLIGHT), str(REPO), "--packs"])
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.suppress(SystemExit):
        runpy.run_path(str(PREFLIGHT), run_name="__main__")
    used = re.findall(r"/packs/([^/\s]+)/pack\.yaml$", out.getvalue(), flags=re.MULTILINE)
    assert used
    assert [pack for pack in used if pack not in GATE_OF] == []
