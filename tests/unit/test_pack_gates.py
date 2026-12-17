"""Every stack pack this repo uses has a gate step in the pre-commit hook and in CI."""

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

# Pack to its gate name in scripts/gates.sh, or to a vendored script path.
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
    "core-logic": "scripts/core-logic-validate.sh",
    "git-workflow": "scripts/git-workflow-validate.sh",
}


def gates_named_in_runs(text: str) -> set[str]:
    """Gate names after `gates.sh run`, plus the names in a CI matrix `gate: [...]` list."""
    names: set[str] = set()
    for line in re.findall(r"gates\.sh run ([^\n]*)", text):
        names.update(line.split())
    for listed in re.findall(r"gate: \[([^\]]*)\]", text):
        names.update(item.strip() for item in listed.split(","))
    return names


def ci_text() -> str:
    """Every workflow file: the gates are spread over ci.yaml and workflow-lint.yml."""
    return "\n".join(path.read_text() for path in sorted(WORKFLOWS.glob("*.y*ml")))


def where_text(where: str) -> str:
    return HOOK.read_text() if where == "pre-commit" else ci_text()


@pytest.mark.parametrize("where", ["pre-commit", "ci"])
@pytest.mark.parametrize(("pack", "gate"), sorted(GATE_OF.items()))
def test_each_wired_pack_has_a_step(where: str, pack: str, gate: str) -> None:
    text = where_text(where)
    found = gate in text if gate.startswith("scripts/") else gate in gates_named_in_runs(text)
    assert found, f"{where} has no step for the {pack} pack"


@pytest.mark.parametrize("where", ["pre-commit", "ci"])
def test_logging_gate_runs_obs_check_once(where: str) -> None:
    """Bundle 1.3.6 made the logging gate run obs-check, so a second step runs it twice."""
    text = where_text(where)
    assert "logging" in gates_named_in_runs(text), f"{where} does not run the logging gate"
    assert "obs-check.py" not in text, f"{where} runs obs-check.py as a second step"


def test_gates_pin_is_new_enough_for_logging_to_run_obs_check() -> None:
    pin_text = (REPO / ".gates-pin").read_text()
    match = re.search(r"^GATES_VERSION=(\d+)\.(\d+)\.(\d+)$", pin_text, re.MULTILINE)
    assert match, ".gates-pin has no GATES_VERSION"
    assert tuple(int(part) for part in match.groups()) >= (1, 3, 6)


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
