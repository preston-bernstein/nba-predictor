"""CI fetches the public git dependency over HTTPS, with no deploy key."""

from pathlib import Path

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
REWRITE = 'git config --global url."https://github.com/".insteadOf "ssh://git@github.com/"'


def test_no_workflow_loads_a_deploy_key() -> None:
    for name in ("ci.yaml", "pre-commit.yml"):
        text = (WORKFLOWS / name).read_text()
        assert "DEPLOY_KEY" not in text
        assert "ssh-agent" not in text


def test_every_job_that_syncs_rewrites_to_https_first() -> None:
    for name in ("ci.yaml", "pre-commit.yml"):
        text = (WORKFLOWS / name).read_text()
        assert REWRITE in text
        assert text.index(REWRITE) < text.index("uv sync --locked")
