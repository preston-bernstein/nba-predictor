#!/usr/bin/env bash
# Dev container setup: install the locked dependencies and the git hooks.
set -euo pipefail

uv sync --locked

git config --global --unset core.hooksPath || true
pre-commit install --install-hooks
pre-commit run --all-files || true

git config alias.cfix '!f(){ pre-commit run --all-files && git add -A && git commit -m "$*"; }; f'
git config alias.pc '!pre-commit run --all-files'
