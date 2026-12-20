<!-- last-reviewed: 2026-12-13 -->
# Agent guide: nba-predictor

A Python 3.12 FastAPI service that serves NBA win probabilities. A pipeline in the same repo scrapes Basketball-Reference, builds features and trains the model. The service reads only the cached CSVs in `data_cache/` and the model files in `artifacts/`. `README.md` has the endpoints and the pipeline steps.

## Commands

- Set up once per clone: `uv sync --locked`, install commitlint (`brew install commitlint`) for the git-workflow gate, then `git config core.hooksPath .githooks`. One dependency comes from a private GitHub repo over SSH, so the install needs that access.
- Test: `OFFLINE=1 make test`. Without `OFFLINE=1`, a missing model makes `make` scrape the web first.
- Local check: `OFFLINE=1 make check` (format, lint, mypy, tests with the coverage gate). Single steps: `make lint`, `make type`, `make fmt`.
- Pipeline: `make pipeline` (fetch, features, train). Serve: `make serve`.
- The gates: `bash scripts/gates.sh run --matching` runs every gate whose pack matches this repo. CI runs the same through the reusable workflow in `.github/workflows/gates.yml`. The first run downloads the bundle pinned in `.gates-pin`. Run `uv sync --locked` first, so the core-logic and py gates find their tools.
- Never commit with `--no-verify`.

## Layout

- `src/nba_predictor/config.py`: paths and file names. `src/nba_predictor/domain`: the core (team-name normalizer, Elo, feature building, column schema). It does no I/O and imports no edge module; `.importlinter` enforces it (`uv run lint-imports`).
- `src/nba_predictor/data`: scraping and feature engineering. `src/nba_predictor/model`: training and model selection.
- `src/nba_predictor/service`: FastAPI app and routes. `src/nba_predictor/observability`: logging setup.
- `tests/unit`: unit tests. `tests/fixtures`: small CSVs and a model for offline runs.
- `scripts/`: `gates.sh`, dev container setup. `Dockerfile` is the runtime image. `Dockerfile.dev` is the dev image.
- `data_cache/` and `artifacts/` are generated. Do not commit them.

## Packs that apply

core, python-uv, docker, shell, github-actions, writing, logging, layout, repo-governance, supply-chain, core-logic and git-workflow. Pack rules live in the shared gate bundle, not in this file. Run the gates to see them.

## Rules

- Reuse before you write. Search `src/nba_predictor/` for an existing function first.
- A behavior change ships with a test that fails without it. Coverage must stay at or above the gate (95%).
- Fail loudly. Raise an error with context. Never swallow one.
- Log through `src/nba_predictor/observability/logging.py`. No bare `print(`. Never log secrets.
- Pin every Docker image by version and digest. The final stage runs as a non-root numeric `USER`.
- Pin every GitHub Action to a full SHA, with `persist-credentials: false` on checkout.
- Commit `.license-manifest.json` with `uv.lock`: regenerate it with `supply-chain-licenses.py uv` after `uv sync --all-groups --frozen`. The repo has no waiver files. Never edit a limit to make a run pass. Fix the code.

## Traps

- The production image has no Makefile and lacks the private logging dependency. the fetch step fails in it with an import error. Fetch outside the image.
- The service loads the games file and the model once, on first use. After you replace a file, restart the process.
- Seasons are end years. 2025 means 2024-25.
- `.hadolint.yaml` and `.trivyignore` must stay at the repo root. The tools read them from the working directory.
- `CLAUDE.md` and `docs-internal/` are git-ignored on purpose. Do not commit them.
- Never put hostnames, IPs, vault paths or keys in this repo. It is public.
