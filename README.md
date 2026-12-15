# NBA predictor

[![CI](https://github.com/preston-bernstein/nba-predictor/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/preston-bernstein/nba-predictor/actions/workflows/ci.yaml) [![Coverage](https://codecov.io/gh/preston-bernstein/nba-predictor/branch/main/graph/badge.svg)](https://codecov.io/gh/preston-bernstein/nba-predictor) [![Python](https://img.shields.io/badge/python-3.12-blue)](pyproject.toml) [![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Python 3.12 service that serves NBA win probabilities over HTTP (FastAPI). A pipeline in the same repo scrapes Basketball-Reference, builds features, and trains the model. The service reads only the cached CSVs in `data_cache/` and the model files in `artifacts/`.

## Where it runs

It ships as a container image. The deployment manifests are kept outside this repo.

- One replica. Port 5000. Health check: `GET /v1/health`.
- Image: `<registry>/nba/predictor`, built from `Dockerfile`. Pin the image by digest in your deployment.
- Data: two volumes, one mounted at `/work/data_cache` and one at `/work/artifacts`. Env vars `NBA_DATA_DIR` and `NBA_ART_DIR` point at them.
- Caller: the `api` service of `nba-analytics-hub`. It reads `PREDICTOR_SERVICE_URL`, which the deployment sets to `http://predictor:5000`. The code default is `http://localhost:5000`.
- Network: admit only `api` to port 5000.

## Setup

`uv sync --locked` needs SSH access to the private `fleet-logging` repo on GitHub. Without it, the install fails. Install the locked dependencies, including the dev group, and turn on the shared git hook:

```bash
uv sync --locked
source .venv/bin/activate
git config core.hooksPath .githooks
```

## Pipeline

Run everything end to end:

```bash
make pipeline
```

Or run each step:

- Fetch: `make fetch` (or `python -m nba_predictor.data.fetch --seasons 2024 2025`) writes `data_cache/games.csv`. Seasons are end years, so 2025 means 2024-25. With no `--seasons`, it fetches 2019 to 2025.
- Features: `make features` writes rolling form, rest days, and Elo deltas to `data_cache/features.csv`.
- Train: `make train MODELS="logreg rf"` writes `artifacts/model-<name>.joblib` for each model, copies the best one to `artifacts/model.joblib`, and writes `artifacts/metrics.json`. The best model has the highest ROC-AUC, then accuracy. It also writes `artifacts/model.joblib.sha256`. The service checks that digest, or the `NBA_MODEL_SHA256` env var if set, before it loads the model, and refuses to start the model load on a mismatch. Copy the `.sha256` file with the model.

Use `OFFLINE=1` to copy the fixtures from `tests/fixtures/` instead of scraping. Add `PRESERVE=1` to keep existing caches. Set `SEASONS` and `MODELS` to change the seasons and model list. `CI=true` turns on `OFFLINE`.

## API

Start the service locally:

```bash
make serve
# uvicorn nba_predictor.service.app:app --reload   (port 8000)
```

To match the deployed port, run `uvicorn nba_predictor.service.app:app --port 5000`.

Endpoints:

- `GET /v1/health` returns `{"ok": true}`.
- `GET /v1/teams` returns the canonical team codes found in the cached games.
- `GET /v1/predict?home=NYK&away=BOS&date=2025-01-01` returns `prob_home_win`, the feature deltas, and `as_of`. `date` is optional. When set, only games before that date count.

`GET /v1/predict` is rate limited per client address: 60 requests a minute with a burst of 10 by default, and 8 predictions in flight at once. Over the rate gives `429`, over the in-flight cap gives `503`, both with `Retry-After`. The limiter reads the socket peer, never `X-Forwarded-For`, so behind one proxy all callers share one bucket. Tune it with `PREDICT_RATE_PER_MINUTE`, `PREDICT_BURST` and `PREDICT_MAX_CONCURRENT`.

Team inputs accept codes, full names, and common aliases. An unknown team, or too little history, returns HTTP 422 with a message.

The service loads the games file and the model once, on first use, and keeps them in memory. After you replace a file, restart the process. In a deployment, restart the `predictor` service.

## Retrain and deploy the model

Nothing retrains the model on a schedule. The deployed model comes from files copied into the volumes by hand.

1. On a machine with network access, run `make pipeline MODELS="logreg rf"`.
2. Copy `data_cache/games.csv`, `data_cache/features.csv`, `artifacts/model.joblib`, `artifacts/model.joblib.sha256`, and `artifacts/metrics.json` into the two volumes.
3. Restart the `predictor` service.
4. Check: `GET /v1/predict?home=DEN&away=LAL` from a container on the same network.

The production image has no `fleet-logging`, so `python -m nba_predictor.data.fetch` fails in it with an import error. Run the fetch step outside the production image. The image has no Makefile, so call `python -m nba_predictor.data.features` and `python -m nba_predictor.model.train --models logreg rf` directly.

## Tests and QA

Run `make test` with `OFFLINE=1`. Without it, a missing model makes `make` scrape the web first.

```bash
OFFLINE=1 make test
make lint
make type
OFFLINE=1 make test-cov
OFFLINE=1 make check     # fmt + lint + type + coverage gate (95%)
```

Coverage runs produce HTML and XML reports. Use `make cov-open` or `make test-cov-diff` for deeper inspection. `make clean` deletes `data_cache/` and `artifacts/`.

CI (`.github/workflows/ci.yaml`) runs lint, the tests with a 95% coverage gate, a 90% gate on changed lines for pull requests, and the shared gates core, py, shell, docker, writing and logging (the `gha` gate runs in `workflow-lint.yml`). The gate scripts come from `preston-bernstein/ci-workflows` at the commit in `.gates-pin`. To run them locally:

```bash
bash scripts/gates.sh run core gha shell docker py writing logging
```

The git hook in `.githooks/pre-commit` runs the same command.

## Layout

```
src/nba_predictor/
  config.py           # paths, file names, and feature order (env overridable)
  domain/             # team normalizer, Elo, schema; no I/O
  data/               # scraping and feature engineering
  model/              # training and model selection
  service/            # FastAPI app, routes, schemas, rate limits
  integrity.py        # model file SHA-256 check
  observability/      # logging setup
tests/                # unit tests (fixtures included)
scripts/              # gates.sh, dev container setup, hook helpers
Dockerfile            # production image, runtime dependencies only
Dockerfile.dev        # dev image with build tools, used by .devcontainer
artifacts/            # generated model and metrics
data_cache/           # generated games and features CSVs
Makefile              # pipeline, QA, and serve targets
pyproject.toml        # dependencies and tool config
```

Data comes from Basketball-Reference. Treat `data_cache/` and `artifacts/` as generated outputs. Rebuild them after code or schema changes.
