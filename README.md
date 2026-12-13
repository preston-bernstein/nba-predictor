# NBA predictor

[![CI](https://github.com/preston-bernstein/nba-predictor/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/preston-bernstein/nba-predictor/actions/workflows/ci.yaml) [![Coverage](https://codecov.io/gh/preston-bernstein/nba-predictor/branch/main/graph/badge.svg)](https://codecov.io/gh/preston-bernstein/nba-predictor) [![Python](https://img.shields.io/badge/python-3.12-blue)](pyproject.toml) [![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Python 3.12 service that serves NBA win probabilities over HTTP (FastAPI). A pipeline in the same repo scrapes Basketball-Reference, builds features, and trains the model. The service reads only the cached CSVs in `data_cache/` and the model files in `artifacts/`.

## Where it runs

It runs as the `predictor` Deployment in the `nba` namespace of the Kubernetes platform. The manifests are in `home-infra`, folder `kubernetes/apps/nba/`.

- One replica. Port 5000. Health check: `GET /v1/health`.
- Image: `zot.k8s.houseoflight.dev/nba/predictor`, built from `Dockerfile` in the cluster by `kubernetes/build/build.sh nba/predictor <checkout>` in `home-infra`. The manifest pins the image by digest.
- Data: two Longhorn volumes, `predictor-data-cache` at `/work/data_cache` and `predictor-artifacts` at `/work/artifacts`. Env vars `NBA_DATA_DIR` and `NBA_ART_DIR` point at them.
- Caller: the `api` service of `nba-analytics-hub`. It reads `PREDICTOR_SERVICE_URL`, which the cluster sets to `http://predictor:5000`. The code default is `http://localhost:5000`.
- Network: a Cilium policy admits only `api` to port 5000.

The apps VM and its compose stack (`nba-infra`) no longer run this service. `nba-infra` is archived.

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

- Fetch: `make fetch` (or `python -m src.data.fetch --seasons 2024 2025`) writes `data_cache/games.csv`. Seasons are end years, so 2025 means 2024-25. With no `--seasons`, it fetches 2019 to 2025.
- Features: `make features` writes rolling form, rest days, and Elo deltas to `data_cache/features.csv`.
- Train: `make train MODELS="logreg rf"` writes `artifacts/model-<name>.joblib` for each model, copies the best one to `artifacts/model.joblib`, and writes `artifacts/metrics.json`. The best model has the highest ROC-AUC, then accuracy.

Use `OFFLINE=1` to copy the fixtures from `tests/fixtures/` instead of scraping. Add `PRESERVE=1` to keep existing caches. Set `SEASONS` and `MODELS` to change the seasons and model list. `CI=true` turns on `OFFLINE`.

## API

Start the service locally:

```bash
make serve
# uvicorn src.service.app:app --reload   (port 8000)
```

To match the port the cluster uses, run `uvicorn src.service.app:app --port 5000`.

Endpoints:

- `GET /v1/health` returns `{"ok": true}`.
- `GET /v1/teams` returns the canonical team codes found in the cached games.
- `GET /v1/predict?home=NYK&away=BOS&date=2025-01-01` returns `prob_home_win`, the feature deltas, and `as_of`. `date` is optional. When set, only games before that date count.

Team inputs accept codes, full names, and common aliases. An unknown team, or too little history, returns HTTP 422 with a message.

The service loads the games file and the model once, on first use, and keeps them in memory. After you replace a file, restart the process. On the cluster, run `kubectl -n nba rollout restart deploy/predictor`.

## Retrain and deploy the model

Nothing retrains the model on a schedule. No CronJob exists. The model on the cluster comes from files copied into the volumes by hand.

1. On a machine with network access, run `make pipeline MODELS="logreg rf"`.
2. Copy `data_cache/games.csv`, `data_cache/features.csv`, `artifacts/model.joblib`, and `artifacts/metrics.json` into the two volumes.
3. Restart the Deployment: `kubectl -n nba rollout restart deploy/predictor`.
4. Check: `GET /v1/predict?home=DEN&away=LAL` from a pod in the `nba` namespace.

The production image has no `fleet-logging`, so `python -m src.data.fetch` fails in it with an import error. Run the fetch step outside the cluster. The image has no Makefile, so call `python -m src.data.features` and `python -m src.model.train --models logreg rf` directly.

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

CI (`.github/workflows/ci.yaml`) runs lint, the tests with a 95% coverage gate, a 90% gate on changed lines for pull requests, and the shared gates core, shell, docker, writing, and logging. The gate scripts come from `preston-bernstein/ci-workflows` at the commit in `.gates-pin`. To run them locally:

```bash
bash scripts/gates.sh run core gha shell docker py writing logging
```

The git hook in `.githooks/pre-commit` runs the same command.

## Layout

```
src/
  config.py           # paths, file names, and feature order (env overridable)
  data/               # scraping and feature engineering
  model/              # training and model selection
  service/            # FastAPI app, routes, schemas, normalizer
  observability/      # logging setup
tests/                # unit tests (fixtures included)
scripts/              # gates.sh, dev container setup
Dockerfile            # production image, runtime dependencies only
Dockerfile.dev        # dev image with build tools, used by .devcontainer
artifacts/            # generated model and metrics
data_cache/           # generated games and features CSVs
Makefile              # pipeline, QA, and serve targets
pyproject.toml        # dependencies and tool config
```

Data comes from Basketball-Reference. Treat `data_cache/` and `artifacts/` as generated outputs. Rebuild them after code or schema changes.
