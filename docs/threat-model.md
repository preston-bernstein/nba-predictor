---
reviewed: 2026-12-13
---
# Threat model

This covers the nba-predictor service, its training pipeline and its CI. The service is a small read-only HTTP API.
It runs in a private cluster, and the deployment manifests live outside this repo.

## Assets
- Model file, `artifacts/model.joblib`: a pickle the service loads and runs. Whoever can write it runs code in the service.
- Games cache, `data_cache/games.csv`: the history behind every prediction. Wrong rows give wrong odds.
- Prediction integrity: the downstream web app shows these numbers as if they were true.
- CI secrets: a deploy key for the private logging dependency and a coverage upload token, both GitHub Actions secrets.
- Repo integrity: `main`, the workflows and `uv.lock` decide what gets built into the image.
- Private infra details: this repo is public, so addresses and names must never land in it.
- Service availability: one replica serves all callers.

## Deployment, in general terms
- One container, one replica, port 5000, in a private Kubernetes cluster. No public ingress to the service.
- The only intended caller is the web API of the sibling analytics project, over the cluster network.
- Two volumes hold the games cache and the model. The service reads them and never writes them.
- The service holds no secrets and calls no outside service at request time.
- The cluster settings (network policy, read-only root filesystem, dropped capabilities) are kept in a private repo.
  This document names them only in words, so a reader here cannot check them.

## Entry points / trust boundaries
- E1 `GET /v1/health`. Any caller that can reach the port. Trusts nothing, takes no input.
- E2 `GET /v1/teams`. Same callers. Reads the cached games file and returns team codes.
- E3 `GET /v1/predict?home&away&date`. Same callers. Query strings cross from untrusted to trusted here. The service
  trusts the games file and the model file it loads on first use.
- E4 FastAPI built-in routes (`/docs`, `/redoc`, `/openapi.json`). Same callers. Public API description only.
- E5 Files on the two data volumes (`games.csv`, `features.csv`, `model.joblib`). Written by hand by the owner, then
  read by the service. Trust boundary: the service trusts whatever is in those files.
- E6 Basketball-Reference season pages, fetched by `src/nba_predictor/data/fetch.py` over HTTPS. Upstream HTML is untrusted and is
  parsed into the games file. The pipeline runs by hand on a dev machine, not in the service.
- E7 CI triggers: pull requests and pushes to `main`, run by `.github/workflows/ci.yaml`. Branch code runs with the
  CI secrets loaded. Pull requests from forks get no secrets.
- E8 Dependencies and base image, resolved from PyPI, a private git dependency and a container registry at build time.
- E9 The public git history and docs. Anyone on the internet can read every commit.

## Threats
- T1 (E3, tampering) A caller sends crafted `home`, `away` or `date` values to reach code paths or errors the service does not expect.
- T2 (E1, E2, E3, denial of service) A caller floods the API. `/v1/predict` rebuilds Elo over the full history on every call.
- T3 (E1, E2, E3, spoofing) Any host that can reach the port can call the API. The service has no authentication.
- T4 (E3, information disclosure) Error text leaks internals, such as the team list or a missing-key message.
- T5 (E3, repudiation) A caller puts newlines or fake fields in a query to forge log lines.
- T6 (E4, information disclosure) The built-in docs routes describe the whole API to any caller.
- T7 (E5, elevation of privilege) A tampered `model.joblib` runs attacker code when the service loads it.
- T8 (E5, tampering) A tampered `games.csv` skews every prediction while the service keeps answering.
- T9 (E6, tampering) Malformed or hostile HTML from the upstream site breaks parsing or injects bad rows.
- T10 (E6, tampering) Upstream serves plausible but wrong scores, and the pipeline trains on them with no check.
- T11 (E7, information disclosure) A branch or pull request in this repo reads the CI secrets, or a workflow is made unsafe.
- T12 (E8, tampering) A compromised dependency, tool or base image enters the build.
- T13 (E8, elevation of privilege) A flaw in the framework or a parser lets an attacker run code in the container.
- T14 (E9, information disclosure) A commit leaks a hostname, address or secret in the public repo.

## Mitigations
- T1 mitigated: `src/nba_predictor/service/schemas.py` types the query, `src/nba_predictor/domain/normalizer.py` maps teams to known codes, and `src/nba_predictor/service/errors.py` turns bad input into a 422; tests in `tests/unit/test_service_routes.py` and `tests/unit/test_normalizer.py`.
- T2 mitigated: `PredictLimitMiddleware` in `src/nba_predictor/service/limits.py` gives each client address a token bucket on `/v1/predict` (default 60 a minute, burst 10; 429 with `Retry-After`) and caps in-flight predictions (default 8; 503 with `Retry-After`). It reads the peer address only, never `X-Forwarded-For`, and keeps at most 1024 client buckets. Tuned by `PREDICT_RATE_PER_MINUTE`, `PREDICT_BURST` and `PREDICT_MAX_CONCURRENT`. Tested in `tests/unit/test_service_limits.py`. The Elo table is also cached per games frame (`_elo_table` in `src/nba_predictor/service/core.py`, bounded to 8 entries), tested in `tests/unit/test_service_elo_cache.py`. Residual: behind a shared proxy, all callers share one address and one bucket.
- T3 accepted risk: the data is public sports statistics, and the deployment admits only the one calling service to the port through a cluster network policy kept in the private deployment repo, so an in-app login would add little.
- T4 accepted risk: the messages show only team names and a missing-key name, all of which come from public data or from the caller's own input.
- T5 mitigated: `src/nba_predictor/observability/logging.py` writes each record as one JSON object, which escapes newlines, tested in `tests/unit/test_logging_fallback.py`.
- T6 accepted risk: the routes describe only the three public endpoints, and the code is public too.
- T7 mitigated: `src/nba_predictor/integrity.py` `verify_model` checks the SHA-256 of the model file against the `NBA_MODEL_SHA256` pin, or the `model.joblib.sha256` file that `persist_best_model` writes, and fails closed before `service/deps.py` calls `joblib.load`. The pin wins because a writer of the volume could rewrite the sidecar file. Tested in `tests/unit/test_service_deps.py` and `tests/unit/test_select.py`.
- T8 accepted risk: `src/nba_predictor/service/deps.py` checks that the required columns exist, but not the values; a writer who can change the games file can also change the model, and the owner controls both.
- T9 mitigated: `src/nba_predictor/data/br_parse.py` keeps only tables with the required columns, drops rows with missing dates or scores, and coerces scores to integers, tested in `tests/unit/test_br_parse.py`.
- T10 mitigated: `validate_games` in `src/nba_predictor/data/fetch.py` fails the fetch run on a score outside 40-250, a duplicate game or a team playing itself, tested in `tests/unit/test_fetch.py`. Not covered: a check for sudden shifts between seasons. Low impact, because the run is manual and the owner reads the metrics.
- T11 mitigated: `.github/workflows/ci.yaml` sets `contents: read`, pins every action to a commit SHA and turns off checkout credentials, and `.github/workflows/workflow-lint.yml` lints the workflows with the shared linter and the `gha` gate. Residual risk: a branch in this repo still sees the secrets, which is fine for a single owner (`.github/CODEOWNERS`).
- T12 mitigated: `uv.lock` pins every Python package, `Dockerfile` pins the base image by digest and the tool versions, `renovate.json` and `.github/dependabot.yml` propose updates, and `scripts/gates.sh` runs the pinned gate bundle, including the Docker and Python gates; `tests/unit/test_dockerfile.py` checks the image rules.
- T13 mitigated: `Dockerfile` installs runtime packages only and runs as a numeric non-root user, tested in `tests/unit/test_dockerfile.py`; the cluster also drops capabilities and sets a read-only root filesystem, which is set in the private deployment repo.
- T14 mitigated: `tests/unit/test_no_private_infra.py` scans every tracked file for private addresses, internal names, registries and host aliases, and `.github/SECURITY.md` gives a private reporting path.

## Known gaps outside the threats above
- `.trivyignore` still waives the missing-user finding, but `Dockerfile` now has a `USER` line. Check whether the waiver can go. Low.
- `.supply-chain-allow` waives the license check for `uv.lock`. Low.

## What this model does not cover
- The private deployment repo, the cluster and the network around the service. Review those on their own.
- The sibling web API that calls this service. It has its own threat model.
- The accuracy of the predictions. A wrong model is a quality problem, not an attack, unless someone tampers with it.
- Review rule: update this file when a route, a data file, a workflow secret or the base image changes.
