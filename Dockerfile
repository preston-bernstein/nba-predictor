# Production image: runtime dependencies only. Dockerfile.dev is the dev image with the build tools and test packages.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

WORKDIR /work

# The slim base lags Debian security fixes. Upgrade only the packages Trivy flags (fixable HIGH); drop this layer once
# the base digest carries the fixes. Versions float on purpose: pinning them would block the next fix.
# hadolint ignore=DL3008
RUN apt-get update \
    && apt-get install -y --no-install-recommends --only-upgrade \
        libc6 libc-bin libssl3t64 openssl openssl-provider-legacy libzstd1 login.defs passwd \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 app && chown app:app /work

ENV UV_PROJECT_ENVIRONMENT=/opt/venv PATH=/opt/venv/bin:$PATH
RUN pip install --no-cache-dir pip==25.0.1 uv==0.13.9
COPY pyproject.toml uv.lock ./
# fleet-logging is private and needs an SSH key. Skip it. The service falls back to plain logging.
RUN uv sync --frozen --no-dev --no-install-project --no-install-package fleet-logging

USER 1000:1000
COPY --chown=1000:1000 src ./src
ENV PYTHONPATH=/work/src

ENV PORT=5000
EXPOSE 5000
CMD ["uvicorn", "nba_predictor.service.app:app", "--host", "0.0.0.0", "--port", "5000"]
