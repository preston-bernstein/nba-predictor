# Production image: runtime dependencies only. Dockerfile.dev is the dev image with the build tools and test packages.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

WORKDIR /work

# The slim base lags Debian security fixes, so this layer upgrades only the packages Trivy flags (fixable HIGH). Drop the
# layer once the base digest carries the fixes. apt reads a snapshot.debian.org archive newer than the base image, and the
# pins come from that same snapshot, so they stay installable after Debian ships the next update. To take newer fixes,
# move DEBIAN_SNAPSHOT and every pin together.
ARG DEBIAN_SNAPSHOT=20261217T120000Z
RUN rm -f /etc/apt/sources.list.d/debian.sources \
 && printf '%s\n' \
      "deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/${DEBIAN_SNAPSHOT}/ trixie main" \
      "deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/${DEBIAN_SNAPSHOT}/ trixie-updates main" \
      "deb [check-valid-until=no] http://snapshot.debian.org/archive/debian-security/${DEBIAN_SNAPSHOT}/ trixie-security main" \
      > /etc/apt/sources.list
RUN apt-get -o Acquire::Retries=5 update \
    && apt-get install -y --no-install-recommends --only-upgrade \
        libc-bin=2.41-12+deb13u6 libc6=2.41-12+deb13u6 libssl3t64=3.5.10-1~deb13u1 libzstd1=1.5.7+dfsg-1+deb13u1 login.defs=1:4.17.5-0+deb13u1 openssl=3.5.10-1~deb13u1 openssl-provider-legacy=3.5.10-1~deb13u1 passwd=1:4.17.5-0+deb13u1 \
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
