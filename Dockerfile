# ---------------------------------------------------------------------------
# dunkelflaute-desk on Render: one web service + attached disk.
# Stage 1 builds the static React dashboard; stage 2 serves it alongside the
# daily pipeline refresh (see deploy/server.py and docs/DEPLOY.md).
# ---------------------------------------------------------------------------

FROM node:22-slim AS web
WORKDIR /web
COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY dashboard/ ./
RUN npm run build


FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# libgomp1 is the LightGBM runtime; everything else is a Python wheel.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY common/ common/
COPY ingestion/ ingestion/
COPY models/ models/
COPY research/ research/
COPY agent/ agent/
COPY deploy/ deploy/
COPY dbt/ dbt/
COPY data/live/ data/live/
# The TTF/EUA legs must be force-added to git (data/ is ignored); without
# them every refresh fails at the price provider. Fail here, not at 8:30am.
RUN test -f data/live/ttf_eua.csv || (echo "missing data/live/ttf_eua.csv (git add -f it)" && exit 1) \
    && pip install --upgrade pip \
    && pip install -e ".[orch,ml]"
COPY --from=web /web/dist/ dashboard/dist/

EXPOSE 8000
CMD ["python", "-m", "deploy.server"]
