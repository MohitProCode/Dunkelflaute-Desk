.PHONY: install install-dev lint format typecheck test dbt-parse \
	bronze dbt-build dataset results marts eval case-study merit dashboard-data \
	pipeline pipeline-live live-bronze live-dbt live-dataset live-results live-marts \
	live-eval live-case-study live-dashboard-data \
	dashboard dashboard-build up down clean

install:
	python -m pip install -e ".[orch,ml,dev]"

install-dev:
	python -m pip install -e ".[dev]"

lint:
	python -m ruff check .
	python -m ruff format --check .

format:
	python -m ruff check --fix .
	python -m ruff format .

typecheck:
	python -m mypy common ingestion models agent research deploy

test:
	python -m pytest

dbt-parse:
	$(DBT) parse --project-dir dbt --profiles-dir dbt

# Full offline pipeline on the seeded synthetic bronze (no API keys needed).
# Override START/END for other windows, e.g. make pipeline START=2024-01-01 END=2024-07-31.
START ?= 2024-01-01
END ?= 2024-07-31

bronze:
	python -m ingestion.synthetic --start $(START) --end $(END)

# dbt binary: on PATH when dbt lives in the main env (CI, Linux/Mac). On this
# Windows dev machine dbt runs isolated (see README): pass DBT=.venv-dbt/Scripts/dbt.
DBT ?= dbt

dbt-build:
	$(DBT) build --project-dir dbt --profiles-dir dbt

dataset:
	python -m research.build_dataset

results:
	python -m research.run_backtests --update-readme
	python -m research.merit_order

marts:
	python -m research.marts

eval:
	python -m research.eval_report

case-study:
	python -m research.case_study

dashboard-data:
	python -m research.export_dashboard

pipeline: bronze dbt-build dataset results marts eval case-study dashboard-data

# Live pipeline: real ENTSO-E + Open-Meteo + AGSI+ bronze into data-live/
# (see docs/LIVE_RUN.md). Needs DDESK_ENTSOE_API_KEY, DDESK_AGSI_API_KEY, and
# the TTF/EUA CSV at DDESK_PRICE_CSV_PATH. The backfill takes ~1h for two
# years and resumes safely; everything downstream rebuilds from bronze.
LIVE_DATA ?= data-live
LIVE_RESULTS ?= results-live
LIVE_START ?= 2024-12-16
LIVE_END ?= 2026-12-16

live-bronze:
	python -m research.backfill_live --start $(LIVE_START) --end $(LIVE_END) --data $(LIVE_DATA)

live-dbt:
	$(DBT) build --project-dir dbt --profiles-dir dbt --target live --vars '{"bronze_root": "$(LIVE_DATA)/bronze", "enable_proxy": false}'

live-dataset:
	python -m research.build_dataset --db $(LIVE_DATA)/desk.duckdb --out $(LIVE_DATA)

live-results:
	python -m research.run_backtests --data $(LIVE_DATA) --results $(LIVE_RESULTS) --update-readme --readme-begin "<!-- LIVE-RESULTS:BEGIN -->" --readme-end "<!-- LIVE-RESULTS:END -->"
	python -m research.merit_order --db $(LIVE_DATA)/desk.duckdb --results $(LIVE_RESULTS)

live-marts:
	python -m research.marts --db $(LIVE_DATA)/desk.duckdb --data $(LIVE_DATA) --results $(LIVE_RESULTS) --agent-db $(LIVE_DATA)/agent.duckdb --source live

live-eval:
	python -m research.eval_report --agent-db $(LIVE_DATA)/agent.duckdb --data $(LIVE_DATA) --results $(LIVE_RESULTS) --plots $(LIVE_RESULTS)/eval_plots

live-case-study:
	python -m research.case_study --db $(LIVE_DATA)/desk.duckdb --data $(LIVE_DATA) --results $(LIVE_RESULTS)

live-dashboard-data:
	python -m research.export_dashboard --results $(LIVE_RESULTS) --db $(LIVE_DATA)/desk.duckdb --data $(LIVE_DATA) --dashboard dashboard --source live

live-risk:
	python -m research.risk_overlay --results $(LIVE_RESULTS)

# Paper demo: last complete week of the live window (see docs/LIVE_RUN.md).
PAPER_DATES ?= 2026-12-09 2026-12-10 2026-12-11 2026-12-12 2026-12-13 2026-12-14 2026-12-15

paper-live:
	for d in $(PAPER_DATES); do \
		python -m research.paper_trade signal --data $(LIVE_DATA) --ledger $(LIVE_RESULTS)/paper/ledger.parquet --date $$d --model lgbm && \
		python -m research.paper_trade settle --data $(LIVE_DATA) --ledger $(LIVE_RESULTS)/paper/ledger.parquet --date $$d || exit 1; \
	done
	python -m research.paper_trade report --data $(LIVE_DATA) --ledger $(LIVE_RESULTS)/paper/ledger.parquet --results $(LIVE_RESULTS)

pipeline-live: live-bronze live-dbt live-dataset live-results live-marts live-eval live-case-study live-dashboard-data live-risk paper-live

dashboard:
	cd dashboard && npm install && npm run dev

dashboard-build:
	cd dashboard && npm install && npm run build

up:
	docker compose up -d --build

down:
	docker compose down

clean:
	python -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in list(pathlib.Path('.').rglob('__pycache__')) + [pathlib.Path('.pytest_cache'), pathlib.Path('dbt/target'), pathlib.Path('dbt/dbt_packages')]]"
