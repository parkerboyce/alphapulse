.PHONY: help install install-dev init-db seed run serve dashboard test lint format typecheck migrate up down clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:        ## Install runtime dependencies (editable)
	pip install -e .

install-dev:    ## Install dev + all optional extras
	pip install -e ".[dev,reddit,llm,postgres,ml]"

init-db:        ## Create database tables
	alphapulse init-db

seed:           ## init-db + one pipeline run (demo)
	alphapulse seed

run:            ## Run the pipeline once
	alphapulse run

serve:          ## Run the API (http://localhost:8000/docs)
	alphapulse serve --reload

dashboard:      ## Run the Streamlit dashboard (http://localhost:8501)
	alphapulse dashboard

test:           ## Run tests with coverage
	pytest -q --cov=app --cov-report=term-missing

lint:           ## Ruff lint
	ruff check app tests

format:         ## Auto-format (ruff + black)
	ruff check --fix app tests && black app tests

typecheck:      ## mypy
	mypy app

migrate:        ## Apply DB migrations
	alembic upgrade head

worker:         ## Run a Celery worker (needs Redis + CELERY_EAGER=false)
	alphapulse worker

beat:           ## Run the Celery beat scheduler
	alphapulse beat

up:             ## Start full stack (Postgres + Redis + API + dashboard)
	docker compose up --build

down:           ## Stop the stack
	docker compose down

clean:          ## Remove caches and local DB
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage data/*.db
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
