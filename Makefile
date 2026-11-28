# =============================================================================
# Cookiecutter Data Science (CCDS) Makefile — Managed 100% via `uv`
# =============================================================================
.PHONY: sync format lint test pipeline pipeline-fast validate-infra serve notebook clean

UV ?= uv

## Create/sync .venv and deterministic uv.lock
sync:
	$(UV) sync --all-groups

## Format code with Black & Ruff
format:
	$(UV) run black loans_credit_policies scripts tests
	$(UV) run ruff check --fix loans_credit_policies scripts tests

## Run static quality gates (Ruff, Black, Mypy)
lint:
	$(UV) run ruff check loans_credit_policies scripts tests
	$(UV) run black --check loans_credit_policies scripts tests
	$(UV) run mypy loans_credit_policies

## Run automated unit & integration tests
test:
	$(UV) run pytest

## Execute full CRISP-ML(Q) pipeline reusing persisted models when available
pipeline:
	$(UV) run credit-policies pipeline

## Force full retraining from scratch
pipeline-retrain:
	$(UV) run credit-policies pipeline --force-retrain

## Run Stage 6 InfraValidator (Zero-Skew, HTTP 400, Smooth Failing, Latency & Rollback)
validate-infra:
	$(UV) run credit-policies validate-infra

## Start local cloud-agnostic FastAPI microservice on 0.0.0.0:8080
serve:
	$(UV) run uvicorn loans_credit_policies.serving.app:get_asgi_app --factory --host 0.0.0.0 --port 8080

## Build & execute self-contained R&D notebook (fast presentation mode using saved models)
notebook:
	$(UV) run python scripts/build_flagship_notebook.py

## Clean Python caches
clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache __pycache__
	find . -type d -name "__pycache__" -exec rm -rf {} +
