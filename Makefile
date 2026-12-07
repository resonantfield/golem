GIT_DESC    := $(shell git describe --tags --always --dirty)
PKG_VERSION ?= $(shell echo $(GIT_DESC) | sed -E 's/^v//; s/-([0-9]+)-g([0-9a-f]+)/.post\1+g\2/; s/\+g([0-9a-f]+)-dirty/+g\1.dirty/; s/-dirty$$/+dirty/')
IMG_TAG = $(subst +,-,$(PKG_VERSION))

.DEFAULT_GOAL := help
.PHONY: install install-dev lint fmt fmt-check type-check test check coverage clean help

# --Dependencies ---------------------------------------------------------------
install: ## Install production dependencies
	uv sync

install-dev: ## Install all dependencies including dev tools (pytest, mypy, ruff, pytest-cov)
	uv sync --extra dev

serve: ## Start the Golem harness
	uv run uvicorn golem.api.app:create_app --factory --host 0.0.0.0 --port 8100 --reload

# --Code quality ---------------------------------------------------------------
lint: ## Check code with ruff (no changes)
	uv run ruff check src/ tests/

lint-fix: ## Auto-fix lintable issues with ruff
	uv run ruff check --fix src/ tests/

fmt: ## Auto-format code with ruff
	uv run ruff format src/ tests/

fmt-check: ## Check formatting without writing changes (used by 'check')
	uv run ruff format --check src/ tests/

type-check: ## Run mypy in strict mode
	uv run mypy src/

test: ## Run unit tests with pytest
	uv run pytest

check: lint fmt-check type-check test ## Run all quality checks (lint, format, type-check, tests)

# --Coverage -------------------------------------------------------------------
coverage: ## Run tests with coverage; HTML report written to htmlcov/index.html
	uv run pytest --cov=golem --cov-report=term-missing --cov-report=html
	@echo "HTML report written to htmlcov/index.html"

# --Housekeeping ---------------------------------------------------------------
clean: ## Remove virtualenv, caches, and build artifacts
	rm -rf .venv .mypy_cache .ruff_cache .pytest_cache htmlcov .coverage
	find . -type d -name __pycache__ -exec rm -rf {} +

# --- Release ---------------------------------------------------------------
version: ## Show current version
	@git describe --tags --dirty --always

release: check ## Tag a release and push the tag to origin (usage: make release v=0.2.0)
	git tag v$(v)
	git push origin v$(v)
	@echo "Tagged and pushed v$(v)"

# ---------- Container ----------
IMAGE ?= resonantfield/golem
REGISTRY ?=

# PKG_VERSION is set at the top from `git describe --tags --always --dirty`:
# v0.2.0 -> 0.2.0; three commits past it -> 0.2.0.post3+g<hash>; uncommitted
# changes append +dirty on a tag or .dirty past one; no reachable tag -> the bare
# commit hash. IMG_TAG swaps + for - for the image tag. Override with
# `make build PKG_VERSION=0.2.0`.

.PHONY: build save up down logs

build: ## Build the image (override with `make build PKG_VERSION=0.2.0`)
	sudo docker build --network=host --no-cache \
		--build-arg VERSION=$(PKG_VERSION) \
		-t $(IMAGE):$(IMG_TAG) -t $(IMAGE):latest .

save: ## Export the image to a tarball for docker load (override with `make save PKG_VERSION=0.2.0`)
	sudo docker save $(IMAGE):$(IMG_TAG) $(IMAGE):latest | zstd -T0 -o golem-$(PKG_VERSION).tar.zst

# VERSION goes after sudo: sudo's env_reset drops variables set before it.
# --pull never --no-build: if this checkout's tag was never built (say the tree
# went dirty after 'make build'), fail instead of letting compose pull or build
# one without the flags 'build' passes.
up: ## Start the image 'build' made from this checkout (fails if that tag is missing)
	sudo VERSION=$(IMG_TAG) docker compose up -d --pull never --no-build

down: ## Stop Golem
	sudo docker compose down

logs: ## Tail Golem logs
	sudo docker compose logs -f golem

# --Help -----------------------------------------------------------------------
help: ## Display this help
	@grep -E '^[a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'
