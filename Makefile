.PHONY: help sync lint fmt typecheck test data smoke eval bench profile demo all

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-12s\033[0m %s\n", $$1, $$2}'

sync:  ## Install deps into the uv-managed venv
	uv sync

lint:  ## Ruff lint (check only)
	uv run ruff check .

fmt:  ## Ruff format
	uv run ruff format .

typecheck:  ## mypy --strict
	uv run mypy

test:  ## Run the test suite
	uv run pytest

data:  ## Download + verify the medium WDC Block snapshot (200k index)
	uv run python scripts/download_snapshot.py medium

smoke:  ## Generate synthetic smoke offers (no network, no snapshot needed)
	uv run python scripts/make_typos.py --out data/smoke

eval:  ## Produce bench/results.json (recall@k easy+hard, wall time, peak RSS)
	@echo "eval: not implemented yet (stage 4)"; exit 1

bench:  ## Run the timing harness (median/IQR, randomized order, peak RSS in child proc)
	@echo "bench: not implemented yet (stage 10)"; exit 1

profile:  ## Regenerate flamegraphs (py-spy --native runs in a Linux container, see docs/adr)
	@echo "profile: not implemented yet (stage 6)"; exit 1

demo:  ## Run the CLI on the sample files
	@echo "demo: not implemented yet"; exit 1

all: lint typecheck test  ## The CI trio, locally
