.PHONY: help sync lint fmt typecheck test data smoke eval scaling normbench pareto instructions bench profile demo all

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

eval:  ## Produce bench/results.json (recall@1/@10 + precision@1, two rows)
	uv run python scripts/run_eval.py --tier medium --n-index 40000

scaling:  ## Measure baseline scaling and extrapolate to 200k/2M (bench/scaling.json)
	uv run python bench/baseline_scaling.py

normbench:  ## Race the three normalizer implementations (bench/normalize.json)
	uv run python bench/normalize_bench.py

pareto:  ## Sweep the idf threshold; write bench/pareto.json and bench/pareto.png
	uv run python bench/pareto.py --n-index 20000

instructions:  ## Instruction-count gate under cachegrind (runs in a Linux container)
	docker build -q -t skumatch-cg - < bench/Dockerfile.cachegrind
	docker run --rm -v "$$PWD":/w -w /w -e PYTHONPATH=/w/src skumatch-cg bash -c '\
	  valgrind --tool=cachegrind --cachegrind-out-file=/dev/null \
	    python bench/instructions.py --path dense 2> /tmp/dense.log; \
	  valgrind --tool=cachegrind --cachegrind-out-file=/dev/null \
	    python bench/instructions.py --path sparse 2> /tmp/sparse.log; \
	  python bench/instruction_gate.py /tmp/dense.log /tmp/sparse.log'

bench:  ## Full timing harness: median/IQR, randomized order, peak RSS in child proc
	@echo "bench: not implemented yet (see make scaling for the baseline curve)"; exit 1

profile:  ## Native flamegraph via a Linux container (py-spy --native has no macOS support)
	docker build -q -t skumatch-prof - < bench/Dockerfile.profile
	docker run --rm --cap-add SYS_PTRACE -v "$$PWD":/w -w /w -e PYTHONPATH=/w/src skumatch-prof \
	  py-spy record --native --rate 25 -o bench/flamegraph_before.svg --format flamegraph \
	  -- python bench/profile_target.py

demo:  ## Run the CLI on the sample files
	@echo "demo: not implemented yet"; exit 1

all: lint typecheck test  ## The CI trio, locally
