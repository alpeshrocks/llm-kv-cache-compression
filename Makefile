.PHONY: setup lint format typecheck test check demo results report

THREADS := OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4

setup:
	uv sync --offline || uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy src

test:
	$(THREADS) uv run pytest

check: lint typecheck test

demo:
	$(THREADS) uv run llm-kv demo

results:
	$(THREADS) uv run llm-kv results

report:
	uv run llm-kv report
