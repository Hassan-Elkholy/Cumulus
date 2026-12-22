.PHONY: setup check fmt lint types test test-live web-check web-build py-check

setup:
	uv sync
	cd web && pnpm install --frozen-lockfile

check: web-check web-build py-check
	./scripts/check_name.sh

py-check: lint types test

lint:
	uv run ruff format --check src tests bench scripts
	uv run ruff check src tests bench scripts

types:
	uv run mypy

test:
	uv run pytest -q

test-live:
	uv run pytest -q -m live

fmt:
	uv run ruff format src tests bench scripts
	uv run ruff check --fix src tests bench scripts
	cd web && pnpm exec biome check --write .

web-check:
	cd web && pnpm -r --if-present run typecheck && pnpm exec biome check . && pnpm -r --if-present run test

web-build:
	cd web && pnpm -r --if-present run build
