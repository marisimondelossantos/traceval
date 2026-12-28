# Contributing to traceval

Thank you for contributing!

## Local Setup & Checks

Requires Python `3.12+` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run ruff check src tests
uv run mypy src
uv run pytest -v
uv run traceval demo
```

## Branch & PR Conventions

1. Create a short-lived branch from `main` (e.g., `feat/...`, `fix/...`, `docs/...`, `test/...`, `chore/...`).
2. Keep pull requests focused on a single logical change.
3. Ensure `ruff`, `mypy`, and `pytest` pass locally before opening a PR.
4. Use conventional commit prefixes in PR titles (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).
