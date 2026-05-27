# golem
My Pythonic Extensible Agent Harness

## Development

First-time setup -- installs pytest, mypy, ruff, and pytest-cov into the project virtualenv:

```bash
make install-dev
```

> Run `make install` instead if you only need production dependencies.

Once installed, `make` (or `make help`) lists all available commands.

### Common tasks

| Command | What it does |
|---|---|
| `make check` | Run all quality checks (lint, format, type-check, tests) |
| `make test` | Run tests only |
| `make lint` | Ruff lint check |
| `make fmt` | Auto-format with ruff |
| `make type-check` | mypy strict type check |
| `make coverage` | Run tests with coverage; HTML report written to `htmlcov/index.html` |
| `make clean` | Remove virtualenv, caches, and build artifacts |
