# Contributing

- Python ≥3.12, `uv sync` to install, `.venv/bin/python -m pytest tests/` to test
  (pytest `pythonpath` covers the `foundational-*` subprojects automatically).
- For `python -m` CLIs outside pytest, set
  `PYTHONPATH=foundational-fetch:foundational-set:foundational-train:foundational-bench:foundational-report`.
- Heavy experiments (training, dataset downloads) run on GitHub Actions —
  see `.github/workflows/`; keep local runs to unit tests.
- Honesty policy: never fabricate results; blocked experiments stay
  marked blocked; every published number must trace to an experiment log.
- Commits: concise message focused on why; no co-author trailers unless asked.
