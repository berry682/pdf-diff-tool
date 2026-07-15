---
name: feedback_python_venv
description: Project must use Python 3.11 via the .venv virtualenv — bare `pytest` in PATH resolves to Homebrew Python 3.14
metadata:
  type: feedback
---

Always invoke pytest and python via `.venv/bin/pytest` / `.venv/bin/python` (not the bare system commands).

**Why:** Homebrew's default `python3` and `pytest` symlinks resolve to Python 3.14. The project requires Python 3.11 (`requires-python = ">=3.11,<3.12"` in pyproject.toml). A `.venv` built with `python3.11 -m venv .venv` + `pip install -e ".[test]"` is the correct runtime.

**How to apply:** Any time a shell command runs tests, the interpreter, or pip for this project, prefix with `.venv/bin/`.
