Use `uv` to manage and run the project's Python environment.
Run Python scripts and modules with `uv run` (for example, `uv run python path/to/script.py` or `uv run python -m package.module`)

Never log raw inference-provider error bodies or exception messages: they may contain API-key identifiers. Record HTTP status/error type and sanitized diagnostics only.
