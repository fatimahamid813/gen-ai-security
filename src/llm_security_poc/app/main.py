"""Compatibility entrypoint: use `uvicorn llm_security_poc.main:app` for the canonical path."""

from llm_security_poc.main import app

__all__ = ["app"]
