"""Pluggable training backend adapters."""
from .registry import backend_choices, get_backend, list_backends

__all__ = ["backend_choices", "get_backend", "list_backends"]
