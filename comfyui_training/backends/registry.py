"""Central registry for optional training backend adapters."""
from .dry_run import DryRunBackend
from .llm_lora import LLMSFTLoRABackend


_BACKEND_TYPES = (DryRunBackend, LLMSFTLoRABackend)


def backend_choices():
    return sorted(backend.name for backend in _BACKEND_TYPES)


def get_backend(name):
    for backend_type in _BACKEND_TYPES:
        if backend_type.name == name:
            return backend_type()
    available = ", ".join(backend_choices()) or "(none)"
    raise ValueError(f"Unknown training backend '{name}'. Available: {available}")


def list_backends():
    result = []
    for backend_type in _BACKEND_TYPES:
        backend = backend_type()
        available, messages = backend.check_requirements()
        result.append({
            "name": backend.name,
            "display_name": backend.display_name,
            "description": backend.description,
            "supported_tasks": list(backend.supported_tasks),
            "available": bool(available),
            "requirements": list(messages),
        })
    return result
