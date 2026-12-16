"""Backend contract shared by all training engines."""
from abc import ABC, abstractmethod


class TrainingBackend(ABC):
    name = "base"
    display_name = "Base backend"
    description = ""
    supported_tasks = ("*",)

    def supports(self, task):
        return "*" in self.supported_tasks or task in self.supported_tasks

    def check_requirements(self):
        """Return (available: bool, messages: list[str])."""
        return True, []

    def validate_config(self, config):
        """Return a list of configuration errors. Override in concrete adapters."""
        return []

    @abstractmethod
    def run(self, context):
        """Execute a job using the worker context and return a result message."""
        raise NotImplementedError
