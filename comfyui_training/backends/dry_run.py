"""Orchestration-only backend; it never loads or trains a model."""
import time

from .base import TrainingBackend


class DryRunBackend(TrainingBackend):
    name = "dry_run"
    display_name = "Dry Run (orchestration test)"
    description = "Tests job execution, progress updates and cancellation without training."
    supported_tasks = ("*",)

    def run(self, context):
        for step in range(1, 6):
            if context["is_cancelled"]():
                return {"cancelled": True, "message": "Dry-run job cancelled by request."}
            time.sleep(0.35)
            context["report_progress"](
                step / 5,
                f"Orchestration test {step}/5. No model training is performed."
            )
        return {
            "cancelled": False,
            "message": "Orchestration test completed. No model weights were trained."
        }
