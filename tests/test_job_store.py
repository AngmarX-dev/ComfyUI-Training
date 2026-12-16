import json
import tempfile
import time
import unittest
from pathlib import Path

from comfyui_training.job_store import JobStore
from comfyui_training.backends.registry import backend_choices, list_backends, get_backend


ROOT = Path(__file__).resolve().parents[1]


class JobStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = JobStore(ROOT)

    def wait_for_terminal(self, job_id):
        deadline = time.time() + 10
        result = None
        while time.time() < deadline:
            result = self.store.status(job_id, self.temp.name)
            if result["state"] in {"succeeded", "failed", "cancelled", "worker_lost"}:
                return result
            time.sleep(0.1)
        self.fail(f"Job did not reach a terminal state: {result}")

    def test_registry_lists_dry_run_adapter(self):
        self.assertIn("dry_run", backend_choices())
        entries = list_backends()
        self.assertTrue(any(item["name"] == "dry_run" and item["available"] for item in entries))

    def test_llm_backend_is_registered_without_importing_training_libraries(self):
        backend = get_backend("llm_lora")
        self.assertEqual(backend.supported_tasks, ("llm_sft",))
        self.assertIn("llm_lora", backend_choices())

    def test_llm_backend_rejects_missing_local_paths(self):
        backend = get_backend("llm_lora")
        errors = backend.validate_config({
            "task": "llm_sft",
            "base_model": str(Path(self.temp.name) / "missing-model"),
            "dataset_path": str(Path(self.temp.name) / "missing.jsonl"),
            "training": {"epochs": 1, "batch_size": 1, "gradient_accumulation": 1,
                         "max_seq_length": 128, "learning_rate": 0.0001},
            "lora": {"r": 8, "alpha": 16, "dropout": 0.05},
        })
        self.assertTrue(any("local model directory" in error for error in errors))
        self.assertTrue(any("dataset_path" in error for error in errors))

    def test_dry_run_finishes_and_persists_status(self):
        job_id, folder = self.store.start(
            json.dumps({"task": "custom", "training": {"epochs": 1}}),
            "dry_run",
            self.temp.name,
        )
        result = self.wait_for_terminal(job_id)
        self.assertEqual(result["state"], "succeeded", result)
        self.assertEqual(result["progress"], 1.0)
        self.assertTrue((Path(folder) / "worker.log").exists())

    def test_dry_run_supports_cooperative_cancellation(self):
        job_id, _ = self.store.start("{}", "dry_run", self.temp.name)
        self.store.cancel(job_id, self.temp.name)
        result = self.wait_for_terminal(job_id)
        self.assertEqual(result["state"], "cancelled", result)

    def test_unknown_backend_is_rejected(self):
        with self.assertRaises(ValueError):
            self.store.start("{}", "unknown_backend", self.temp.name)


if __name__ == "__main__":
    unittest.main()
