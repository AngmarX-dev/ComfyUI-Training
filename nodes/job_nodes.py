import json
from pathlib import Path
from ..comfyui_training.backends.registry import backend_choices, list_backends
from ..comfyui_training.job_store import JobStore

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PACKAGE_ROOT / "output" / "training"

def _store():
    return JobStore(PACKAGE_ROOT)

class CTListTrainingBackends:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("backends_json",)
    FUNCTION = "list"
    CATEGORY = "Training/Backends"
    def list(self):
        return (json.dumps(list_backends(), ensure_ascii=False, indent=2),)

class CTStartTrainingJob:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "config_json": ("STRING", {"default": "{}", "multiline": True}),
            "backend": (backend_choices() or ["none"],),
            "output_root": ("STRING", {"default": str(DEFAULT_OUTPUT)}),
        }}
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("job_id", "message")
    FUNCTION = "start"
    CATEGORY = "Training/Jobs"
    def start(self, config_json, backend, output_root):
        try:
            job_id, folder = _store().start(config_json, backend, output_root)
            return (job_id, f"Job launched. Backend={backend}. Folder={folder}")
        except Exception as exc:
            return ("", f"Could not start job: {type(exc).__name__}: {exc}")

class CTTrainingJobStatus:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "job_id": ("STRING", {"default": ""}),
            "output_root": ("STRING", {"default": str(DEFAULT_OUTPUT)}),
        }}
    RETURN_TYPES = ("STRING", "STRING", "FLOAT", "STRING")
    RETURN_NAMES = ("state", "message", "progress", "details_json")
    FUNCTION = "read"
    CATEGORY = "Training/Jobs"
    def read(self, job_id, output_root):
        try:
            data = _store().status(job_id.strip(), output_root)
            return (data.get("state", "unknown"), data.get("message", ""),
                    float(data.get("progress", 0.0)), json.dumps(data, ensure_ascii=False, indent=2))
        except Exception as exc:
            return ("error", f"Status unavailable: {type(exc).__name__}: {exc}", 0.0, "{}")

class CTCancelTrainingJob:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "job_id": ("STRING", {"default": ""}),
            "output_root": ("STRING", {"default": str(DEFAULT_OUTPUT)}),
        }}
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("state", "message")
    FUNCTION = "cancel"
    CATEGORY = "Training/Jobs"
    def cancel(self, job_id, output_root):
        try:
            data = _store().cancel(job_id.strip(), output_root)
            return (data.get("state", "unknown"), data.get("message", ""))
        except Exception as exc:
            return ("error", f"Cancel failed: {type(exc).__name__}: {exc}")
