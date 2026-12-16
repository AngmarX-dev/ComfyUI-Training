import argparse
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

# Support direct execution as well as subprocess launches from ComfyUI.
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))

from comfyui_training.backends.registry import get_backend

def now():
    return datetime.now(timezone.utc).isoformat()

def write_status(path, job_id, state, progress, message):
    payload = {"job_id": job_id, "state": state, "progress": float(progress),
               "message": str(message), "updated_at": now()}
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)

def _read_progress(path):
    try:
        return float(json.loads(path.read_text(encoding="utf-8")).get("progress", 0.0))
    except Exception:
        return 0.0

def run(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    job_id = manifest["job_id"]
    job_dir = Path(manifest["job_dir"]).resolve()
    status_path = job_dir / "status.json"
    cancel_path = job_dir / "cancel.request"

    def is_cancelled():
        return cancel_path.exists()

    def report_progress(progress, message):
        write_status(status_path, job_id, "running",
                     max(0.0, min(1.0, float(progress))), message)

    try:
        adapter = get_backend(manifest.get("backend", ""))
        config = manifest.get("config", {})
        if not isinstance(config, dict):
            raise ValueError("Config must be a JSON object.")
        task = config.get("task", "custom")
        if not adapter.supports(task):
            raise ValueError(f"Backend '{adapter.name}' does not support task '{task}'.")
        available, messages = adapter.check_requirements()
        if not available:
            raise RuntimeError("Backend requirements not met: " + "; ".join(messages))
        errors = adapter.validate_config(config)
        if errors:
            raise ValueError("Invalid training config: " + "; ".join(errors))
        write_status(status_path, job_id, "running", 0.0,
                     f"Starting backend: {adapter.display_name}")
        result = adapter.run({
            "manifest": manifest, "config": config, "job_dir": job_dir,
            "is_cancelled": is_cancelled, "report_progress": report_progress})
        result = result or {}
        if not isinstance(result, dict):
            raise TypeError("Backend run() must return a dictionary.")
        if result.get("cancelled") or is_cancelled():
            write_status(status_path, job_id, "cancelled", _read_progress(status_path),
                         result.get("message", "Job cancelled."))
            return 0
        write_status(status_path, job_id, "succeeded", 1.0,
                     result.get("message", "Training job completed."))
        return 0
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"
        print(detail, file=sys.stderr)
        traceback.print_exc()
        try:
            write_status(status_path, job_id, "failed", _read_progress(status_path), detail)
        except Exception:
            pass
        return 1

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    try:
        raise SystemExit(run(args.manifest))
    except Exception as exc:
        print(f"Worker bootstrap error: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
