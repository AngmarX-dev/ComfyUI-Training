import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


def write_status(path, job_id, state, progress, message):
    payload = {
        "job_id": job_id, "state": state, "progress": float(progress),
        "message": message, "updated_at": now()
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    job_id = manifest["job_id"]
    job_dir = Path(manifest["job_dir"])
    status_path = job_dir / "status.json"
    cancel_path = job_dir / "cancel.request"

    write_status(status_path, job_id, "running", 0.0, "Worker started.")
    backend = manifest.get("backend")
    if backend != "dry_run":
        write_status(status_path, job_id, "failed", 0.0, f"Unsupported backend: {backend}")
        return 2

    # This backend validates orchestration only. It deliberately does not train a model.
    config = manifest.get("config", {})
    if not isinstance(config, dict):
        write_status(status_path, job_id, "failed", 0.0, "Config must be a JSON object.")
        return 2
    for step in range(1, 6):
        if cancel_path.exists():
            write_status(status_path, job_id, "cancelled", (step - 1) / 5,
                         "Dry-run job cancelled by request.")
            return 0
        time.sleep(0.35)
        write_status(status_path, job_id, "running", step / 5,
                     f"Orchestration test {step}/5. No model training is performed.")
    write_status(status_path, job_id, "succeeded", 1.0,
                 "Orchestration test completed. No model weights were trained.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    try:
        raise SystemExit(run(args.manifest))
    except Exception as exc:
        try:
            manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
            status = Path(manifest["job_dir"]) / "status.json"
            write_status(status, manifest.get("job_id", "unknown"), "failed", 0.0,
                         f"{type(exc).__name__}: {exc}")
        except Exception:
            pass
        print(f"Worker error: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
