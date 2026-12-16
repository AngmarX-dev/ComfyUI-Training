import json
import os
import re
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from .backends.registry import get_backend

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def _read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return default

class JobStore:
    """Persistent job metadata and worker process launcher."""
    def __init__(self, package_root):
        self.package_root = Path(package_root).resolve()
        self.worker_path = self.package_root / "comfyui_training" / "worker.py"

    def _job_dir(self, output_root, job_id):
        if not re.fullmatch(r"[a-f0-9]{32}", job_id or ""):
            raise ValueError("Invalid job id.")
        return Path(output_root).expanduser().resolve() / "jobs" / job_id

    def start(self, config_json, backend, output_root):
        config = json.loads(config_json)
        if not isinstance(config, dict):
            raise ValueError("Training config must be a JSON object.")
        adapter = get_backend(backend)
        task = config.get("task", "custom")
        if not adapter.supports(task):
            raise ValueError(f"Backend '{backend}' does not support task '{task}'.")
        available, messages = adapter.check_requirements()
        if not available:
            raise RuntimeError(f"Backend '{backend}' is unavailable: " + "; ".join(messages))
        errors = adapter.validate_config(config)
        if errors:
            raise ValueError("Invalid training config: " + "; ".join(errors))

        job_id = uuid.uuid4().hex
        job_dir = self._job_dir(output_root, job_id)
        job_dir.mkdir(parents=True, exist_ok=False)
        manifest = {"job_id": job_id, "backend": backend, "config": config,
                    "job_dir": str(job_dir), "created_at": utc_now()}
        (job_dir / "job.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        (job_dir / "status.json").write_text(json.dumps({
            "job_id": job_id, "backend": backend, "state": "queued", "progress": 0.0,
            "message": "Job queued.", "created_at": utc_now(), "updated_at": utc_now()
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(self.package_root) + os.pathsep + env.get("PYTHONPATH", "")
        with (job_dir / "worker.log").open("ab") as log:
            process = subprocess.Popen(
                [sys.executable, str(self.worker_path), "--manifest", str(job_dir / "job.json")],
                cwd=str(self.package_root), env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, close_fds=True)
        (job_dir / "worker.pid").write_text(str(process.pid), encoding="ascii")
        return job_id, str(job_dir)

    def status(self, job_id, output_root):
        job_dir = self._job_dir(output_root, job_id)
        data = _read_json(job_dir / "status.json")
        if data is None:
            raise FileNotFoundError(f"No status found for job {job_id}")
        pid_file = job_dir / "worker.pid"
        if data.get("state") in {"queued", "running", "cancelling"} and pid_file.exists():
            try:
                pid = int(pid_file.read_text(encoding="ascii").strip())
                if os.name == "nt":
                    probe = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                                            capture_output=True, text=True, timeout=3)
                    alive = str(pid) in probe.stdout
                else:
                    os.kill(pid, 0)
                    alive = True
                if not alive:
                    data["state"] = "worker_lost"
                    data["message"] = "Worker process ended before writing a terminal status."
            except ProcessLookupError:
                data["state"] = "worker_lost"
                data["message"] = "Worker process no longer exists."
            except Exception:
                pass
        data["job_dir"] = str(job_dir)
        data["log_path"] = str(job_dir / "worker.log")
        return data

    def cancel(self, job_id, output_root):
        job_dir = self._job_dir(output_root, job_id)
        status_path = job_dir / "status.json"
        data = _read_json(status_path)
        if data is None:
            raise FileNotFoundError(f"No job found: {job_id}")
        if data.get("state") in {"succeeded", "failed", "cancelled", "worker_lost"}:
            return data
        (job_dir / "cancel.request").write_text(utc_now(), encoding="utf-8")
        data.update({"state": "cancelling", "message": "Cancellation requested.", "updated_at": utc_now()})
        status_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return data
