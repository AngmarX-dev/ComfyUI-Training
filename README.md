# ComfyUI Training

A modular, general-purpose training toolkit for ComfyUI. It is not tied to any single project or model family.

## Current nodes

### Dataset
- **CT Scan Dataset** — scans folders for image, text and JSONL files.
- **CT Validate Dataset** — validates JSONL records, text files or image folders.
- **CT Load Text Dataset** — loads UTF-8 TXT, Markdown or JSONL content.
- **CT Load Training Manifest** — loads a saved JSON manifest.

### Configuration and system
- **CT Training Config** — creates a portable training configuration.
- **CT Environment Info** — inspects Python, PyTorch, CUDA and GPU availability.
- **CT Save Training Manifest** — saves a reproducible JSON manifest.

### Job lifecycle
- **CT Start Training Job** — creates a job folder and launches an isolated worker process.
- **CT Training Job Status** — reads persistent state, progress, message and log location.
- **CT Cancel Training Job** — requests cooperative cancellation.

The only currently enabled backend is **dry_run**. It tests the job lifecycle and cancellation path; it explicitly does not train a model or create model weights. Other backend identifiers are rejected until their adapters are implemented.

## Architecture and roadmap

The job runner is backend-independent. Planned adapters:
- LLM fine-tuning: Transformers, PEFT and TRL.
- Diffusion fine-tuning: Diffusers and LoRA.
- Audio model training where supported.
- Evaluation, checkpoint management, export and artifact-size validation.

Backend adapters will be separate modules with explicit dependency and hardware requirements. The core will not automatically install packages or download model weights.

## Install

Copy this repository into `ComfyUI/custom_nodes/ComfyUI-Training` and restart ComfyUI. The current nodes use Python's standard library except for the optional PyTorch environment check.

## Job output

By default, jobs are written under `output/training/jobs/<job_id>/`:
- `job.json` — immutable job input manifest.
- `status.json` — current state and progress.
- `worker.log` — worker stdout/stderr.
- `cancel.request` — cooperative cancellation marker, when requested.

States include `queued`, `running`, `cancelling`, `succeeded`, `failed`, `cancelled`, and `worker_lost`.

## Safety and reliability principles

- No arbitrary shell command input.
- No automatic dependency installation or model downloads.
- Optional dependencies are imported lazily.
- Explicit dataset, model and output paths.
- A dry-run result is never presented as a training result.

## License

MIT.
