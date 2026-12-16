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

### Backend and job lifecycle
- **CT List Training Backends** — lists registered adapters and their availability.
- **CT Start Training Job** — validates a config and launches an isolated worker process.
- **CT Training Job Status** — reads persistent state, progress, message and log location.
- **CT Cancel Training Job** — requests cooperative cancellation.

## Backend architecture

Backends implement the TrainingBackend contract in the backend base module and register through the central registry. Each adapter declares supported task types, checks optional dependencies, validates its configuration and runs through a worker context that provides progress reporting and cooperative cancellation.

The only enabled adapter currently is **dry_run**. It verifies the adapter lifecycle, progress reporting and cancellation path; it explicitly does not train a model or create model weights. Real model-training adapters are the next development stage.

Planned adapters:
- LLM fine-tuning: Transformers, PEFT and TRL.
- Diffusion fine-tuning: Diffusers and LoRA.
- Image-model training and audio training where supported.
- Evaluation, checkpoint management, export and artifact-size validation.

The core does not automatically install packages or download model weights. Optional dependencies must be checked by the adapter that needs them.

## Install

Copy this repository into ComfyUI/custom_nodes/ComfyUI-Training and restart ComfyUI. The core currently uses Python's standard library; PyTorch is only imported by the optional environment-inspection node.

## Job output

By default, jobs are written under output/training/jobs/<job_id>/:
- job.json — immutable job input manifest.
- status.json — current state and progress.
- worker.log — worker stdout/stderr.
- cancel.request — cooperative cancellation marker, when requested.

States include queued, running, cancelling, succeeded, failed, cancelled, and worker_lost.

## Reliability principles

- No arbitrary shell command input.
- No automatic dependency installation or model downloads.
- Optional dependencies are imported lazily.
- Explicit dataset, model and output paths.
- A dry-run result is never presented as a training result.

## License

MIT.
