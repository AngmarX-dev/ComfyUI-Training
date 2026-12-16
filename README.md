# ComfyUI Training

A modular training toolkit for ComfyUI. The current development focus is local LLM supervised fine-tuning (SFT) with LoRA. Other model families are intentionally out of scope for the current stage.

## Current nodes

### Dataset
- **CT Scan Dataset** — scans folders for image, text and JSONL files.
- **CT Validate Dataset** — validates JSONL records, text files or image folders.
- **CT Load Text Dataset** — loads UTF-8 TXT, Markdown or JSONL content.
- **CT Load Training Manifest** — loads a saved JSON manifest.

### Configuration and system
- **CT Training Config** — creates an LLM SFT + LoRA configuration.
- **CT Environment Info** — inspects Python, PyTorch, CUDA and GPU availability.
- **CT Save Training Manifest** — saves a reproducible JSON manifest.

### Backend and job lifecycle
- **CT List Training Backends** — lists registered adapters and dependency availability.
- **CT Start Training Job** — validates a config and launches an isolated worker process.
- **CT Training Job Status** — reads persistent state, progress, message and log location.
- **CT Cancel Training Job** — requests cooperative cancellation.

## LLM SFT LoRA backend

The `llm_lora` backend provides a first real training path using Transformers, PEFT and PyTorch:
- Causal language-model supervised fine-tuning.
- Local model directories only; `local_files_only=True` prevents automatic model downloads.
- JSONL records with a configurable text field, or line-based TXT/Markdown datasets.
- PEFT LoRA adapters with configurable rank, alpha, dropout and target modules.
- Configurable epochs, learning rate, micro-batch size, gradient accumulation, sequence length, precision and gradient checkpointing.
- Adapter output and optional step checkpoints are saved inside the job directory.
- Progress, loss reporting and cooperative cancellation are integrated with the worker lifecycle.

The backend does not install packages. It checks for `torch`, `transformers` and `peft` and reports missing dependencies. It does not enable QLoRA/bitsandbytes yet: quantized loading will be added only after platform and CUDA compatibility are validated. A model must already exist locally in a Transformers-compatible format.

For GPUs with limited VRAM, start with a small causal language model, batch size 1, sequence length 256 or 512, gradient accumulation, gradient checkpointing and FP16/automatic precision. Actual capacity depends on model architecture, vocabulary, context length and available memory. Do not assume every model fits.

## Backend architecture

Backends implement the training contract and register through the central registry. Each adapter declares supported task types, checks optional dependencies, validates its configuration and runs through a worker context that provides progress reporting and cooperative cancellation.

The `dry_run` backend remains available for orchestration tests; it never trains a model or creates model weights. The first real adapter is `llm_lora`.

The core does not automatically install packages or download model weights. Optional dependencies are imported lazily.

## Install

Copy this repository into `ComfyUI/custom_nodes/ComfyUI-Training` and restart ComfyUI. The backend requires compatible installations of PyTorch, Transformers and PEFT in the same Python environment used by ComfyUI.

## Job output

Jobs are written under `output/training/jobs/<job_id>/`:
- `job.json` — immutable job input manifest.
- `status.json` — current state and progress.
- `worker.log` — worker stdout/stderr.
- `cancel.request` — cooperative cancellation marker, when requested.
- `adapter/` — final PEFT adapter and tokenizer files.
- `checkpoints/` — optional step checkpoints.
- `training_result.json` — training summary.

States include queued, running, cancelling, succeeded, failed, cancelled and worker_lost.

## Reliability principles

- No arbitrary shell command input.
- No automatic dependency installation or model downloads.
- Optional dependencies are imported lazily.
- Explicit local model and dataset paths.
- A dry-run result is never presented as a training result.

## License

MIT.
