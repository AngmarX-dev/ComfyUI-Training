# ComfyUI Training

A modular, general-purpose training toolkit for ComfyUI, not tied to any single project or model family.

## Initial nodes
- Dataset scanning and validation for text, JSONL and image folders.
- Text / JSONL dataset loading.
- Portable training configuration creation.
- Python / PyTorch / CUDA environment inspection.
- Reproducible JSON training manifests.

## Planned backends
- LLM fine-tuning: Transformers, PEFT and TRL.
- Diffusion fine-tuning: Diffusers and LoRA.
- Audio model training where supported.
- Evaluation, checkpoint management, export and artifact-size validation.

The initial release prepares and validates data/configuration; it does not claim that a training run has occurred. Backends will be separate modules with explicit dependencies.

## Install
Copy this repository into `ComfyUI/custom_nodes/ComfyUI-Training` and restart ComfyUI. The initial nodes use Python's standard library. PyTorch is imported lazily only by the environment-inspection node.

## Principles
- No automatic package installation or model downloads.
- Optional dependencies are imported lazily.
- Explicit dataset, model and output paths.
- Clear validation errors and reproducible manifests.

## License
MIT.
