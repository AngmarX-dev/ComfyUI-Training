import json
import platform
import sys
from pathlib import Path
from datetime import datetime, timezone


class CTTrainingConfig:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "task": (["llm_sft", "custom"],),
            "base_model": ("STRING", {"default": "", "multiline": False}),
            "dataset_path": ("STRING", {"default": ""}),
            "text_field": ("STRING", {"default": "text"}),
            "output_dir": ("STRING", {"default": "ComfyUI/output/training"}),
            "epochs": ("INT", {"default": 1, "min": 1, "max": 1000}),
            "learning_rate": ("FLOAT", {"default": 0.0001, "min": 0.00000001, "max": 1.0, "step": 0.00001}),
            "batch_size": ("INT", {"default": 1, "min": 1, "max": 1024}),
            "gradient_accumulation": ("INT", {"default": 8, "min": 1, "max": 1024}),
            "max_seq_length": ("INT", {"default": 512, "min": 8, "max": 32768}),
            "precision": (["auto", "fp32", "fp16", "bf16"],),
            "gradient_checkpointing": ("BOOLEAN", {"default": True}),
            "checkpoint_steps": ("INT", {"default": 0, "min": 0, "max": 100000000}),
            "lora_r": ("INT", {"default": 8, "min": 1, "max": 256}),
            "lora_alpha": ("INT", {"default": 16, "min": 1, "max": 512}),
            "lora_dropout": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 0.99, "step": 0.01}),
            "lora_target_modules": ("STRING", {"default": "", "multiline": False}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
            "notes": ("STRING", {"default": "", "multiline": True}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("config_json", "summary")
    FUNCTION = "build"
    CATEGORY = "Training/Config"

    def build(self, task, base_model, dataset_path, text_field, output_dir,
              epochs, learning_rate, batch_size, gradient_accumulation,
              max_seq_length, precision, gradient_checkpointing, checkpoint_steps,
              lora_r, lora_alpha, lora_dropout, lora_target_modules, seed, notes):
        config = {
            "schema_version": 2,
            "task": task,
            "base_model": base_model.strip(),
            "dataset_path": dataset_path.strip(),
            "text_field": text_field.strip() or "text",
            "output_dir": output_dir.strip(),
            "training": {
                "epochs": epochs,
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "gradient_accumulation": gradient_accumulation,
                "max_seq_length": max_seq_length,
                "precision": precision,
                "gradient_checkpointing": gradient_checkpointing,
                "checkpoint_steps": checkpoint_steps,
                "seed": seed,
            },
            "lora": {
                "r": lora_r,
                "alpha": lora_alpha,
                "dropout": lora_dropout,
                "target_modules": lora_target_modules.strip(),
            },
            "notes": notes,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "configured_not_started",
        }
        warnings = []
        if not base_model.strip():
            warnings.append("Base model local directory is empty.")
        if not dataset_path.strip():
            warnings.append("Dataset file path is empty.")
        summary = (
            f"Task={task} | epochs={epochs} | batch={batch_size} | "
            f"grad_accum={gradient_accumulation} | seq_len={max_seq_length} | "
            f"LoRA r={lora_r}, alpha={lora_alpha} | precision={precision}"
        )
        if warnings:
            summary += " | " + " ".join(warnings)
        return (json.dumps(config, ensure_ascii=False, indent=2), summary)


class CTEnvironmentInfo:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"check_torch": ("BOOLEAN", {"default": True})}}

    RETURN_TYPES = ("STRING", "BOOLEAN", "STRING")
    RETURN_NAMES = ("report", "cuda_available", "gpu_name")
    FUNCTION = "inspect"
    CATEGORY = "Training/System"

    def inspect(self, check_torch=True):
        lines = [f"Python: {sys.version.split()[0]}", f"Platform: {platform.platform()}"]
        cuda, gpu = False, "Unavailable"
        if check_torch:
            try:
                import torch
                cuda = bool(torch.cuda.is_available())
                lines += [f"PyTorch: {torch.__version__}", f"CUDA available: {cuda}"]
                if cuda:
                    gpu = torch.cuda.get_device_name(0)
                    lines += [f"GPU: {gpu}", f"CUDA runtime: {torch.version.cuda}"]
            except Exception as exc:
                lines.append(f"PyTorch check failed: {exc}")
        else:
            lines.append("PyTorch check skipped.")
        return ("\n".join(lines), cuda, gpu)


class CTSaveTrainingManifest:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "config_json": ("STRING", {"default": "{}", "multiline": True}),
            "filename": ("STRING", {"default": "training_manifest.json"}),
            "output_folder": ("STRING", {"default": "ComfyUI/output/training"}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("saved_path", "status")
    FUNCTION = "save"
    CATEGORY = "Training/Config"

    def save(self, config_json, filename, output_folder):
        try:
            data = json.loads(config_json)
            if not isinstance(data, dict):
                raise ValueError("Configuration must be a JSON object.")
            name = Path(filename).name
            if not name.lower().endswith(".json"):
                name += ".json"
            folder = Path(output_folder).expanduser()
            folder.mkdir(parents=True, exist_ok=True)
            destination = (folder / name).resolve()
            destination.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            return (str(destination), f"Manifest saved: {destination}")
        except Exception as exc:
            return ("", f"Save failed: {exc}")
