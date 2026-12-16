"""Local-only supervised fine-tuning backend using Transformers + PEFT LoRA.

The backend deliberately does not install dependencies, download model weights, or
enable quantized loading. QLoRA is kept out until its Windows/CUDA compatibility
can be validated independently.
"""
import importlib.util
import json
import math
from pathlib import Path


class LLMSFTLoRABackend:
    name = "llm_lora"
    display_name = "LLM SFT (Transformers + LoRA)"
    description = (
        "Local-only causal language-model supervised fine-tuning with PEFT LoRA. "
        "No automatic model downloads or dependency installation."
    )
    supported_tasks = ("llm_sft",)

    def check_requirements(self):
        missing = [
            package for package in ("torch", "transformers", "peft")
            if importlib.util.find_spec(package) is None
        ]
        if missing:
            return False, ["Missing Python packages: " + ", ".join(missing)]
        return True, ["torch, transformers and peft are importable"]

    def validate_config(self, config):
        errors = []
        model_path = str(config.get("base_model", "")).strip()
        dataset_path = str(config.get("dataset_path", "")).strip()
        if not model_path:
            errors.append("base_model must be a local model directory.")
        elif not Path(model_path).expanduser().is_dir():
            errors.append("base_model must point to an existing local model directory.")
        if not dataset_path:
            errors.append("dataset_path is required.")
        elif not Path(dataset_path).expanduser().is_file():
            errors.append("dataset_path must point to an existing .jsonl, .txt or .md file.")
        elif Path(dataset_path).suffix.lower() not in {".jsonl", ".txt", ".md"}:
            errors.append("dataset_path must end in .jsonl, .txt or .md.")
        training = config.get("training", {})
        if not isinstance(training, dict):
            errors.append("training must be a JSON object.")
            training = {}
        for key, minimum in (("epochs", 1), ("batch_size", 1),
                             ("gradient_accumulation", 1), ("max_seq_length", 8)):
            try:
                if int(training.get(key, minimum)) < minimum:
                    errors.append(f"training.{key} must be at least {minimum}.")
            except (TypeError, ValueError):
                errors.append(f"training.{key} must be an integer.")
        try:
            learning_rate = float(training.get("learning_rate", 0.0001))
            if not math.isfinite(learning_rate) or learning_rate <= 0:
                errors.append("training.learning_rate must be a finite positive number.")
        except (TypeError, ValueError):
            errors.append("training.learning_rate must be a number.")
        precision = str(training.get("precision", "auto")).lower()
        if precision not in {"auto", "fp32", "fp16", "bf16"}:
            errors.append("training.precision must be auto, fp32, fp16 or bf16.")
        lora = config.get("lora", {})
        if not isinstance(lora, dict):
            errors.append("lora must be a JSON object.")
        else:
            for key, minimum in (("r", 1), ("alpha", 1)):
                try:
                    if int(lora.get(key, 8 if key == "r" else 16)) < minimum:
                        errors.append(f"lora.{key} must be at least {minimum}.")
                except (TypeError, ValueError):
                    errors.append(f"lora.{key} must be an integer.")
            try:
                dropout = float(lora.get("dropout", 0.05))
                if not 0 <= dropout < 1:
                    errors.append("lora.dropout must be in the range [0, 1).")
            except (TypeError, ValueError):
                errors.append("lora.dropout must be a number.")
        return errors

    @staticmethod
    def _load_texts(dataset_path, text_field):
        path = Path(dataset_path).expanduser()
        texts = []
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8-sig") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError(f"JSONL line {line_number} must be an object.")
                    value = record.get(text_field)
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(
                            f"JSONL line {line_number} needs a non-empty string field '{text_field}'."
                        )
                    texts.append(value.strip())
        else:
            raw = path.read_text(encoding="utf-8-sig")
            texts = [part.strip() for part in raw.splitlines() if part.strip()]
        if not texts:
            raise ValueError("The dataset contains no usable text records.")
        return texts

    def run(self, context):
        import torch
        from torch.utils.data import DataLoader, Dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, TaskType, get_peft_model

        config = context["config"]
        training = config.get("training", {})
        lora = config.get("lora", {})
        job_dir = Path(context["job_dir"])
        model_path = str(Path(config["base_model"]).expanduser().resolve())
        dataset_path = str(Path(config["dataset_path"]).expanduser().resolve())
        text_field = str(config.get("text_field", "text")).strip() or "text"
        max_length = int(training.get("max_seq_length", 512))
        epochs = int(training.get("epochs", 1))
        batch_size = int(training.get("batch_size", 1))
        accumulation = int(training.get("gradient_accumulation", 1))
        learning_rate = float(training.get("learning_rate", 0.0001))
        seed = int(training.get("seed", 42))
        checkpoint_steps = max(0, int(training.get("checkpoint_steps", 0)))
        use_gradient_checkpointing = bool(training.get("gradient_checkpointing", True))

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

        requested_precision = str(training.get("precision", "auto")).lower()
        if device.type == "cpu":
            dtype = torch.float32
            precision_name = "fp32 (CPU)"
        elif requested_precision == "bf16" or (
            requested_precision == "auto"
            and getattr(torch.cuda, "is_bf16_supported", lambda: False)()
        ):
            if not getattr(torch.cuda, "is_bf16_supported", lambda: False)():
                raise RuntimeError("BF16 was requested, but this CUDA device/PyTorch build does not report BF16 support.")
            dtype = torch.bfloat16
            precision_name = "bf16"
        elif requested_precision in {"auto", "fp16"}:
            dtype = torch.float16
            precision_name = "fp16"
        else:
            dtype = torch.float32
            precision_name = "fp32"

        context["report_progress"](0.02, "Loading local tokenizer and model; network downloads are disabled.")
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False
        )
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError("Tokenizer needs a pad_token or eos_token.")
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False, torch_dtype=dtype
        )
        model.config.use_cache = False
        if use_gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

        requested_targets = str(lora.get("target_modules", "")).strip()
        if requested_targets:
            target_modules = [item.strip() for item in requested_targets.split(",") if item.strip()]
        else:
            candidates = (
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
                "query", "key", "value", "c_attn", "c_proj",
            )
            module_names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
            target_modules = [name for name in candidates if name in module_names]
        if not target_modules:
            raise ValueError(
                "Could not infer LoRA target modules for this model. "
                "Set lora.target_modules to a comma-separated list supported by the model."
            )

        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(lora.get("r", 8)),
            lora_alpha=int(lora.get("alpha", 16)),
            lora_dropout=float(lora.get("dropout", 0.05)),
            target_modules=target_modules,
            bias="none",
        )
        model = get_peft_model(model, peft_config)
        model.to(device)
        model.train()

        texts = self._load_texts(dataset_path, text_field)
        context["report_progress"](0.08, f"Tokenizing {len(texts)} text records.")
        encoded = tokenizer(
            texts, truncation=True, max_length=max_length,
            padding=False, add_special_tokens=True,
        )
        records = [
            {"input_ids": ids, "attention_mask": mask}
            for ids, mask in zip(encoded["input_ids"], encoded["attention_mask"])
            if len(ids) > 1
        ]
        if not records:
            raise ValueError("Tokenization produced no training examples.")

        class TokenDataset(Dataset):
            def __len__(self):
                return len(records)

            def __getitem__(self, index):
                return records[index]

        def collate(items):
            batch = tokenizer.pad(items, padding=True, return_tensors="pt")
            labels = batch["input_ids"].clone()
            labels[batch["attention_mask"] == 0] = -100
            batch["labels"] = labels
            return batch

        loader = DataLoader(
            TokenDataset(), batch_size=batch_size, shuffle=True, collate_fn=collate
        )
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=learning_rate,
        )
        steps_per_epoch = math.ceil(len(loader) / accumulation)
        total_steps = max(1, steps_per_epoch * epochs)
        optimizer.zero_grad(set_to_none=True)
        global_step = 0
        optimizer_steps = 0
        running_loss = 0.0
        output_adapter = job_dir / "adapter"
        output_adapter.mkdir(parents=True, exist_ok=True)
        context["report_progress"](
            0.10,
            f"Training started: {len(records)} examples, {epochs} epoch(s), "
            f"{precision_name}, device={device}, LoRA targets={','.join(target_modules)}."
        )

        for epoch in range(epochs):
            for batch_index, batch in enumerate(loader):
                if context["is_cancelled"]():
                    model.save_pretrained(output_adapter)
                    tokenizer.save_pretrained(output_adapter)
                    return {
                        "cancelled": True,
                        "message": f"Cancelled at epoch {epoch + 1}, batch {batch_index + 1}. "
                                   f"Adapter saved to {output_adapter}.",
                    }
                batch = {key: value.to(device) for key, value in batch.items()}
                outputs = model(**batch)
                loss = outputs.loss
                if not torch.isfinite(loss):
                    raise RuntimeError("Training loss became NaN or infinite.")
                window_start = (batch_index // accumulation) * accumulation
                window_size = min(accumulation, len(loader) - window_start)
                (loss / window_size).backward()
                running_loss += float(loss.detach().item())
                global_step += 1
                is_update_step = (
                    (batch_index + 1) % accumulation == 0
                    or batch_index + 1 == len(loader)
                )
                if is_update_step:
                    torch.nn.utils.clip_grad_norm_(
                        (p for p in model.parameters() if p.requires_grad), 1.0
                    )
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_steps += 1
                    if checkpoint_steps and optimizer_steps % checkpoint_steps == 0:
                        checkpoint = job_dir / "checkpoints" / f"step-{optimizer_steps}"
                        checkpoint.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(checkpoint)
                        tokenizer.save_pretrained(checkpoint)
                progress = 0.10 + 0.85 * (
                    (epoch * steps_per_epoch + min(steps_per_epoch, math.ceil((batch_index + 1) / accumulation)))
                    / total_steps
                )
                context["report_progress"](
                    min(0.95, progress),
                    f"Epoch {epoch + 1}/{epochs}, batch {batch_index + 1}/{len(loader)}, "
                    f"loss={float(loss.detach().item()):.5f}, optimizer_steps={optimizer_steps}/{total_steps}.",
                )

        model.save_pretrained(output_adapter)
        tokenizer.save_pretrained(output_adapter)
        average_loss = running_loss / max(1, global_step)
        summary = {
            "adapter_dir": str(output_adapter),
            "examples": len(records),
            "epochs": epochs,
            "optimizer_steps": optimizer_steps,
            "average_loss": average_loss,
            "precision": precision_name,
            "device": str(device),
            "target_modules": target_modules,
        }
        (job_dir / "training_result.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        context["report_progress"](0.99, f"Training finished. Adapter saved to {output_adapter}.")
        return {
            "cancelled": False,
            "message": f"LoRA fine-tuning completed. Adapter: {output_adapter}. "
                       f"Average loss: {average_loss:.5f}.",
        }
