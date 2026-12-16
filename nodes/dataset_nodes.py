import json
from pathlib import Path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
TEXT_EXTENSIONS = {".txt", ".md"}
JSONL_EXTENSIONS = {".jsonl"}


def _files(folder, recursive=True):
    root = Path(folder).expanduser()
    if not root.is_dir():
        raise ValueError(f"Not a directory: {root}")
    it = root.rglob("*") if recursive else root.glob("*")
    return sorted(p for p in it if p.is_file())


class CTScanDataset:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"folder": ("STRING", {"default": ""}), "recursive": ("BOOLEAN", {"default": True})}}
    RETURN_TYPES = ("STRING", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("file_list_json", "image_count", "text_count", "jsonl_count", "report")
    FUNCTION = "scan"
    CATEGORY = "Training/Dataset"

    def scan(self, folder, recursive=True):
        try:
            files = _files(folder, recursive)
            groups = {
                "images": [str(p) for p in files if p.suffix.lower() in IMAGE_EXTENSIONS],
                "texts": [str(p) for p in files if p.suffix.lower() in TEXT_EXTENSIONS],
                "jsonl": [str(p) for p in files if p.suffix.lower() in JSONL_EXTENSIONS],
            }
            other = len(files) - sum(map(len, groups.values()))
            data = {"root": str(Path(folder).expanduser().resolve()), **groups, "other_count": other}
            report = f"Scanned {len(files)} files | images={len(groups['images'])}, text={len(groups['texts'])}, JSONL={len(groups['jsonl'])}, other={other}"
            return (json.dumps(data, ensure_ascii=False, indent=2), len(groups["images"]), len(groups["texts"]), len(groups["jsonl"]), report)
        except Exception as exc:
            return ("{}", 0, 0, 0, f"Scan failed: {exc}")


class CTValidateDataset:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "dataset_path": ("STRING", {"default": ""}),
            "format": (["auto", "jsonl", "text", "images"],),
            "text_field": ("STRING", {"default": "text"}),
            "max_errors": ("INT", {"default": 50, "min": 1, "max": 500}),
        }}
    RETURN_TYPES = ("BOOLEAN", "STRING", "INT")
    RETURN_NAMES = ("valid", "report", "records_checked")
    FUNCTION = "validate"
    CATEGORY = "Training/Dataset"

    def validate(self, dataset_path, format="auto", text_field="text", max_errors=50):
        path, errors, checked = Path(dataset_path).expanduser(), [], 0
        try:
            if not path.exists():
                raise ValueError(f"Path does not exist: {path}")
            kind = format
            if kind == "auto":
                kind = "jsonl" if path.is_file() and path.suffix.lower() == ".jsonl" else ("text" if path.is_file() else "images")
            if kind == "jsonl":
                if not path.is_file():
                    raise ValueError("JSONL validation expects a file.")
                with path.open("r", encoding="utf-8-sig") as stream:
                    for number, line in enumerate(stream, 1):
                        if not line.strip():
                            continue
                        checked += 1
                        try:
                            record = json.loads(line)
                            if not isinstance(record, dict):
                                raise ValueError("Each line must be a JSON object.")
                            if text_field and not isinstance(record.get(text_field), str):
                                raise ValueError(f"'{text_field}' must be a string field.")
                            if text_field and not record[text_field].strip():
                                raise ValueError(f"'{text_field}' is empty.")
                        except Exception as exc:
                            if len(errors) < max_errors:
                                errors.append(f"Line {number}: {exc}")
            elif kind == "text":
                if not path.is_file() or path.suffix.lower() not in TEXT_EXTENSIONS:
                    raise ValueError("Expected a .txt or .md file.")
                content = path.read_text(encoding="utf-8-sig")
                checked = sum(bool(line.strip()) for line in content.splitlines())
                if checked == 0:
                    errors.append("Text file is empty.")
            elif kind == "images":
                checked = sum(p.suffix.lower() in IMAGE_EXTENSIONS for p in _files(path))
                if checked == 0:
                    errors.append("No supported images found.")
            else:
                raise ValueError(f"Unsupported format: {kind}")
            valid = checked > 0 and not errors
            report = f"Format: {kind}\nChecked: {checked}\nErrors: {len(errors)}"
            if errors:
                report += "\n" + "\n".join(errors)
            return (valid, report, checked)
        except Exception as exc:
            return (False, f"Validation failed: {exc}", checked)


class CTLoadTextDataset:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"file_path": ("STRING", {"default": ""}), "max_chars": ("INT", {"default": 200000, "min": 1, "max": 2000000})}}
    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("content", "character_count")
    FUNCTION = "load"
    CATEGORY = "Training/Dataset"

    def load(self, file_path, max_chars=200000):
        try:
            path = Path(file_path).expanduser()
            if not path.is_file() or path.suffix.lower() not in TEXT_EXTENSIONS | JSONL_EXTENSIONS:
                raise ValueError("Expected an existing .txt, .md or .jsonl file.")
            content = path.read_text(encoding="utf-8-sig")[:max_chars]
            return (content, len(content))
        except Exception as exc:
            return (f"ERROR: {exc}", 0)


class CTLoadTrainingManifest:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"manifest_path": ("STRING", {"default": ""})}}
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("manifest_json", "status")
    FUNCTION = "load"
    CATEGORY = "Training/Config"

    def load(self, manifest_path):
        try:
            path = Path(manifest_path).expanduser()
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Manifest root must be a JSON object.")
            return (json.dumps(data, ensure_ascii=False, indent=2), f"Loaded: {path}")
        except Exception as exc:
            return ("{}", f"Load failed: {exc}")