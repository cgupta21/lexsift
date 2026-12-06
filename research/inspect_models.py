"""Inspect candidate AI text detection models on Hugging Face Hub."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

CANDIDATE_MODELS = [
    "fakespot-ai/roberta-base-ai-text-detection-v1",
    "AICodexLab/answerdotai-ModernBERT-base-ai-detector",
    "GeorgeDrayson/modernbert-ai-detection-raid-mage",
    "GeorgeDrayson/modernbert-ai-detection",
    "rasbt/ai-text-detector-modernbert",
    "Hello-SimpleAI/chatgpt-detector-roberta",
    "openai-community/roberta-base-openai-detector",
    "desklib/ai-text-detection-v1.01",
    "andreas122001/roberta-academic-detector",
]


def inspect_model(api: HfApi, model_id: str) -> dict[str, Any]:
    """Fetch model card metadata, file sizes, and config.json fields."""
    record: dict[str, Any] = {"model_id": model_id, "available": False}
    try:
        info = api.model_info(model_id, files_metadata=True)
    except Exception as exc:  # noqa: BLE001
        record["error"] = str(exc)
        return record

    record["available"] = True
    record["downloads"] = getattr(info, "downloads", None)
    record["likes"] = getattr(info, "likes", None)
    card_data = getattr(info, "card_data", None)
    record["license"] = getattr(card_data, "license", None) if card_data else None
    record["tags"] = list(getattr(info, "tags", []) or [])
    record["datasets"] = getattr(card_data, "datasets", None) if card_data else None

    safetensors_info = getattr(info, "safetensors", None)
    if safetensors_info is not None:
        record["parameters"] = getattr(safetensors_info, "total", None)

    siblings = getattr(info, "siblings", []) or []
    files: list[dict[str, Any]] = []
    weight_bytes = 0
    has_onnx = False
    for s in siblings:
        fname = getattr(s, "rfilename", "")
        size = getattr(s, "size", None) or 0
        files.append({"filename": fname, "size_bytes": size})
        if fname.endswith((".safetensors", ".bin")) and not fname.startswith("optimizer"):
            weight_bytes += size
        if fname.endswith(".onnx") or "/onnx/" in fname or fname.startswith("onnx/"):
            has_onnx = True

    record["weight_bytes"] = weight_bytes
    record["weight_mb"] = round(weight_bytes / (1024 * 1024), 2) if weight_bytes else None
    record["has_onnx"] = has_onnx
    record["files"] = [f for f in files if f["size_bytes"] > 1024 or f["filename"] == "config.json"]

    try:
        cfg_path = hf_hub_download(repo_id=model_id, filename="config.json")
        with open(cfg_path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        record["architectures"] = cfg.get("architectures")
        record["model_type"] = cfg.get("model_type")
        record["max_position_embeddings"] = cfg.get("max_position_embeddings")
        record["id2label"] = cfg.get("id2label")
        record["label2id"] = cfg.get("label2id")
        record["vocab_size"] = cfg.get("vocab_size")
    except Exception as exc:  # noqa: BLE001
        record["config_error"] = str(exc)

    return record


def main() -> None:
    api = HfApi()
    results = [inspect_model(api, m) for m in CANDIDATE_MODELS]

    out_dir = Path("research/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "model_metadata.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    for r in results:
        print(
            f"{r['model_id']}: available={r['available']}, license={r.get('license')}, "
            f"params={r.get('parameters')}, weight_mb={r.get('weight_mb')}, "
            f"max_pos={r.get('max_position_embeddings')}, id2label={r.get('id2label')}, "
            f"has_onnx={r.get('has_onnx')}"
        )


if __name__ == "__main__":
    main()
