from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data.dataset import JsonlVideoDataset
from src.utils.config import load_yaml_config
from src.utils.seed import set_seed


def resolve_device(device_cfg: str) -> str:
    if device_cfg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Check video dataset loading.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/base.yaml",
        help="Path to YAML config file.",
    )
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    seed = config["project"]["seed"]
    set_seed(seed)

    dataset_path = config["paths"]["dataset_jsonl"]
    verify_files = config["data"]["verify_files"]
    max_samples = config["data"]["max_samples"]
    print_first_n = config["debug"]["print_first_n"]
    device = resolve_device(config["runtime"]["device"])

    print("=" * 80)
    print(f"Project: {config['project']['name']}")
    print(f"Seed: {seed}")
    print(f"Device: {device}")
    print(f"Dataset path: {dataset_path}")
    print(f"Verify files: {verify_files}")
    print("=" * 80)

    dataset = JsonlVideoDataset(
        jsonl_path=dataset_path,
        verify_files=verify_files,
        max_samples=max_samples,
    )

    stats = dataset.get_basic_stats()

    print("\n[Dataset statistics]")
    for key, value in stats.items():
        print(f"- {key}: {value}")

    print("\n[First samples]")
    for i in range(min(print_first_n, len(dataset))):
        sample = dataset[i]
        print("-" * 80)
        print(f"Index: {i}")
        print(f"ID: {sample.id}")
        print(f"Dataset: {sample.dataset}")
        print(f"Video path: {sample.video_path}")
        print(f"Frame paths: {sample.frame_paths}")
        print(f"Caption: {sample.caption[:120]}")
        print(f"OCR text: {sample.ocr_text[:120]}")
        print(f"ASR text: {sample.asr_text[:120]}")
        print(f"Label: {sample.label}")
        print(f"Metadata: {sample.metadata.model_dump()}")

    print("\nDataset check completed successfully.")


if __name__ == "__main__":
    main()