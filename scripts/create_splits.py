from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data.dataset import JsonlVideoDataset
from src.utils.config import load_yaml_config
from src.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create reproducible train/val/test splits."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/text_baseline.yaml",
    )
    parser.add_argument(
        "--only_valid_video",
        action="store_true",
    )
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    set_seed(config["project"]["seed"])

    dataset = JsonlVideoDataset(
        jsonl_path=config["paths"]["dataset_jsonl"],
        verify_files=False,
        max_samples=None,
    )

    samples = list(dataset.samples)

    if args.only_valid_video:
        samples = [s for s in samples if s.video_path and Path(s.video_path).exists()]

    if len(samples) == 0:
        raise ValueError("No samples available after filtering.")

    ids = [s.id for s in samples]
    labels = [s.label for s in samples]

    train_size = config["split"]["train_size"]
    val_size = config["split"]["val_size"]
    test_size = config["split"]["test_size"]

    if abs((train_size + val_size + test_size) - 1.0) > 1e-8:
        raise ValueError("train_size + val_size + test_size must sum to 1.")

    train_ids, temp_ids, train_labels, temp_labels = train_test_split(
        ids,
        labels,
        test_size=(1.0 - train_size),
        stratify=labels,
        random_state=config["project"]["seed"],
    )

    relative_test_size = test_size / (val_size + test_size)

    val_ids, test_ids, _, _ = train_test_split(
        temp_ids,
        temp_labels,
        test_size=relative_test_size,
        stratify=temp_labels,
        random_state=config["project"]["seed"],
    )

    split_data = {
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "meta": {
            "seed": config["project"]["seed"],
            "only_valid_video": args.only_valid_video,
            "num_total": len(samples),
            "num_train": len(train_ids),
            "num_val": len(val_ids),
            "num_test": len(test_ids),
        },
    }

    output_path = Path(config["paths"]["splits_json"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(split_data, f, indent=2)

    print("Split file created successfully.")
    print(f"Saved to: {output_path}")
    print(split_data["meta"])


if __name__ == "__main__":
    main()