from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data.dataset import JsonlVideoDataset
from src.evaluation.metrics import compute_binary_classification_metrics
from src.models.text_baseline import (
    TextBaselineConfig,
    build_text_baseline_pipeline,
    extract_texts_and_labels,
)
from src.utils.config import load_yaml_config
from src.utils.seed import set_seed


def load_splits(splits_path: str | Path) -> dict:
    splits_path = Path(splits_path)
    if not splits_path.exists():
        raise FileNotFoundError(f"Split file not found: {splits_path}")

    with splits_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def filter_samples_by_ids(samples, ids_set: set[str]):
    return [s for s in samples if s.id in ids_set]


def save_json(data: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a text-only baseline.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/text_baseline.yaml",
    )
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    set_seed(config["project"]["seed"])

    output_dir = Path(config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = JsonlVideoDataset(
        jsonl_path=config["paths"]["dataset_jsonl"],
        verify_files=False,
        max_samples=None,
    )

    split_data = load_splits(config["paths"]["splits_json"])

    train_ids = set(split_data["train_ids"])
    val_ids = set(split_data["val_ids"])
    test_ids = set(split_data["test_ids"])

    train_samples = filter_samples_by_ids(dataset.samples, train_ids)
    val_samples = filter_samples_by_ids(dataset.samples, val_ids)
    test_samples = filter_samples_by_ids(dataset.samples, test_ids)

    text_fields = config["data"]["text_fields"]
    min_text_len = config["data"]["min_text_len"]

    X_train, y_train, train_sample_ids = extract_texts_and_labels(
        train_samples, text_fields, min_text_len
    )
    X_val, y_val, val_sample_ids = extract_texts_and_labels(
        val_samples, text_fields, min_text_len
    )
    X_test, y_test, test_sample_ids = extract_texts_and_labels(
        test_samples, text_fields, min_text_len
    )

    model_cfg = TextBaselineConfig(
        max_features=config["model"]["max_features"],
        ngram_min=config["model"]["ngram_min"],
        ngram_max=config["model"]["ngram_max"],
        lowercase=config["model"]["lowercase"],
        class_weight=config["model"]["class_weight"],
        max_iter=config["model"]["max_iter"],
    )

    model = build_text_baseline_pipeline(model_cfg)
    model.fit(X_train, y_train)

    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)

    val_metrics = compute_binary_classification_metrics(y_val, val_pred)
    test_metrics = compute_binary_classification_metrics(y_test, test_pred)

    metrics = {
        "val": val_metrics,
        "test": test_metrics,
        "meta": {
            "num_train": len(X_train),
            "num_val": len(X_val),
            "num_test": len(X_test),
            "text_fields": text_fields,
        },
    }

    save_json(metrics, output_dir / "metrics.json")

    with (output_dir / "model.pkl").open("wb") as f:
        pickle.dump(model, f)

    predictions_df = pd.DataFrame(
        {
            "sample_id": test_sample_ids,
            "y_true": y_test,
            "y_pred": test_pred,
            "text": X_test,
        }
    )
    predictions_df.to_csv(output_dir / "test_predictions.csv", index=False)

    print("Training completed.")
    print(f"Validation F1 macro: {val_metrics['f1_macro']:.4f}")
    print(f"Test F1 macro: {test_metrics['f1_macro']:.4f}")
    print(f"Saved outputs to: {output_dir}")


if __name__ == "__main__":
    main()