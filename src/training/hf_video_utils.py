from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import ParameterGrid, train_test_split
from transformers import (
    AutoImageProcessor,
    AutoModelForVideoClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    VivitImageProcessor,
)

from src.data.dataset import JsonlVideoDataset
from src.data.video_classification_dataset import VideoClassificationDataset, inspect_video_basic
from src.visualization.video_plots import save_confusion_matrix, save_training_curves
from src.data.video_frame_cache_dataset import VideoFrameCacheDataset

def load_video_frame_cache_records(csv_path: str | Path) -> pd.DataFrame:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Frame cache CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if len(df) == 0:
        raise ValueError(f"Empty frame cache CSV: {csv_path}")

    return df

def load_video_records(
    dataset_jsonl: str | Path,
    only_valid_video: bool = True,
    min_duration_sec: float = 0.0,
) -> pd.DataFrame:
    dataset = JsonlVideoDataset(
        jsonl_path=dataset_jsonl,
        verify_files=False,
        max_samples=None,
    )

    rows = []
    for sample in dataset.samples:
        if not sample.video_path:
            continue

        video_path = Path(sample.video_path)
        if only_valid_video and not video_path.exists():
            continue

        try:
            meta = inspect_video_basic(video_path)
        except Exception:
            continue

        if meta["frame_count"] <= 0:
            continue
        if meta["duration_sec"] < min_duration_sec:
            continue

        rows.append(
            {
                "id": sample.id,
                "dataset": sample.dataset,
                "video_path": str(video_path),
                "label": int(sample.label),
                "event": getattr(sample.metadata, "event", ""),
                "frame_count": meta["frame_count"],
                "fps": meta["fps"],
                "width": meta["width"],
                "height": meta["height"],
                "duration_sec": meta["duration_sec"],
            }
        )

    df = pd.DataFrame(rows)
    if len(df) == 0:
        raise ValueError("No usable video samples found.")
    return df


def create_holdout_split(
    df: pd.DataFrame,
    test_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    trainval_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["label"],
        random_state=seed,
    )
    return trainval_df.reset_index(drop=True), test_df.reset_index(drop=True)


def save_json(data: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def save_dataframe(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def parameter_grid_from_config(search_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    return list(ParameterGrid(search_cfg))


def guess_lora_targets(model_name: str) -> list[str]:
    name = model_name.lower()
    if "timesformer" in name:
        return ["query", "key", "value", "output.dense"]
    if "videomae" in name:
        return ["query", "key", "value", "dense"]
    if "vivit" in name:
        return ["query", "key", "value", "dense"]
    return ["query", "key", "value", "dense"]


def build_model_and_processor(
    model_name: str,
    num_labels: int,
    use_lora: bool,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    lora_dropout: float | None = None,
    target_modules: list[str] | None = None,
):
    model_name_lower = model_name.lower()

    if "vivit" in model_name_lower:
        processor = VivitImageProcessor.from_pretrained(model_name)
    else:
        processor = AutoImageProcessor.from_pretrained(model_name)

    model = AutoModelForVideoClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        ignore_mismatched_sizes=True,
    )

    if use_lora:
        peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules or guess_lora_targets(model_name),
            bias="none",
            modules_to_save=["classifier"],
        )
        model = get_peft_model(model, peft_config)

        for param in model.parameters():
            if param.requires_grad:
                param.data = param.data.float()

    return model, processor


def compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision_macro": float(precision_score(labels, preds, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(labels, preds, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(labels, preds, average="weighted", zero_division=0)),
    }


def _build_training_args(
    output_dir: str | Path,
    seed: int,
    learning_rate: float,
    batch_size: int,
    gradient_accumulation_steps: int,
    num_train_epochs: int,
    weight_decay: float,
    warmup_ratio: float = 0.0,
    lr_scheduler_type: str = "linear",
    max_grad_norm: float = 1.0,
    dataloader_num_workers=8,
) -> TrainingArguments:
    use_cuda = torch.cuda.is_available()

    return TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_train_epochs=num_train_epochs,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        lr_scheduler_type=lr_scheduler_type,
        max_grad_norm=max_grad_norm,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        report_to="none",
        seed=seed,
        remove_unused_columns=False,
        fp16=use_cuda,
        bf16=False,
	dataloader_num_workers=dataloader_num_workers,
    )


def run_single_fold(
    model_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    output_dir: str | Path,
    seed: int,
    num_labels: int,
    use_lora: bool,
    target_modules: list[str] | None,
    learning_rate: float,
    batch_size: int,
    weight_decay: float,
    num_train_epochs: int,
    gradient_accumulation_steps: int,
    early_stopping_patience: int,
    warmup_ratio: float,
    lr_scheduler_type: str,
    max_grad_norm: float,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    lora_dropout: float | None = None,
) -> dict[str, float]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, processor = build_model_and_processor(
        model_name=model_name,
        num_labels=num_labels,
        use_lora=use_lora,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
    )

    train_dataset = VideoFrameCacheDataset(
        df=train_df,
        image_processor=processor,
    )
    val_dataset = VideoFrameCacheDataset(
        df=val_df,
        image_processor=processor,
    )

    training_args = _build_training_args(
        output_dir=output_dir,
        seed=seed,
        learning_rate=learning_rate,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_train_epochs=num_train_epochs,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        lr_scheduler_type=lr_scheduler_type,
        max_grad_norm=max_grad_norm,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)],
    )

    trainer.train()
    metrics = trainer.evaluate()
    fold_model_dir = output_dir / "best_model"
    trainer.save_model(str(fold_model_dir))
    processor.save_pretrained(str(fold_model_dir))

    history_df = pd.DataFrame(trainer.state.log_history)
    if not history_df.empty:
        history_df.to_csv(output_dir / "log_history.csv", index=False)
        save_training_curves(history_df, output_dir)

    clean_metrics = {
        "eval_accuracy": float(metrics.get("eval_accuracy", 0.0)),
        "eval_precision_macro": float(metrics.get("eval_precision_macro", 0.0)),
        "eval_recall_macro": float(metrics.get("eval_recall_macro", 0.0)),
        "eval_f1_macro": float(metrics.get("eval_f1_macro", 0.0)),
        "eval_f1_weighted": float(metrics.get("eval_f1_weighted", 0.0)),
    }
    return clean_metrics


def retrain_best_and_evaluate_test(
    model_name: str,
    trainval_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str | Path,
    seed: int,
    num_labels: int,
    use_lora: bool,
    target_modules: list[str] | None,
    best_params: dict[str, Any],
) -> tuple[dict[str, float], pd.DataFrame]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, processor = build_model_and_processor(
        model_name=model_name,
        num_labels=num_labels,
        use_lora=use_lora,
        lora_r=best_params.get("lora_r"),
        lora_alpha=best_params.get("lora_alpha"),
        lora_dropout=best_params.get("lora_dropout"),
        target_modules=target_modules,
    )

    trainval_dataset = VideoFrameCacheDataset(
        df=trainval_df,
        image_processor=processor,
    )
    test_dataset = VideoFrameCacheDataset(
        df=test_df,
        image_processor=processor,
    )

    training_args = _build_training_args(
        output_dir=output_dir,
        seed=seed,
        learning_rate=best_params["learning_rate"],
        batch_size=best_params["batch_size"],
        gradient_accumulation_steps=best_params["gradient_accumulation_steps"],
        num_train_epochs=best_params["num_train_epochs"],
        weight_decay=best_params["weight_decay"],
        warmup_ratio=best_params.get("warmup_ratio", 0.0),
        lr_scheduler_type=best_params.get("lr_scheduler_type", "linear"),
        max_grad_norm=best_params.get("max_grad_norm", 1.0),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=trainval_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=best_params["early_stopping_patience"])],
    )

    trainer.train()
    test_metrics_raw = trainer.evaluate()
    fold_model_dir = output_dir / "best_model"
    trainer.save_model(str(fold_model_dir))
    processor.save_pretrained(str(fold_model_dir))

    history_df = pd.DataFrame(trainer.state.log_history)
    if not history_df.empty:
        history_df.to_csv(output_dir / "log_history.csv", index=False)
        save_training_curves(history_df, output_dir)

    predictions_output = trainer.predict(test_dataset)
    logits = predictions_output.predictions
    y_pred = np.argmax(logits, axis=-1)

    pred_df = pd.DataFrame(
        {
            "sample_id": test_df["id"].tolist(),
            "dataset": test_df["dataset"].tolist(),
            "video_path": test_df["video_path"].tolist(),
            "y_true": test_df["label"].tolist(),
            "y_pred": y_pred.tolist(),
        }
    )
    pred_df["correct"] = pred_df["y_true"] == pred_df["y_pred"]
    pred_df.to_csv(output_dir / "test_predictions.csv", index=False)
    pred_df[~pred_df["correct"]].to_csv(output_dir / "misclassified_examples.csv", index=False)

    save_confusion_matrix(
        y_true=test_df["label"].tolist(),
        y_pred=y_pred.tolist(),
        output_path=output_dir / "confusion_matrix.png",
    )

    trainer.save_model(str(output_dir / "best_model"))
    processor.save_pretrained(str(output_dir / "best_model"))

    report = classification_report(
        test_df["label"].tolist(),
        y_pred.tolist(),
        zero_division=0,
        output_dict=True,
    )
    save_json(report, output_dir / "classification_report.json")

    test_metrics = {
        "test_accuracy": float(test_metrics_raw.get("eval_accuracy", 0.0)),
        "test_precision_macro": float(test_metrics_raw.get("eval_precision_macro", 0.0)),
        "test_recall_macro": float(test_metrics_raw.get("eval_recall_macro", 0.0)),
        "test_f1_macro": float(test_metrics_raw.get("eval_f1_macro", 0.0)),
        "test_f1_weighted": float(test_metrics_raw.get("eval_f1_weighted", 0.0)),
    }
    return test_metrics, pred_df
