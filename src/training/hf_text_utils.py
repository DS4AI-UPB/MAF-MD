from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import ParameterGrid, train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from src.data.dataset import JsonlVideoDataset
from src.data.text_dataset import TextClassificationDataset
from src.visualization.training_plots import save_confusion_matrix, save_training_curves


def combine_text_fields(sample, text_fields: list[str]) -> str:
    parts = []
    for field in text_fields:
        value = getattr(sample, field, "")
        if value is None:
            value = ""
        value = str(value).strip()
        if value:
            parts.append(value)
    return " ".join(parts).strip()


def load_text_records(
    dataset_jsonl: str | Path,
    text_fields: list[str],
    min_text_len: int = 1,
    only_valid_video: bool = False,
) -> pd.DataFrame:
    dataset = JsonlVideoDataset(
        jsonl_path=dataset_jsonl,
        verify_files=False,
        max_samples=None,
    )

    rows = []
    for sample in dataset.samples:
        if only_valid_video:
            if not sample.video_path or not Path(sample.video_path).exists():
                continue

        text = combine_text_fields(sample, text_fields=text_fields)
        if len(text.strip()) < min_text_len:
            continue

        rows.append(
            {
                "id": sample.id,
                "text": text,
                "label": sample.label,
                "video_path": sample.video_path,
                "event": sample.metadata.event,
                "dataset": sample.dataset,
            }
        )

    df = pd.DataFrame(rows)
    if len(df) == 0:
        raise ValueError("No valid text samples found after filtering.")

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


def tokenize_texts(tokenizer, texts: list[str], max_length: int) -> dict:
    return tokenizer(
        texts,
        truncation=True,
        padding=False,
        max_length=max_length,
    )


def build_hf_model_and_tokenizer(
    model_name: str,
    num_labels: int,
    use_lora: bool,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    lora_dropout: float | None = None,
    target_modules: list[str] | None = None,
):
    if "deberta" in model_name.lower():
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
    )

    if use_lora:
        if not target_modules:
            raise ValueError("LoRA is enabled but target_modules is empty.")

        peft_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias="none",
        )
        model = get_peft_model(model, peft_config)

        for param in model.parameters():
            if param.requires_grad:
                param.data = param.data.float()

    return model, tokenizer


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


@dataclass
class TrialResult:
    trial_index: int
    trial_params: dict[str, Any]
    fold_metrics: list[dict[str, float]]
    mean_f1_macro: float
    std_f1_macro: float


def parameter_grid_from_config(search_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    return list(ParameterGrid(search_cfg))


def save_json(data: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def save_dataframe(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _build_training_args(
    output_dir: str | Path,
    seed: int,
    learning_rate: float,
    batch_size: int,
    gradient_accumulation_steps: int,
    num_train_epochs: int,
    weight_decay: float,
    fp16: bool,
) -> TrainingArguments:
    return TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_train_epochs=num_train_epochs,
        weight_decay=weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        report_to="none",
        seed=seed,
        fp16=fp16,
    )


def run_single_fold(
    model_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    output_dir: str | Path,
    seed: int,
    max_length: int,
    num_labels: int,
    use_lora: bool,
    target_modules: list[str] | None,
    learning_rate: float,
    batch_size: int,
    weight_decay: float,
    num_train_epochs: int,
    gradient_accumulation_steps: int,
    early_stopping_patience: int,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    lora_dropout: float | None = None,
) -> dict[str, float]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = build_hf_model_and_tokenizer(
        model_name=model_name,
        num_labels=num_labels,
        use_lora=use_lora,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
    )

    train_enc = tokenize_texts(tokenizer, train_df["text"].tolist(), max_length=max_length)
    val_enc = tokenize_texts(tokenizer, val_df["text"].tolist(), max_length=max_length)

    train_dataset = TextClassificationDataset(
        encodings=train_enc,
        labels=train_df["label"].tolist(),
        sample_ids=train_df["id"].tolist(),
    )
    val_dataset = TextClassificationDataset(
        encodings=val_enc,
        labels=val_df["label"].tolist(),
        sample_ids=val_df["id"].tolist(),
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = _build_training_args(
        output_dir=output_dir,
        seed=seed,
        learning_rate=learning_rate,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_train_epochs=num_train_epochs,
        weight_decay=weight_decay,
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)],
    )

    trainer.train()
    metrics = trainer.evaluate()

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
    max_length: int,
    num_labels: int,
    use_lora: bool,
    target_modules: list[str] | None,
    best_params: dict[str, Any],
) -> tuple[dict[str, float], pd.DataFrame]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = build_hf_model_and_tokenizer(
        model_name=model_name,
        num_labels=num_labels,
        use_lora=use_lora,
        lora_r=best_params.get("lora_r"),
        lora_alpha=best_params.get("lora_alpha"),
        lora_dropout=best_params.get("lora_dropout"),
        target_modules=target_modules,
    )

    trainval_enc = tokenize_texts(tokenizer, trainval_df["text"].tolist(), max_length=max_length)
    test_enc = tokenize_texts(tokenizer, test_df["text"].tolist(), max_length=max_length)

    trainval_dataset = TextClassificationDataset(
        encodings=trainval_enc,
        labels=trainval_df["label"].tolist(),
        sample_ids=trainval_df["id"].tolist(),
    )
    test_dataset = TextClassificationDataset(
        encodings=test_enc,
        labels=test_df["label"].tolist(),
        sample_ids=test_df["id"].tolist(),
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = _build_training_args(
        output_dir=output_dir,
        seed=seed,
        learning_rate=best_params["learning_rate"],
        batch_size=best_params["batch_size"],
        gradient_accumulation_steps=best_params["gradient_accumulation_steps"],
        num_train_epochs=best_params["num_train_epochs"],
        weight_decay=best_params["weight_decay"],
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=trainval_dataset,
        eval_dataset=test_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=best_params["early_stopping_patience"])],
    )

    trainer.train()
    test_metrics_raw = trainer.evaluate()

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
            "y_true": test_df["label"].tolist(),
            "y_pred": y_pred.tolist(),
            "text": test_df["text"].tolist(),
        }
    )

    pred_df["correct"] = pred_df["y_true"] == pred_df["y_pred"]
    pred_df.to_csv(output_dir / "test_predictions.csv", index=False)

    misclassified_df = pred_df[~pred_df["correct"]].copy()
    misclassified_df.to_csv(output_dir / "misclassified_examples.csv", index=False)

    save_confusion_matrix(
        y_true=test_df["label"].tolist(),
        y_pred=y_pred.tolist(),
        output_path=output_dir / "confusion_matrix.png",
    )

    trainer.save_model(str(output_dir / "best_model"))
    tokenizer.save_pretrained(str(output_dir / "best_model"))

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