from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from transformers import AutoImageProcessor, AutoTokenizer, EarlyStoppingCallback, Trainer, TrainingArguments

try:
    from transformers import VivitImageProcessor
except Exception:
    VivitImageProcessor = None

from src.data.dataset import JsonlVideoDataset
from src.data.multimodal_frame_text_dataset import MultimodalCollator, MultimodalFrameTextDataset
from src.models.text_video_fusion_model import TextVideoFusionModel
from src.visualization.video_plots import save_confusion_matrix, save_training_curves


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
    from sklearn.model_selection import ParameterGrid
    return list(ParameterGrid(search_cfg))


def load_video_processor(model_name: str):
    if "vivit" in model_name.lower() and VivitImageProcessor is not None:
        return VivitImageProcessor.from_pretrained(model_name)
    return AutoImageProcessor.from_pretrained(model_name)


def extract_text_from_sample(sample: Any) -> str:
    candidates = []
    for attr in ["text", "description", "title", "caption", "content"]:
        if hasattr(sample, attr):
            value = getattr(sample, attr)
            if value:
                candidates.append(str(value))

    metadata = getattr(sample, "metadata", None)
    if metadata is not None:
        for attr in ["text", "description", "title", "caption", "content"]:
            if hasattr(metadata, attr):
                value = getattr(metadata, attr)
                if value:
                    candidates.append(str(value))
        if isinstance(metadata, dict):
            for key in ["text", "description", "title", "caption", "content"]:
                value = metadata.get(key)
                if value:
                    candidates.append(str(value))

    for value in candidates:
        clean = str(value).strip()
        if clean:
            return clean
    return ""


def load_text_video_records(
    dataset_jsonl: str | Path,
    frame_cache_csv: str | Path,
    min_text_len: int = 3,
) -> pd.DataFrame:
    dataset = JsonlVideoDataset(jsonl_path=dataset_jsonl, verify_files=False, max_samples=None)

    text_rows = []
    for sample in dataset.samples:
        text = extract_text_from_sample(sample)
        if not text or len(text.strip()) < min_text_len:
            continue
        text_rows.append(
            {
                "id": str(sample.id),
                "dataset": sample.dataset,
                "label": int(sample.label),
                "text": text.strip(),
                "video_path": str(sample.video_path) if sample.video_path else "",
            }
        )

    text_df = pd.DataFrame(text_rows)
    if text_df.empty:
        raise ValueError("No usable text rows extracted from dataset JSONL.")

    frame_df = pd.read_csv(frame_cache_csv)
    frame_df["id"] = frame_df["id"].astype(str)

    merged = text_df.merge(
        frame_df,
        on=["id", "dataset", "label"],
        how="inner",
        suffixes=("_text", "_video"),
    )
    merged["text"] = merged["text"].astype(str)
    merged = merged[merged["text"].str.len() >= min_text_len].reset_index(drop=True)

    if merged.empty:
        raise ValueError("No usable multimodal rows after joining text records with frame cache.")
    return merged


def create_holdout_split(df: pd.DataFrame, test_size: float, seed: int):
    trainval_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["label"],
        random_state=seed,
    )
    return trainval_df.reset_index(drop=True), test_df.reset_index(drop=True)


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
    dataloader_num_workers: int = 4,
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


def save_multimodal_artifact(model, tokenizer, image_processor, output_dir, metadata):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / "pytorch_model.bin")
    tokenizer.save_pretrained(str(output_dir / "text_tokenizer"))
    image_processor.save_pretrained(str(output_dir / "video_processor"))
    with (output_dir / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def build_model_tokenizer_and_processor(
    text_model_name: str,
    video_model_name: str,
    num_labels: int,
    text_proj_dim: int,
    video_proj_dim: int,
    fusion_hidden_dim: int,
    dropout: float,
    use_text_lora: bool,
    text_lora_r: int | None,
    text_lora_alpha: int | None,
    text_lora_dropout: float | None,
    text_target_modules: list[str] | None,
    use_video_lora: bool,
    video_lora_r: int | None,
    video_lora_alpha: int | None,
    video_lora_dropout: float | None,
    video_target_modules: list[str] | None,
):
    tokenizer = AutoTokenizer.from_pretrained(text_model_name)
    image_processor = load_video_processor(video_model_name)

    model = TextVideoFusionModel(
        text_model_name=text_model_name,
        video_model_name=video_model_name,
        num_labels=num_labels,
        text_proj_dim=text_proj_dim,
        video_proj_dim=video_proj_dim,
        fusion_hidden_dim=fusion_hidden_dim,
        dropout=dropout,
        use_text_lora=use_text_lora,
        text_lora_r=text_lora_r,
        text_lora_alpha=text_lora_alpha,
        text_lora_dropout=text_lora_dropout,
        text_target_modules=text_target_modules,
        use_video_lora=use_video_lora,
        video_lora_r=video_lora_r,
        video_lora_alpha=video_lora_alpha,
        video_lora_dropout=video_lora_dropout,
        video_target_modules=video_target_modules,
    )
    return model, tokenizer, image_processor


def run_single_fold(
    text_model_name: str,
    video_model_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    output_dir: str | Path,
    seed: int,
    num_labels: int,
    text_max_length: int,
    text_proj_dim: int,
    video_proj_dim: int,
    fusion_hidden_dim: int,
    dropout: float,
    use_text_lora: bool,
    text_target_modules: list[str] | None,
    use_video_lora: bool,
    video_target_modules: list[str] | None,
    learning_rate: float,
    batch_size: int,
    weight_decay: float,
    num_train_epochs: int,
    gradient_accumulation_steps: int,
    early_stopping_patience: int,
    warmup_ratio: float,
    lr_scheduler_type: str,
    max_grad_norm: float,
    text_lora_r: int | None = None,
    text_lora_alpha: int | None = None,
    text_lora_dropout: float | None = None,
    video_lora_r: int | None = None,
    video_lora_alpha: int | None = None,
    video_lora_dropout: float | None = None,
) -> dict[str, float]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer, image_processor = build_model_tokenizer_and_processor(
        text_model_name=text_model_name,
        video_model_name=video_model_name,
        num_labels=num_labels,
        text_proj_dim=text_proj_dim,
        video_proj_dim=video_proj_dim,
        fusion_hidden_dim=fusion_hidden_dim,
        dropout=dropout,
        use_text_lora=use_text_lora,
        text_lora_r=text_lora_r,
        text_lora_alpha=text_lora_alpha,
        text_lora_dropout=text_lora_dropout,
        text_target_modules=text_target_modules,
        use_video_lora=use_video_lora,
        video_lora_r=video_lora_r,
        video_lora_alpha=video_lora_alpha,
        video_lora_dropout=video_lora_dropout,
        video_target_modules=video_target_modules,
    )

    train_dataset = MultimodalFrameTextDataset(
        df=train_df,
        text_tokenizer=tokenizer,
        image_processor=image_processor,
        text_col="text",
        max_length=text_max_length,
    )
    val_dataset = MultimodalFrameTextDataset(
        df=val_df,
        text_tokenizer=tokenizer,
        image_processor=image_processor,
        text_col="text",
        max_length=text_max_length,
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
        data_collator=MultimodalCollator(),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)],
    )

    trainer.train()
    metrics = trainer.evaluate()

    save_multimodal_artifact(
        model=trainer.model,
        tokenizer=tokenizer,
        image_processor=image_processor,
        output_dir=output_dir / "best_model",
        metadata={
            "text_model_name": text_model_name,
            "video_model_name": video_model_name,
            "num_labels": num_labels,
            "text_max_length": text_max_length,
            "text_proj_dim": text_proj_dim,
            "video_proj_dim": video_proj_dim,
            "fusion_hidden_dim": fusion_hidden_dim,
            "dropout": dropout,
        },
    )

    history_df = pd.DataFrame(trainer.state.log_history)
    if not history_df.empty:
        history_df.to_csv(output_dir / "log_history.csv", index=False)
        save_training_curves(history_df, output_dir)

    return {
        "eval_accuracy": float(metrics.get("eval_accuracy", 0.0)),
        "eval_precision_macro": float(metrics.get("eval_precision_macro", 0.0)),
        "eval_recall_macro": float(metrics.get("eval_recall_macro", 0.0)),
        "eval_f1_macro": float(metrics.get("eval_f1_macro", 0.0)),
        "eval_f1_weighted": float(metrics.get("eval_f1_weighted", 0.0)),
    }


def retrain_best_and_evaluate_test(
    text_model_name: str,
    video_model_name: str,
    trainval_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str | Path,
    seed: int,
    num_labels: int,
    text_max_length: int,
    use_text_lora: bool,
    text_target_modules: list[str] | None,
    use_video_lora: bool,
    video_target_modules: list[str] | None,
    best_params: dict[str, Any],
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer, image_processor = build_model_tokenizer_and_processor(
        text_model_name=text_model_name,
        video_model_name=video_model_name,
        num_labels=num_labels,
        text_proj_dim=best_params.get("text_proj_dim", 256),
        video_proj_dim=best_params.get("video_proj_dim", 256),
        fusion_hidden_dim=best_params.get("fusion_hidden_dim", 256),
        dropout=best_params.get("dropout", 0.1),
        use_text_lora=use_text_lora,
        text_lora_r=best_params.get("text_lora_r"),
        text_lora_alpha=best_params.get("text_lora_alpha"),
        text_lora_dropout=best_params.get("text_lora_dropout"),
        text_target_modules=text_target_modules,
        use_video_lora=use_video_lora,
        video_lora_r=best_params.get("video_lora_r"),
        video_lora_alpha=best_params.get("video_lora_alpha"),
        video_lora_dropout=best_params.get("video_lora_dropout"),
        video_target_modules=video_target_modules,
    )

    trainval_dataset = MultimodalFrameTextDataset(trainval_df, tokenizer, image_processor, text_col="text", max_length=text_max_length)
    test_dataset = MultimodalFrameTextDataset(test_df, tokenizer, image_processor, text_col="text", max_length=text_max_length)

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
        data_collator=MultimodalCollator(),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=best_params["early_stopping_patience"])],
    )

    trainer.train()
    test_metrics_raw = trainer.evaluate()

    save_multimodal_artifact(
        model=trainer.model,
        tokenizer=tokenizer,
        image_processor=image_processor,
        output_dir=output_dir / "best_model",
        metadata={
            "text_model_name": text_model_name,
            "video_model_name": video_model_name,
            "num_labels": num_labels,
            "text_max_length": text_max_length,
            **best_params,
        },
    )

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
            "text": test_df["text"].tolist(),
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
