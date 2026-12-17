from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def save_training_curves(history_df: pd.DataFrame, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if history_df.empty:
        return

    train_df = history_df[history_df["loss"].notna()] if "loss" in history_df.columns else pd.DataFrame()
    eval_df = history_df[history_df["eval_loss"].notna()] if "eval_loss" in history_df.columns else pd.DataFrame()

    if not train_df.empty and "epoch" in train_df.columns:
        plt.figure(figsize=(8, 4))
        plt.plot(train_df["epoch"], train_df["loss"], marker="o")
        plt.title("Training Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.tight_layout()
        plt.savefig(output_dir / "train_loss_curve.png")
        plt.close()

    if not eval_df.empty and "epoch" in eval_df.columns:
        plt.figure(figsize=(8, 4))
        plt.plot(eval_df["epoch"], eval_df["eval_loss"], marker="o")
        plt.title("Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.tight_layout()
        plt.savefig(output_dir / "eval_loss_curve.png")
        plt.close()

    if not eval_df.empty and "epoch" in eval_df.columns and "eval_f1_macro" in eval_df.columns:
        plt.figure(figsize=(8, 4))
        plt.plot(eval_df["epoch"], eval_df["eval_f1_macro"], marker="o")
        plt.title("Validation Macro-F1")
        plt.xlabel("Epoch")
        plt.ylabel("Macro-F1")
        plt.tight_layout()
        plt.savefig(output_dir / "eval_f1_curve.png")
        plt.close()

    if not eval_df.empty and "epoch" in eval_df.columns and "eval_accuracy" in eval_df.columns:
        plt.figure(figsize=(8, 4))
        plt.plot(eval_df["epoch"], eval_df["eval_accuracy"], marker="o")
        plt.title("Validation Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.tight_layout()
        plt.savefig(output_dir / "eval_accuracy_curve.png")
        plt.close()


def save_confusion_matrix(y_true, y_pred, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5, 5))
    disp.plot(ax=ax, colorbar=False)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_bar_plot_from_dataframe(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 5))
    plt.bar(df[x_col].astype(str), df[y_col])
    plt.title(title)
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
