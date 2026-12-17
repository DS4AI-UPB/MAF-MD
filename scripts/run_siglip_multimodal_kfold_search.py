from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.training.siglip_multimodal_utils import (
    create_holdout_split,
    load_text_video_records,
    parameter_grid_from_config,
    retrain_best_and_evaluate_test,
    run_single_fold,
    save_dataframe,
    save_json,
)
from src.utils.config import load_yaml_config
from src.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="SigLIP multimodal k-fold search")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--dataset", default=None, choices=["fakett", "fvc"])
    parser.add_argument("--max_trials", type=int, default=None)
    parser.add_argument("--start_trial", type=int, default=1)
    parser.add_argument("--end_trial", type=int, default=None)
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    set_seed(config["project"]["seed"])

    dataset_name = args.dataset or config["experiment"]["dataset_name"]
    dataset_jsonl = config["datasets"][dataset_name]["dataset_jsonl"]
    frame_cache_csv = config["datasets"][dataset_name]["frame_cache_csv"]

    df = load_text_video_records(
        dataset_jsonl=dataset_jsonl,
        frame_cache_csv=frame_cache_csv,
        min_text_len=config["data"].get("min_text_len", 3),
    )

    model_alias = config["model"].get("model_alias", config["model"]["model_name"].replace("/", "_"))
    output_dir = Path("outputs") / config["experiment"]["task"] / model_alias / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    trainval_df, test_df = create_holdout_split(
        df=df,
        test_size=config["data"]["test_size"],
        seed=config["project"]["seed"],
    )

    save_dataframe(trainval_df, output_dir / "trainval_records.csv")
    save_dataframe(test_df, output_dir / "test_records.csv")

    search_space = parameter_grid_from_config(config["search"])
    if args.max_trials is not None:
        search_space = search_space[: args.max_trials]

    full_space_len = len(search_space)
    start_idx = max(args.start_trial - 1, 0)
    end_idx = args.end_trial if args.end_trial is not None else len(search_space)
    search_space = search_space[start_idx:end_idx]

    print("=" * 100)
    print("SigLIP multimodal k-fold search")
    print(f"Dataset: {dataset_name}")
    print(f"Model: {config['model']['model_name']}")
    print(f"Train/Val size: {len(trainval_df)}")
    print(f"Test size: {len(test_df)}")
    print(f"Trials to run now: {len(search_space)}")
    print("=" * 100)

    skf = StratifiedKFold(
        n_splits=config["cv"]["n_splits"],
        shuffle=True,
        random_state=config["project"]["seed"],
    )

    trial_results = []
    best_trial = None
    best_mean_f1 = -1.0

    X = trainval_df["id"].tolist()
    y = trainval_df["label"].tolist()

    for offset, trial_params in enumerate(search_space, start=0):
        trial_idx = args.start_trial + offset
        print("-" * 100)
        print(f"Trial {trial_idx}/{full_space_len}")
        print(trial_params)

        fold_metrics = []

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
            fold_train_df = trainval_df.iloc[train_idx].reset_index(drop=True)
            fold_val_df = trainval_df.iloc[val_idx].reset_index(drop=True)

            fold_output_dir = output_dir / "cv_runs" / f"trial_{trial_idx:03d}" / f"fold_{fold_idx:02d}"

            metrics = run_single_fold(
                model_name=config["model"]["model_name"],
                train_df=fold_train_df,
                val_df=fold_val_df,
                output_dir=fold_output_dir,
                seed=config["project"]["seed"] + fold_idx,
                num_labels=config["data"]["num_labels"],
                text_max_length=config["data"]["text_max_length"],
                fusion_hidden_dim=trial_params.get("fusion_hidden_dim", config["fusion"].get("fusion_hidden_dim", 256)),
                dropout=trial_params.get("dropout", config["fusion"].get("dropout", 0.1)),
                freeze_backbone=trial_params.get("freeze_backbone", False),
                learning_rate=trial_params["learning_rate"],
                batch_size=trial_params["batch_size"],
                weight_decay=trial_params["weight_decay"],
                num_train_epochs=trial_params["num_train_epochs"],
                gradient_accumulation_steps=trial_params["gradient_accumulation_steps"],
                early_stopping_patience=trial_params["early_stopping_patience"],
                warmup_ratio=trial_params.get("warmup_ratio", 0.0),
                lr_scheduler_type=trial_params.get("lr_scheduler_type", "linear"),
                max_grad_norm=trial_params.get("max_grad_norm", 1.0),
            )
            fold_metrics.append(metrics)
            print(f"Fold {fold_idx} eval_f1_macro = {metrics['eval_f1_macro']:.4f}")

        mean_f1 = float(np.mean([m["eval_f1_macro"] for m in fold_metrics]))
        std_f1 = float(np.std([m["eval_f1_macro"] for m in fold_metrics]))

        trial_result = {
            "trial_index": trial_idx,
            "trial_params": trial_params,
            "fold_metrics": fold_metrics,
            "mean_f1_macro": mean_f1,
            "std_f1_macro": std_f1,
        }
        trial_results.append(trial_result)

        if mean_f1 > best_mean_f1:
            best_mean_f1 = mean_f1
            best_trial = trial_result

        print(f"Trial mean f1_macro: {mean_f1:.4f} ± {std_f1:.4f}")

    if best_trial is None:
        raise ValueError("No trial completed successfully.")

    save_json(
        {
            "dataset_name": dataset_name,
            "model_name": config["model"]["model_name"],
            "all_trials": trial_results,
            "best_trial": best_trial,
        },
        output_dir / "cv_search_results.json",
    )

    trial_rows, fold_rows = [], []
    for trial in trial_results:
        row = dict(trial["trial_params"])
        row["trial_index"] = trial["trial_index"]
        row["mean_f1_macro"] = trial["mean_f1_macro"]
        row["std_f1_macro"] = trial["std_f1_macro"]
        trial_rows.append(row)

        for fold_idx, fm in enumerate(trial["fold_metrics"], start=1):
            fold_rows.append(
                {
                    "trial_index": trial["trial_index"],
                    "fold_index": fold_idx,
                    **trial["trial_params"],
                    **fm,
                }
            )

    save_dataframe(pd.DataFrame(trial_rows), output_dir / "trial_summary.csv")
    save_dataframe(pd.DataFrame(fold_rows), output_dir / "fold_summary.csv")

    best_params = best_trial["trial_params"]

    test_metrics, pred_df = retrain_best_and_evaluate_test(
        model_name=config["model"]["model_name"],
        trainval_df=trainval_df,
        test_df=test_df,
        output_dir=output_dir / "final_model",
        seed=config["project"]["seed"],
        num_labels=config["data"]["num_labels"],
        text_max_length=config["data"]["text_max_length"],
        best_params=best_params,
    )

    final_results = {
        "dataset_name": dataset_name,
        "model_name": config["model"]["model_name"],
        "best_trial": best_trial,
        "test_metrics": test_metrics,
    }
    save_json(final_results, output_dir / "final_results.json")

    final_metrics_df = pd.DataFrame([{
        "dataset_name": dataset_name,
        "model_name": config["model"]["model_name"],
        **test_metrics,
        "best_cv_mean_f1_macro": best_trial["mean_f1_macro"],
        "best_cv_std_f1_macro": best_trial["std_f1_macro"],
        **best_trial["trial_params"],
    }])
    save_dataframe(final_metrics_df, output_dir / "final_test_metrics.csv")

    print("Final test metrics:")
    print(test_metrics)
    print(f"Saved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
