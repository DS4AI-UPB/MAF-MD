from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.training.hf_video_utils import load_video_records
from src.utils.config import load_yaml_config


def save_hist(df: pd.DataFrame, col: str, title: str, output_path: Path) -> None:
    plt.figure(figsize=(8, 4))
    plt.hist(df[col], bins=30)
    plt.title(title)
    plt.xlabel(col)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--dataset", required=True, choices=["fakett", "fvc"])
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    dataset_jsonl = config["datasets"][args.dataset]["dataset_jsonl"]

    output_dir = Path("outputs") / "eda_video" / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_video_records(
        dataset_jsonl=dataset_jsonl,
        only_valid_video=True,
        min_duration_sec=0.0,
    )
    df.to_csv(output_dir / "video_records.csv", index=False)

    summary = {
        "num_records": len(df),
        "num_fake": int((df["label"] == 1).sum()),
        "num_real": int((df["label"] == 0).sum()),
        "duration_mean": float(df["duration_sec"].mean()),
        "duration_median": float(df["duration_sec"].median()),
        "fps_mean": float(df["fps"].mean()),
        "frame_count_mean": float(df["frame_count"].mean()),
        "width_mean": float(df["width"].mean()),
        "height_mean": float(df["height"].mean()),
    }
    pd.DataFrame([summary]).to_csv(output_dir / "summary.csv", index=False)

    save_hist(df, "duration_sec", "Video Duration Distribution", output_dir / "duration_hist.png")
    save_hist(df, "fps", "FPS Distribution", output_dir / "fps_hist.png")
    save_hist(df, "frame_count", "Frame Count Distribution", output_dir / "frame_count_hist.png")

    class_counts = df["label"].value_counts().sort_index()
    plt.figure(figsize=(5, 4))
    plt.bar(["real", "fake"], [class_counts.get(0, 0), class_counts.get(1, 0)])
    plt.title("Class Distribution")
    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution.png")
    plt.close()

    print(f"Saved EDA to: {output_dir}")


if __name__ == "__main__":
    main()