from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# Make src importable when script is run directly
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


LABEL_MAP = {
    "fake": 1,
    "real": 0,
}


def load_fvc_csv(csv_path: str | Path) -> pd.DataFrame:
    """
    Load the main FVC.csv file.

    Expected columns:
    - cascade_id
    - video_url
    - label
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Main CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    required_cols = {"cascade_id", "video_url", "label"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")

    return df


def load_text_queries_csv(csv_path: str | Path) -> pd.DataFrame:
    """
    Load the optional FVC_text_queries.csv file.

    This file may contain parsing issues on some rows, so we load it
    with a tolerant parser and skip malformed lines.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Text queries CSV not found: {csv_path}")

    df = pd.read_csv(
        csv_path,
        engine="python",
        on_bad_lines="skip",
    )

    required_cols = {"cascade_id", "video_url", "label", "event_title"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")

    return df


def normalize_label(raw_label: str) -> int:
    raw_label = str(raw_label).strip().lower()
    if raw_label not in LABEL_MAP:
        raise ValueError(f"Unknown label value: {raw_label}")
    return LABEL_MAP[raw_label]


def merge_main_with_text_queries(
    main_df: pd.DataFrame,
    text_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """
    Merge the main FVC file with optional text queries metadata.
    We merge primarily on cascade_id.
    """
    if text_df is None:
        merged = main_df.copy()
        merged["event_title"] = ""
        return merged

    # Keep only useful columns and deduplicate by cascade_id
    text_df = text_df[["cascade_id", "event_title"]].drop_duplicates(subset=["cascade_id"])

    merged = main_df.merge(
        text_df,
        on="cascade_id",
        how="left",
    )

    merged["event_title"] = merged["event_title"].fillna("")
    return merged


def build_record(row: pd.Series) -> dict:
    cascade_id = str(row["cascade_id"]).strip()
    video_url = str(row["video_url"]).strip()
    label = normalize_label(row["label"])
    event_title = str(row.get("event_title", "")).strip()

    record = {
        "id": cascade_id,
        "dataset": "invid",
        "video_path": "",
        "frame_paths": [],
        "caption": event_title,
        "ocr_text": "",
        "asr_text": "",
        "label": label,
        "metadata": {
            "platform": "social_media",
            "language": "en",
            "topic": "",
            "event": event_title,
            "source_url": video_url,
        },
    }
    return record


def write_jsonl(records: list[dict], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert InVID/FVC CSV files into the internal JSONL format."
    )
    parser.add_argument(
        "--main_csv",
        type=str,
        required=True,
        help="Path to FVC.csv",
    )
    parser.add_argument(
        "--text_queries_csv",
        type=str,
        default=None,
        help="Optional path to FVC_text_queries.csv",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default="data/processed/invid_dataset.jsonl",
        help="Output path for the standardized JSONL dataset",
    )
    args = parser.parse_args()

    print("=" * 80)
    print("Preparing InVID dataset")
    print(f"Main CSV: {args.main_csv}")
    print(f"Text queries CSV: {args.text_queries_csv}")
    print(f"Output JSONL: {args.output_jsonl}")
    print("=" * 80)

    main_df = load_fvc_csv(args.main_csv)
    print(f"Loaded main CSV with {len(main_df)} rows.")

    text_df = None
    if args.text_queries_csv is not None:
        text_df = load_text_queries_csv(args.text_queries_csv)
        print(f"Loaded text queries CSV with {len(text_df)} valid rows.")
    else:
        print("No text queries CSV provided.")

    merged_df = merge_main_with_text_queries(main_df, text_df)
    print(f"Merged dataframe has {len(merged_df)} rows.")

    records = []
    skipped = 0

    for _, row in merged_df.iterrows():
        try:
            record = build_record(row)
            records.append(record)
        except Exception as e:
            skipped += 1
            print(f"[WARN] Skipping row بسبب error: {e}")

    write_jsonl(records, args.output_jsonl)

    label_counts = pd.Series([r["label"] for r in records]).value_counts().to_dict()

    print("\nConversion completed.")
    print(f"Records written: {len(records)}")
    print(f"Skipped rows: {skipped}")
    print(f"Label distribution: {label_counts}")
    print(f"Saved to: {args.output_jsonl}")


if __name__ == "__main__":
    main()