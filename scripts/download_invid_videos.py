from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data.download import (
    download_file,
    download_with_ytdlp,
    guess_extension_from_url,
    looks_like_direct_video_url,
)


def load_jsonl(jsonl_path: str | Path) -> list[dict]:
    jsonl_path = Path(jsonl_path)
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Input JSONL not found: {jsonl_path}")

    records = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception as e:
                raise ValueError(f"Failed to parse line {line_idx}: {e}") from e
    return records


def write_jsonl(records: list[dict], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download local video files for InVID dataset entries."
    )
    parser.add_argument(
        "--input_jsonl",
        type=str,
        required=True,
        help="Path to the standardized input JSONL dataset.",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default="data/processed/invid_dataset_with_paths.jsonl",
        help="Path to the updated JSONL with local video paths.",
    )
    parser.add_argument(
        "--videos_dir",
        type=str,
        default="data/raw/invid/videos",
        help="Directory where downloaded videos will be stored.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional limit for debugging.",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip downloading videos that already exist locally.",
    )
    args = parser.parse_args()

    input_jsonl = Path(args.input_jsonl)
    output_jsonl = Path(args.output_jsonl)
    videos_dir = Path(args.videos_dir)
    videos_dir.mkdir(parents=True, exist_ok=True)

    records = load_jsonl(input_jsonl)

    if args.max_samples is not None:
        records = records[: args.max_samples]

    print("=" * 80)
    print("Downloading InVID videos")
    print(f"Input JSONL: {input_jsonl}")
    print(f"Output JSONL: {output_jsonl}")
    print(f"Videos dir: {videos_dir}")
    print(f"Num records to process: {len(records)}")
    print("=" * 80)

    num_success = 0
    num_failed = 0
    num_skipped = 0
    num_direct = 0
    num_ytdlp = 0

    updated_records = []

    for record in tqdm(records, desc="Downloading"):
        record = dict(record)

        metadata = record.get("metadata", {})
        source_url = str(metadata.get("source_url", "")).strip()
        sample_id = str(record.get("id", "")).strip()

        record.setdefault("video_path", "")
        record.setdefault("download_status", "not_attempted")
        record.setdefault("download_message", "")

        if not source_url:
            record["download_status"] = "failed"
            record["download_message"] = "Missing source_url."
            num_failed += 1
            updated_records.append(record)
            continue

        if not sample_id:
            record["download_status"] = "failed"
            record["download_message"] = "Missing sample id."
            num_failed += 1
            updated_records.append(record)
            continue

        existing_matches = list(videos_dir.glob(f"{sample_id}.*"))
        existing_video_matches = [p for p in existing_matches if p.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}]

        if args.skip_existing and existing_video_matches:
            local_video_path = existing_video_matches[0]
            record["video_path"] = str(local_video_path).replace("\\", "/")
            record["download_status"] = "skipped_existing"
            record["download_message"] = "Local file already exists."
            num_skipped += 1
            updated_records.append(record)
            continue

        if looks_like_direct_video_url(source_url):
            ext = guess_extension_from_url(source_url, default=".mp4")
            local_video_path = videos_dir / f"{sample_id}{ext}"

            success, message = download_file(
                url=source_url,
                output_path=local_video_path,
            )

            if success:
                record["video_path"] = str(local_video_path).replace("\\", "/")
                record["download_status"] = "downloaded_direct"
                record["download_message"] = message
                num_success += 1
                num_direct += 1
            else:
                record["video_path"] = ""
                record["download_status"] = "failed"
                record["download_message"] = message
                num_failed += 1

            updated_records.append(record)
            continue

        success, message, local_video_path = download_with_ytdlp(
            url=source_url,
            output_dir=videos_dir,
            sample_id=sample_id,
        )

        if success:
            record["video_path"] = local_video_path
            record["download_status"] = "downloaded_ytdlp"
            record["download_message"] = message
            num_success += 1
            num_ytdlp += 1
        else:
            record["video_path"] = ""
            record["download_status"] = "failed"
            record["download_message"] = message
            num_failed += 1

        updated_records.append(record)

    write_jsonl(updated_records, output_jsonl)

    print("\nDone.")
    print(f"Downloaded successfully: {num_success}")
    print(f" - direct URLs: {num_direct}")
    print(f" - yt-dlp URLs: {num_ytdlp}")
    print(f"Skipped existing: {num_skipped}")
    print(f"Failed: {num_failed}")
    print(f"Saved updated dataset to: {output_jsonl}")


if __name__ == "__main__":
    main()