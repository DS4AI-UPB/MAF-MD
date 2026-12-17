from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


LABEL_MAP = {
    "fake": 1,
    "real": 0,
}


def load_json_lines(json_path: str | Path) -> list[dict]:
    """
    Load FakeTT data.json.
    It appears to be line-delimited JSON objects, not necessarily a JSON array.
    """
    json_path = Path(json_path)
    if not json_path.exists():
        raise FileNotFoundError(f"Input file not found: {json_path}")

    records = []
    with json_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                records.append(obj)
            except Exception as e:
                raise ValueError(f"Failed to parse line {line_idx} in {json_path}: {e}") from e

    if not records:
        raise ValueError(f"No valid JSON records found in {json_path}")

    return records


def build_video_index(videos_dir: str | Path) -> dict[str, Path]:
    """
    Build a map from filename stem -> full path.
    Example:
      7332393503843962144.mp4 -> {"7332393503843962144": Path(...)}
    """
    videos_dir = Path(videos_dir)
    if not videos_dir.exists():
        raise FileNotFoundError(f"Videos directory not found: {videos_dir}")

    index: dict[str, Path] = {}

    for path in videos_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
            index[path.stem] = path

    return index


def normalize_label(raw_label: str) -> int:
    raw_label = str(raw_label).strip().lower()
    if raw_label not in LABEL_MAP:
        raise ValueError(f"Unknown annotation value: {raw_label}")
    return LABEL_MAP[raw_label]


def build_standard_record(obj: dict, video_index: dict[str, Path], keep_missing: bool) -> dict | None:
    video_id = str(obj.get("video_id", "")).strip()
    if not video_id:
        return None

    annotation = obj.get("annotation", "")
    label = normalize_label(annotation)

    description = str(obj.get("description", "") or "").strip()
    event = str(obj.get("event", "") or "").strip()
    user_description = str(obj.get("user_description", "") or "").strip()
    user_certify = obj.get("user_certify", 0)
    publish_time = obj.get("publish_time", None)

    local_video_path = video_index.get(video_id)

    if local_video_path is None and not keep_missing:
        return None

    record = {
        "id": video_id,
        "dataset": "fakett",
        "video_path": str(local_video_path).replace("\\", "/") if local_video_path else "",
        "frame_paths": [],
        "caption": description,
        "ocr_text": "",
        "asr_text": "",
        "label": label,
        "metadata": {
            "platform": "tiktok",
            "language": "en",
            "topic": "",
            "event": event,
            "source_url": "",
            "user_description": user_description,
            "user_certify": user_certify,
            "publish_time": publish_time,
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
    parser = argparse.ArgumentParser(description="Prepare FakeTT dataset into the project's standard JSONL format.")
    parser.add_argument(
        "--input_json",
        type=str,
        required=True,
        help="Path to FakeTT data.json file.",
    )
    parser.add_argument(
        "--videos_dir",
        type=str,
        required=True,
        help="Path to the FakeTT videos directory.",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default="data/processed/fakett_dataset.jsonl",
        help="Output JSONL path.",
    )
    parser.add_argument(
        "--keep_missing",
        action="store_true",
        help="Keep records even if local video file is missing.",
    )
    args = parser.parse_args()

    raw_records = load_json_lines(args.input_json)
    video_index = build_video_index(args.videos_dir)

    print("=" * 80)
    print("Preparing FakeTT dataset")
    print(f"Input JSON: {args.input_json}")
    print(f"Videos dir: {args.videos_dir}")
    print(f"Indexed videos: {len(video_index)}")
    print(f"Output JSONL: {args.output_jsonl}")
    print("=" * 80)

    output_records = []
    num_written = 0
    num_skipped_missing_video = 0
    num_failed = 0
    num_fake = 0
    num_real = 0

    for obj in raw_records:
        try:
            video_id = str(obj.get("video_id", "")).strip()
            if video_id and video_id not in video_index and not args.keep_missing:
                num_skipped_missing_video += 1
                continue

            record = build_standard_record(obj, video_index, keep_missing=args.keep_missing)
            if record is None:
                num_failed += 1
                continue

            output_records.append(record)
            num_written += 1

            if record["label"] == 1:
                num_fake += 1
            else:
                num_real += 1

        except Exception as e:
            num_failed += 1
            print(f"[WARN] Failed to process record: {e}")

    write_jsonl(output_records, args.output_jsonl)

    print("\nDone.")
    print(f"Records written: {num_written}")
    print(f"Skipped missing videos: {num_skipped_missing_video}")
    print(f"Failed records: {num_failed}")
    print(f"Fake count: {num_fake}")
    print(f"Real count: {num_real}")
    print(f"Saved to: {args.output_jsonl}")


if __name__ == "__main__":
    main()