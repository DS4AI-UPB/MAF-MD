from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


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


def extract_youtube_video_id(url: str) -> str:
    """
    Extract the YouTube video id from URLs like:
    https://www.youtube.com/watch?v=Y7MJlmbnLQA
    https://youtu.be/Y7MJlmbnLQA
    """
    url = str(url).strip()
    parsed = urlparse(url)

    if "youtube.com" in parsed.netloc:
        query = parse_qs(parsed.query)
        if "v" in query and len(query["v"]) > 0:
            return query["v"][0]

    if "youtu.be" in parsed.netloc:
        return parsed.path.lstrip("/").split("/")[0]

    return ""


def build_video_index(videos_dir: str | Path) -> dict[str, Path]:
    """
    Create a mapping from filename stem -> full path.
    Example:
      Y7MJlmbnLQA.mp4 -> {"Y7MJlmbnLQA": Path(...)}
    """
    videos_dir = Path(videos_dir)
    if not videos_dir.exists():
        raise FileNotFoundError(f"Videos directory not found: {videos_dir}")

    index: dict[str, Path] = {}

    for path in videos_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
            index[path.stem] = path

    return index


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Link local InVID videos to records based on YouTube IDs from source_url."
    )
    parser.add_argument(
        "--input_jsonl",
        type=str,
        required=True,
        help="Path to the existing standardized InVID JSONL file.",
    )
    parser.add_argument(
        "--videos_dir",
        type=str,
        required=True,
        help="Path to the directory containing local video files.",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default="data/processed/invid_dataset_local.jsonl",
        help="Path to the output JSONL with linked local video paths.",
    )
    parser.add_argument(
        "--keep_missing",
        action="store_true",
        help="Keep records even if no local video is found.",
    )
    args = parser.parse_args()

    records = load_jsonl(args.input_jsonl)
    video_index = build_video_index(args.videos_dir)

    print("=" * 80)
    print("Linking local InVID videos")
    print(f"Input JSONL: {args.input_jsonl}")
    print(f"Videos dir: {args.videos_dir}")
    print(f"Indexed local video files: {len(video_index)}")
    print(f"Output JSONL: {args.output_jsonl}")
    print("=" * 80)

    linked_records = []
    num_linked = 0
    num_missing_url = 0
    num_missing_video_id = 0
    num_missing_file = 0

    for record in records:
        record = dict(record)
        metadata = record.get("metadata", {})
        source_url = str(metadata.get("source_url", "")).strip()

        record.setdefault("video_path", "")

        if not source_url:
            record["video_link_status"] = "missing_source_url"
            record["video_link_message"] = "No source_url found in metadata."
            num_missing_url += 1
            if args.keep_missing:
                linked_records.append(record)
            continue

        youtube_id = extract_youtube_video_id(source_url)

        if not youtube_id:
            record["video_link_status"] = "missing_youtube_id"
            record["video_link_message"] = f"Could not extract YouTube ID from URL: {source_url}"
            num_missing_video_id += 1
            if args.keep_missing:
                linked_records.append(record)
            continue

        local_video_path = video_index.get(youtube_id)

        if local_video_path is None:
            record["video_link_status"] = "local_video_not_found"
            record["video_link_message"] = f"No local file found for YouTube ID: {youtube_id}"
            num_missing_file += 1
            if args.keep_missing:
                linked_records.append(record)
            continue

        record["video_path"] = str(local_video_path).replace("\\", "/")
        record["video_link_status"] = "linked"
        record["video_link_message"] = f"Matched by YouTube ID: {youtube_id}"
        record["metadata"]["youtube_id"] = youtube_id

        linked_records.append(record)
        num_linked += 1

    write_jsonl(linked_records, args.output_jsonl)

    print("\nDone.")
    print(f"Linked successfully: {num_linked}")
    print(f"Missing source_url: {num_missing_url}")
    print(f"Missing YouTube ID: {num_missing_video_id}")
    print(f"Missing local file: {num_missing_file}")
    print(f"Records written: {len(linked_records)}")
    print(f"Saved to: {args.output_jsonl}")


if __name__ == "__main__":
    main()