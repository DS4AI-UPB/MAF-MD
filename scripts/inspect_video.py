from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data.video_io import get_video_metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a video file.")
    parser.add_argument(
        "--video_path",
        type=str,
        required=True,
        help="Path to a local video file.",
    )
    args = parser.parse_args()

    metadata = get_video_metadata(args.video_path)

    print("=" * 80)
    print("Video inspection")
    print("=" * 80)
    print(f"Path: {metadata.path}")
    print(f"Number of frames: {metadata.num_frames}")
    print(f"FPS: {metadata.fps}")
    print(f"Duration (sec): {metadata.duration_sec:.2f}")
    print(f"Resolution: {metadata.width}x{metadata.height}")


if __name__ == "__main__":
    main()