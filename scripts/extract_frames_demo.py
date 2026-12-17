from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data.frame_sampler import sample_uniform_frame_indices
from src.data.video_io import read_frames_at_indices


def save_rgb_frame_as_jpg(frame_rgb, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    success = cv2.imwrite(str(output_path), frame_bgr)

    if not success:
        raise ValueError(f"Failed to save frame to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract uniformly sampled frames from a video.")
    parser.add_argument(
        "--video_path",
        type=str,
        required=True,
        help="Path to a local video file.",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=8,
        help="Number of frames to sample uniformly.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory where extracted frames will be saved.",
    )
    args = parser.parse_args()

    frame_indices = sample_uniform_frame_indices(
        video_path=args.video_path,
        num_samples=args.num_frames,
    )

    frames = read_frames_at_indices(
        video_path=args.video_path,
        frame_indices=frame_indices,
    )

    print("=" * 80)
    print("Extracting frames")
    print("=" * 80)
    print(f"Video: {args.video_path}")
    print(f"Sampled frame indices: {frame_indices}")
    print(f"Output dir: {args.output_dir}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, (frame_idx, frame_rgb) in enumerate(zip(frame_indices, frames)):
        output_path = output_dir / f"frame_{i:03d}_idx_{frame_idx:06d}.jpg"
        save_rgb_frame_as_jpg(frame_rgb, output_path)
        print(f"Saved: {output_path}")

    print("\nFrame extraction completed successfully.")


if __name__ == "__main__":
    main()