from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data.dataset import JsonlVideoDataset


def inspect_video_basic(video_path: str | Path) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration = frame_count / fps if fps > 0 else 0.0
    cap.release()

    return {
        "frame_count": frame_count,
        "fps": fps,
        "width": width,
        "height": height,
        "duration_sec": duration,
    }


def sample_uniform_indices(num_frames_total: int, num_frames_sampled: int) -> list[int]:
    if num_frames_total <= 0:
        return [0] * num_frames_sampled

    if num_frames_total < num_frames_sampled:
        import numpy as np
        indices = np.linspace(0, max(num_frames_total - 1, 0), num_frames_sampled)
    else:
        import numpy as np
        indices = np.linspace(0, num_frames_total - 1, num_frames_sampled)

    return [int(round(x)) for x in indices]


def extract_and_save_frames(
    video_path: str | Path,
    output_dir: str | Path,
    num_frames: int,
    jpg_quality: int = 90,
) -> list[str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    meta = inspect_video_basic(video_path)
    indices = sample_uniform_indices(meta["frame_count"], num_frames)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    saved_paths = []

    for i, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        success, frame_bgr = cap.read()

        if not success or frame_bgr is None:
            h = meta["height"] if meta["height"] > 0 else 224
            w = meta["width"] if meta["width"] > 0 else 224
            frame_bgr = 255 * (0 * cv2.UMat(h, w, cv2.CV_8UC3).get())

        frame_path = output_dir / f"frame_{i:03d}.jpg"
        cv2.imwrite(
            str(frame_path),
            frame_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), jpg_quality],
        )
        saved_paths.append(str(frame_path))

    cap.release()
    return saved_paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", required=True, type=str)
    parser.add_argument("--output_csv", required=True, type=str)
    parser.add_argument("--frames_root", required=True, type=str)
    parser.add_argument("--num_frames", required=True, type=int)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    dataset = JsonlVideoDataset(
        jsonl_path=args.input_jsonl,
        verify_files=False,
        max_samples=args.max_samples,
    )

    rows = []
    frames_root = Path(args.frames_root)
    frames_root.mkdir(parents=True, exist_ok=True)

    for sample in tqdm(dataset.samples, desc="Extracting frames"):
        video_path = sample.video_path
        if not video_path:
            continue

        video_path = Path(video_path)
        if not video_path.exists():
            continue

        try:
            meta = inspect_video_basic(video_path)
            if meta["frame_count"] <= 0:
                continue

            sample_output_dir = frames_root / sample.id
            saved_paths = extract_and_save_frames(
                video_path=video_path,
                output_dir=sample_output_dir,
                num_frames=args.num_frames,
            )

            rows.append(
                {
                    "id": sample.id,
                    "dataset": sample.dataset,
                    "label": sample.label,
                    "video_path": str(video_path),
                    "frames_dir": str(sample_output_dir),
                    "num_frames_saved": len(saved_paths),
                    "frame_paths": "|".join(saved_paths),
                    "event": getattr(sample.metadata, "event", ""),
                    "fps": meta["fps"],
                    "frame_count": meta["frame_count"],
                    "duration_sec": meta["duration_sec"],
                    "width": meta["width"],
                    "height": meta["height"],
                }
            )
        except Exception as e:
            print(f"[WARN] Failed for {sample.id}: {e}")

    df = pd.DataFrame(rows)
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False)

    print(f"Saved frame cache CSV to: {args.output_csv}")
    print(f"Saved extracted frames under: {frames_root}")
    print(f"Total usable samples: {len(df)}")


if __name__ == "__main__":
    main()