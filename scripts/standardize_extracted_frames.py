from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm


def standardize_image(
    input_path: str | Path,
    output_path: str | Path,
    size: int = 128,
    jpg_quality: int = 95,
) -> None:
    img_bgr = cv2.imread(str(input_path))
    if img_bgr is None:
        raise ValueError(f"Could not read image: {input_path}")

    resized = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ok = cv2.imwrite(
        str(output_path),
        resized,
        [int(cv2.IMWRITE_JPEG_QUALITY), jpg_quality],
    )
    if not ok:
        raise ValueError(f"Could not write image: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True, type=str)
    parser.add_argument("--output_csv", required=True, type=str)
    parser.add_argument("--output_frames_root", required=True, type=str)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--jpg_quality", type=int, default=95)
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    output_frames_root = Path(args.output_frames_root)
    output_frames_root.mkdir(parents=True, exist_ok=True)

    rows = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Standardizing frames"):
        sample_id = row["id"]
        frame_paths = str(row["frame_paths"]).split("|")

        sample_output_dir = output_frames_root / str(sample_id)
        sample_output_dir.mkdir(parents=True, exist_ok=True)

        new_frame_paths = []
        for i, frame_path in enumerate(frame_paths):
            output_path = sample_output_dir / f"frame_{i:03d}.jpg"
            standardize_image(
                input_path=frame_path,
                output_path=output_path,
                size=args.size,
                jpg_quality=args.jpg_quality,
            )
            new_frame_paths.append(str(output_path))

        new_row = row.to_dict()
        new_row["frames_dir"] = str(sample_output_dir)
        new_row["frame_paths"] = "|".join(new_frame_paths)
        new_row["frame_size"] = args.size
        rows.append(new_row)

    out_df = pd.DataFrame(rows)
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output_csv, index=False)

    print(f"Saved standardized CSV to: {args.output_csv}")
    print(f"Saved standardized frames to: {output_frames_root}")


if __name__ == "__main__":
    main()