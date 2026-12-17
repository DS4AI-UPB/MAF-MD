from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True, type=str)
    parser.add_argument("--output_csv", required=True, type=str)
    parser.add_argument("--new_root", required=True, type=str)
    args = parser.parse_args()

    input_csv = Path(args.input_csv)
    output_csv = Path(args.output_csv)
    new_root = Path(args.new_root)

    df = pd.read_csv(input_csv)
    new_rows = []

    for _, row in df.iterrows():
        sample_id = str(row["id"])
        frames_dir = new_root / sample_id

        frame_files = sorted(frames_dir.glob("frame_*.jpg"))
        if not frame_files:
            print(f"[WARN] No frames found for sample_id={sample_id} in {frames_dir}")
            continue

        row = row.copy()
        row["frames_dir"] = frames_dir.as_posix()
        row["frame_paths"] = "|".join(p.as_posix() for p in frame_files)
        new_rows.append(row)

    out_df = pd.DataFrame(new_rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)

    print(f"Saved fixed CSV to: {output_csv}")
    print(f"Total valid rows: {len(out_df)}")


if __name__ == "__main__":
    main()
