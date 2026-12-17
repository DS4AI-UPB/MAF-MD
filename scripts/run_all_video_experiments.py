from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_CONFIGS = {
    "videomae": "configs/hf_video/videomae.yaml",
    "timesformer": "configs/hf_video/timesformer.yaml",
    "vivit": "configs/hf_video/vivit.yaml",
}


def run_command(cmd: list[str]) -> int:
    print("=" * 100)
    print("Running command:")
    print(" ".join(cmd))
    print("=" * 100)
    process = subprocess.run(cmd, cwd=PROJECT_ROOT)
    return process.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all video-only experiments.")
    parser.add_argument("--datasets", nargs="+", default=["fakett", "fvc"], choices=["fakett", "fvc"])
    parser.add_argument("--models", nargs="+", default=["videomae", "timesformer", "vivit"], choices=["videomae", "timesformer", "vivit"])
    parser.add_argument("--max_trials", type=int, default=None)
    parser.add_argument("--stop_on_error", action="store_true")
    args = parser.parse_args()

    failures = []

    for dataset_name in args.datasets:
        for model_name in args.models:
            cmd = [
                sys.executable,
                "scripts/run_hf_video_kfold_search.py",
                "--config",
                MODEL_CONFIGS[model_name],
                "--dataset",
                dataset_name,
            ]
            if args.max_trials is not None:
                cmd.extend(["--max_trials", str(args.max_trials)])

            return_code = run_command(cmd)
            if return_code != 0:
                failures.append((dataset_name, model_name, return_code))
                if args.stop_on_error:
                    break

        if args.stop_on_error and failures:
            break

    print("\n" + "=" * 100)
    print("RUN SUMMARY")
    print("=" * 100)
    if not failures:
        print("All experiments finished successfully.")
    else:
        for dataset_name, model_name, return_code in failures:
            print(f"- dataset={dataset_name}, model={model_name}, code={return_code}")


if __name__ == "__main__":
    main()