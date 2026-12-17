from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForVideoClassification

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data.video_classification_dataset import read_video_frames_uniform


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


def save_frame_grid(frames, scores, out_path: Path):
    n = len(frames)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))
    axes = np.array(axes).reshape(-1)

    for i, ax in enumerate(axes):
        if i < n:
            ax.imshow(frames[i])
            ax.set_title(f"importance={scores[i]:.4f}")
            ax.axis("off")
        else:
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def occlude_frame(frame: np.ndarray) -> np.ndarray:
    return np.zeros_like(frame)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True, type=str)
    parser.add_argument("--video_path", required=True, type=str)
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--output_dir", required=True, type=str)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = AutoImageProcessor.from_pretrained(args.model_dir)
    model = AutoModelForVideoClassification.from_pretrained(args.model_dir).to(device)
    model.eval()

    frames = read_video_frames_uniform(args.video_path, args.num_frames)

    inputs = processor(frames, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits[0].detach().cpu().numpy()
    probs = softmax(logits)
    pred_class = int(np.argmax(probs))
    base_score = float(probs[pred_class])

    frame_importances = []
    for i in range(len(frames)):
        occluded = list(frames)
        occluded[i] = occlude_frame(occluded[i])

        occluded_inputs = processor(occluded, return_tensors="pt")
        occluded_inputs = {k: v.to(device) for k, v in occluded_inputs.items()}

        with torch.no_grad():
            occluded_logits = model(**occluded_inputs).logits[0].detach().cpu().numpy()
        occluded_probs = softmax(occluded_logits)

        importance = base_score - float(occluded_probs[pred_class])
        frame_importances.append(max(0.0, importance))

    frame_importances = np.array(frame_importances)
    if frame_importances.sum() > 0:
        frame_importances = frame_importances / frame_importances.sum()

    save_frame_grid(frames, frame_importances, output_dir / "temporal_occlusion_importance.png")

    plt.figure(figsize=(8, 4))
    plt.plot(range(len(frame_importances)), frame_importances, marker="o")
    plt.title("Temporal Occlusion Importance")
    plt.xlabel("Frame index")
    plt.ylabel("Normalized importance")
    plt.tight_layout()
    plt.savefig(output_dir / "temporal_importance_curve.png")
    plt.close()

    with (output_dir / "prediction.txt").open("w", encoding="utf-8") as f:
        f.write(f"predicted_class={pred_class}\n")
        f.write(f"predicted_score={base_score:.6f}\n")
        f.write("frame_importances=" + ",".join([f"{x:.6f}" for x in frame_importances]) + "\n")

    print(f"Saved explanations to: {output_dir}")


if __name__ == "__main__":
    main()