from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from tqdm import tqdm
from transformers import AutoProcessor, AutoTokenizer, BitsAndBytesConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data.dataset import JsonlVideoDataset
from src.utils.config import load_yaml_config


def extract_text_from_sample(sample: Any) -> str:
    candidates = []
    for attr in ["text", "description", "title", "caption", "content"]:
        if hasattr(sample, attr):
            value = getattr(sample, attr)
            if value:
                candidates.append(str(value))
    metadata = getattr(sample, "metadata", None)
    if metadata is not None:
        for attr in ["text", "description", "title", "caption", "content"]:
            if hasattr(metadata, attr):
                value = getattr(metadata, attr)
                if value:
                    candidates.append(str(value))
        if isinstance(metadata, dict):
            for key in ["text", "description", "title", "caption", "content"]:
                value = metadata.get(key)
                if value:
                    candidates.append(str(value))
    for value in candidates:
        clean = str(value).strip()
        if clean:
            return clean
    return ""


def load_eval_records(dataset_jsonl: str | Path, frame_cache_csv: str | Path, min_text_len: int = 3) -> pd.DataFrame:
    dataset = JsonlVideoDataset(jsonl_path=dataset_jsonl, verify_files=False, max_samples=None)

    text_rows = []
    for sample in dataset.samples:
        text = extract_text_from_sample(sample)
        if not text or len(text.strip()) < min_text_len:
            continue
        text_rows.append(
            {
                "id": str(sample.id),
                "dataset": sample.dataset,
                "label": int(sample.label),
                "text": text.strip(),
            }
        )

    text_df = pd.DataFrame(text_rows)
    frame_df = pd.read_csv(frame_cache_csv)
    frame_df["id"] = frame_df["id"].astype(str)

    merged = text_df.merge(
        frame_df,
        on=["id", "dataset", "label"],
        how="inner",
    )
    merged = merged.reset_index(drop=True)
    return merged


def build_prompt(post_text: str) -> str:
    return (
        "You are a binary misinformation classifier for social media videos.\n"
        "You receive the video and the associated post text.\n"
        "Task: decide whether the post should be labeled as REAL or FAKE.\n"
        "Output exactly one word: REAL or FAKE.\n\n"
        f"Associated text: {post_text}"
    )


def parse_label(text: str):
    text = text.strip().upper()
    if "FAKE" in text:
        return 1
    if "REAL" in text:
        return 0
    return None


def load_frames(frame_paths: str, max_frames: int):
    frames = [p for p in str(frame_paths).split("|") if p][:max_frames]
    images = []
    for p in frames:
        img = Image.open(p).convert("RGB")
        images.append(img)
    return images


def get_quant_config(use_4bit: bool):
    if not use_4bit:
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
    )


def load_model_and_processor(model_key: str, model_name: str, use_4bit: bool = False):
    quant_config = get_quant_config(use_4bit)

    if model_key == "video_llava":
        from transformers import VideoLlavaForConditionalGeneration, VideoLlavaProcessor
        model = VideoLlavaForConditionalGeneration.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            quantization_config=quant_config,
        )
        processor = VideoLlavaProcessor.from_pretrained(model_name)
        return model, processor

    if model_key == "llava_next_video":
        from transformers import LlavaNextVideoForConditionalGeneration, LlavaNextVideoProcessor
        model = LlavaNextVideoForConditionalGeneration.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            quantization_config=quant_config,
        )
        processor = LlavaNextVideoProcessor.from_pretrained(model_name)
        return model, processor

    if model_key == "llava_onevision":
        from transformers import LlavaOnevisionForConditionalGeneration
        model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            quantization_config=quant_config,
        )
        processor = AutoProcessor.from_pretrained(model_name)
        return model, processor

    if model_key == "qwen2_vl":
        from transformers import Qwen2VLForConditionalGeneration
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            quantization_config=quant_config,
        )
        processor = AutoProcessor.from_pretrained(model_name)
        return model, processor

    raise ValueError(f"Unsupported model_key: {model_key}")

def generate_response(model_key: str, model, processor, frames, prompt: str, num_frames: int, max_new_tokens: int):
    if model_key == "video_llava":
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "video"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        try:
            formatted_prompt = processor.apply_chat_template(
                conversation,
                add_generation_prompt=True,
            )
            video_np = np.stack([np.array(img) for img in frames], axis=0)
            inputs = processor(
                text=formatted_prompt,
                videos=video_np,
                return_tensors="pt",
            ).to(model.device)
        except Exception:
            video_np = np.stack([np.array(img) for img in frames], axis=0)
            inputs = processor(
                text=f"<video>\n{prompt}",
                videos=video_np,
                return_tensors="pt",
            ).to(model.device)

        out = model.generate(**inputs, max_new_tokens=max_new_tokens)
        return processor.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)[0]

    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "video", "images": frames},
            ],
        }
    ]

    try:
        inputs = processor.apply_chat_template(
            conversation,
            num_frames=num_frames,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
    except Exception:
        inputs = processor(
            text=[prompt],
            videos=[frames],
            padding=True,
            return_tensors="pt",
        ).to(model.device)

    out = model.generate(**inputs, max_new_tokens=max_new_tokens)
    return processor.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)[0]

def compute_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def main():
    parser = argparse.ArgumentParser(description="Prompt-based benchmark for multimodal VLMs")
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--dataset", required=True, choices=["fakett", "fvc"])
    parser.add_argument("--model_key", required=True, choices=["video_llava", "llava_next_video", "llava_onevision", "qwen2_vl"])
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    model_cfg = config["models"][args.model_key]
    data_cfg = config["datasets"][args.dataset]

    df = load_eval_records(
        dataset_jsonl=data_cfg["dataset_jsonl"],
        frame_cache_csv=data_cfg["frame_cache_csv"],
        min_text_len=config["data"].get("min_text_len", 3),
    )
    if args.limit is not None:
        df = df.head(args.limit).reset_index(drop=True)

    model, processor = load_model_and_processor(
        model_key=args.model_key,
        model_name=model_cfg["model_name"],
        use_4bit=model_cfg.get("use_4bit", False),
    )

    output_dir = Path("outputs") / config["experiment"]["task"] / args.model_key / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    y_true, y_pred = [], []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Evaluating {args.model_key}"):
        prompt = build_prompt(str(row["text"]))
        frames = load_frames(row["frame_paths"], max_frames=model_cfg["num_frames"])
        generated = generate_response(
            model_key=args.model_key,
            model=model,
            processor=processor,
            frames=frames,
            prompt=prompt,
            num_frames=model_cfg["num_frames"],
            max_new_tokens=model_cfg.get("max_new_tokens", 8),
        )
        pred = parse_label(generated)

        rows.append({
            "id": row["id"],
            "dataset": row["dataset"],
            "text": row["text"],
            "y_true": int(row["label"]),
            "generated_text": generated,
            "y_pred": pred if pred is not None else -1,
        })

        if pred is not None:
            y_true.append(int(row["label"]))
            y_pred.append(pred)

    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(output_dir / "predictions.csv", index=False)

    valid_df = pred_df[pred_df["y_pred"] >= 0].copy()
    valid_df["correct"] = valid_df["y_true"] == valid_df["y_pred"]
    valid_df.to_csv(output_dir / "valid_predictions.csv", index=False)
    valid_df[~valid_df["correct"]].to_csv(output_dir / "misclassified_examples.csv", index=False)

    metrics = compute_metrics(y_true, y_pred) if y_true else {
        "accuracy": 0.0,
        "precision_macro": 0.0,
        "recall_macro": 0.0,
        "f1_macro": 0.0,
        "f1_weighted": 0.0,
    }

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if y_true:
        report = classification_report(y_true, y_pred, zero_division=0, output_dict=True)
        with (output_dir / "classification_report.json").open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    print(metrics)
    print(f"Saved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
