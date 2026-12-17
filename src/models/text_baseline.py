from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def combine_text_fields(sample, text_fields: list[str]) -> str:
    parts = []

    for field in text_fields:
        value = getattr(sample, field, "")
        if value is None:
            value = ""

        value = str(value).strip()
        if value:
            parts.append(value)

    return " ".join(parts).strip()


@dataclass
class TextBaselineConfig:
    max_features: int = 20000
    ngram_min: int = 1
    ngram_max: int = 2
    lowercase: bool = True
    class_weight: str | None = "balanced"
    max_iter: int = 1000


def build_text_baseline_pipeline(cfg: TextBaselineConfig) -> Pipeline:
    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=cfg.max_features,
                    ngram_range=(cfg.ngram_min, cfg.ngram_max),
                    lowercase=cfg.lowercase,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=cfg.max_iter,
                    class_weight=cfg.class_weight,
                    random_state=42,
                ),
            ),
        ]
    )
    return pipeline


def extract_texts_and_labels(
    dataset_samples: Iterable,
    text_fields: list[str],
    min_text_len: int = 1,
):
    texts = []
    labels = []
    sample_ids = []

    for sample in dataset_samples:
        text = combine_text_fields(sample, text_fields=text_fields)

        if len(text.strip()) < min_text_len:
            continue

        texts.append(text)
        labels.append(sample.label)
        sample_ids.append(sample.id)

    return texts, labels, sample_ids