from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import AutoModel
from transformers.modeling_outputs import SequenceClassifierOutput

def guess_text_lora_targets(model_name: str) -> list[str]:
    name = model_name.lower()

    if "distilbert" in name:
        return ["q_lin", "k_lin", "v_lin", "out_lin"]

    if "deberta" in name:
        return ["query_proj", "key_proj", "value_proj", "dense"]

    if "roberta" in name or "bert" in name:
        return ["query", "key", "value", "dense"]

    return ["query", "key", "value", "dense"]


def guess_video_lora_targets(model_name: str) -> list[str]:
    name = model_name.lower()

    if "videomae" in name:
        return ["query", "key", "value", "dense"]

    if "timesformer" in name:
        return ["query", "key", "value", "output.dense"]

    if "vivit" in name:
        return ["query", "key", "value", "dense"]

    return ["query", "key", "value", "dense"]

def maybe_apply_lora(
    model: nn.Module,
    enabled: bool,
    r: int | None,
    alpha: int | None,
    dropout: float | None,
    target_modules: list[str] | None,
) -> nn.Module:
    if not enabled:
        return model

    peft_config = LoraConfig(
        r=r or 8,
        lora_alpha=alpha or 16,
        lora_dropout=dropout or 0.05,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(model, peft_config)

    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()

    return model


class TextVideoFusionModel(nn.Module):
    def __init__(
        self,
        text_model_name: str,
        video_model_name: str,
        num_labels: int = 2,
        text_proj_dim: int = 256,
        video_proj_dim: int = 256,
        fusion_hidden_dim: int = 256,
        dropout: float = 0.1,
        use_text_lora: bool = False,
        text_lora_r: int | None = None,
        text_lora_alpha: int | None = None,
        text_lora_dropout: float | None = None,
        text_target_modules: list[str] | None = None,
        use_video_lora: bool = False,
        video_lora_r: int | None = None,
        video_lora_alpha: int | None = None,
        video_lora_dropout: float | None = None,
        video_target_modules: list[str] | None = None,
    ) -> None:
        super().__init__()

        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        self.video_encoder = AutoModel.from_pretrained(video_model_name)

        self.text_encoder = maybe_apply_lora(
            self.text_encoder,
            enabled=use_text_lora,
            r=text_lora_r,
            alpha=text_lora_alpha,
            dropout=text_lora_dropout,
            target_modules=text_target_modules or guess_text_lora_targets(text_model_name),
        )
        self.video_encoder = maybe_apply_lora(
            self.video_encoder,
            enabled=use_video_lora,
            r=video_lora_r,
            alpha=video_lora_alpha,
            dropout=video_lora_dropout,
            target_modules=video_target_modules or guess_video_lora_targets(video_model_name),
        )

        text_hidden_size = getattr(self.text_encoder.config, "hidden_size")
        video_hidden_size = getattr(self.video_encoder.config, "hidden_size")

        self.text_projection = nn.Sequential(
            nn.Linear(text_hidden_size, text_proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.video_projection = nn.Sequential(
            nn.Linear(video_hidden_size, video_proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.classifier = nn.Sequential(
            nn.Linear(text_proj_dim + video_proj_dim, fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, num_labels),
        )
        self.loss_fn = nn.CrossEntropyLoss()

    def _pool_text(self, outputs: Any) -> torch.Tensor:
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            return outputs.pooler_output
        return outputs.last_hidden_state[:, 0, :]

    def _pool_video(self, outputs: Any) -> torch.Tensor:
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            return outputs.pooler_output
        return outputs.last_hidden_state[:, 0, :]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        labels: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> SequenceClassifierOutput:
        text_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            text_kwargs["token_type_ids"] = token_type_ids

        text_outputs = self.text_encoder(**text_kwargs)
        video_outputs = self.video_encoder(pixel_values=pixel_values)

        text_features = self._pool_text(text_outputs)
        video_features = self._pool_video(video_outputs)

        text_proj = self.text_projection(text_features)
        video_proj = self.video_projection(video_features)

        fused = torch.cat([text_proj, video_proj], dim=-1)
        logits = self.classifier(fused)

        loss = None
        if labels is not None:
            loss = self.loss_fn(logits, labels)

        return SequenceClassifierOutput(loss=loss, logits=logits)
