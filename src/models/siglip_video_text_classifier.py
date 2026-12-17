from __future__ import annotations

import torch
import torch.nn as nn
from transformers import SiglipModel
from transformers.modeling_outputs import SequenceClassifierOutput


class SiglipVideoTextClassifier(nn.Module):
    def __init__(
        self,
        model_name: str = "google/siglip-base-patch16-224",
        num_labels: int = 2,
        fusion_hidden_dim: int = 256,
        dropout: float = 0.1,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.siglip = SiglipModel.from_pretrained(model_name)

        text_hidden = self.siglip.config.text_config.hidden_size
        vision_hidden = self.siglip.config.vision_config.hidden_size

        if freeze_backbone:
            for p in self.siglip.parameters():
                p.requires_grad = False

        self.text_projection = nn.Sequential(
            nn.Linear(text_hidden, fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.video_projection = nn.Sequential(
            nn.Linear(vision_hidden, fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.Linear(fusion_hidden_dim * 2, fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, num_labels),
        )
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(
        self,
        input_ids,
        attention_mask=None,
        pixel_values=None,
        labels=None,
        **kwargs,
    ):
        if attention_mask is not None:
            text_outputs = self.siglip.text_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
    	    )
        else:
            text_outputs = self.siglip.text_model(
                input_ids=input_ids,
                return_dict=True,
            )
        text_features = text_outputs.pooler_output

        # pixel_values: [B, T, C, H, W]
        bsz, num_frames = pixel_values.shape[:2]
        flat_pixels = pixel_values.view(bsz * num_frames, *pixel_values.shape[2:])
        vision_outputs = self.siglip.vision_model(
            pixel_values=flat_pixels,
            return_dict=True,
        )
        frame_features = vision_outputs.pooler_output.view(bsz, num_frames, -1)
        video_features = frame_features.mean(dim=1)

        text_proj = self.text_projection(text_features)
        video_proj = self.video_projection(video_features)

        fused = torch.cat([text_proj, video_proj], dim=-1)
        logits = self.classifier(fused)

        loss = None
        if labels is not None:
            loss = self.loss_fn(logits, labels)

        return SequenceClassifierOutput(loss=loss, logits=logits)
