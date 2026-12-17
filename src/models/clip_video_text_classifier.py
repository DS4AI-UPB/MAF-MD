from __future__ import annotations

import torch
import torch.nn as nn
from transformers import CLIPModel
from transformers.modeling_outputs import SequenceClassifierOutput


class ClipVideoTextClassifier(nn.Module):
    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        num_labels: int = 2,
        fusion_hidden_dim: int = 256,
        dropout: float = 0.1,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.clip = CLIPModel.from_pretrained(model_name)
        embed_dim = self.clip.config.projection_dim

        if freeze_backbone:
            for p in self.clip.parameters():
                p.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 2, fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, num_labels),
        )
        self.loss_fn = nn.CrossEntropyLoss()

    def state_dict(self, *args, **kwargs):
    	sd = super().state_dict(*args, **kwargs)
    	return {
        	k: (v.contiguous() if torch.is_tensor(v) else v)
        	for k, v in sd.items()
    	}

    def forward(
        self,
        input_ids,
        attention_mask,
        pixel_values,
        labels=None,
        **kwargs,
    ):
        text_outputs = self.clip.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )

        if hasattr(text_outputs, "pooler_output") and text_outputs.pooler_output is not None:
            text_features = text_outputs.pooler_output
        elif hasattr(text_outputs, "last_hidden_state") and text_outputs.last_hidden_state is not None:
            text_features = text_outputs.last_hidden_state[:, 0]
        else:
            raise ValueError("Could not extract text features from CLIP text outputs.")

        text_features = self.clip.text_projection(text_features)

        bsz, num_frames = pixel_values.shape[:2]
        flat_pixels = pixel_values.view(bsz * num_frames, *pixel_values.shape[2:])

        vision_outputs = self.clip.vision_model(
            pixel_values=flat_pixels,
            return_dict=True,
        )

        if hasattr(vision_outputs, "pooler_output") and vision_outputs.pooler_output is not None:
            frame_features = vision_outputs.pooler_output
        elif hasattr(vision_outputs, "last_hidden_state") and vision_outputs.last_hidden_state is not None:
            frame_features = vision_outputs.last_hidden_state[:, 0]
        else:
            raise ValueError("Could not extract visual features from CLIP vision outputs.")

        frame_features = self.clip.visual_projection(frame_features)
        frame_features = frame_features.view(bsz, num_frames, -1)
        video_features = frame_features.mean(dim=1)

        fused = torch.cat([text_features, video_features], dim=-1)
        logits = self.classifier(fused)

        loss = None
        if labels is not None:
            loss = self.loss_fn(logits, labels)

        return SequenceClassifierOutput(loss=loss, logits=logits)
