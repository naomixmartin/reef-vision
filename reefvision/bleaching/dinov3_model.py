
"""DINOv3 Small classifier with selectable CLS or center-token pooling."""

import math

from torch import nn
from transformers import DINOv3ViTConfig, DINOv3ViTModel

MODEL_ID = "facebook/dinov3-vits16-pretrain-lvd1689m"


class Dinov3Classifier(nn.Module):
    def __init__(self, num_classes=3, pretrained=True, pooling="cls"):
        super().__init__()

        if pooling not in ("cls", "center"):
            raise ValueError(f"Unsupported pooling: {pooling}")

        self.pooling = pooling
        self.backbone = (
            DINOv3ViTModel.from_pretrained(MODEL_ID)
            if pretrained
            else DINOv3ViTModel(DINOv3ViTConfig(num_register_tokens=4))
        )
        self.classifier = nn.Linear(self.backbone.config.hidden_size, num_classes)

    def forward(self, images):
        hidden = self.backbone(pixel_values=images).last_hidden_state

        if self.pooling == "cls":
            features = hidden[:, 0]
        else:
            # Skip the CLS token and all register tokens.
            start = 1 + self.backbone.config.num_register_tokens
            patches = hidden[:, start:]

            # Convert spatial patch sequence into a square token grid.
            grid_size = math.isqrt(patches.shape[1])
            if grid_size * grid_size != patches.shape[1] or grid_size % 2 != 0:
                raise ValueError("Expected an even square grid of spatial tokens.")

            batch_size, _, channels = patches.shape
            patches = patches.reshape(batch_size, grid_size, grid_size, channels)

            # For 224x224 input: average central 2x2 tokens of the 14x14 grid.
            mid = grid_size // 2
            features = patches[:, mid - 1:mid + 1, mid - 1:mid + 1].mean(dim=(1, 2))

        return self.classifier(features)
