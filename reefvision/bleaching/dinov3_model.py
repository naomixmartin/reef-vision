
"""DINOv3 Small classifier for ReefVision coral bleaching."""

from torch import nn
from transformers import DINOv3ViTConfig, DINOv3ViTModel

MODEL_ID = "facebook/dinov3-vits16-pretrain-lvd1689m"


class Dinov3Classifier(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()

        if pretrained:
            self.backbone = DINOv3ViTModel.from_pretrained(MODEL_ID)
        else:
            # Matches the architecture of the released ViT-S/16 checkpoint.
            config = DINOv3ViTConfig(num_register_tokens=4)
            self.backbone = DINOv3ViTModel(config)

        self.classifier = nn.Linear(self.backbone.config.hidden_size, num_classes)

    def forward(self, images):
        outputs = self.backbone(pixel_values=images)
        cls_features = outputs.last_hidden_state[:, 0]
        return self.classifier(cls_features)
