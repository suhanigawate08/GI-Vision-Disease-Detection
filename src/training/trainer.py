"""Regularized classifier API used by inference and training."""

import torch
from torch import nn
from timm import create_model


class EndoscopyClassifier(nn.Module):
    def __init__(self, num_classes=9, model_name="efficientnetv2_rw_s", pretrained=False, **kwargs):
        super().__init__()
        arch = model_name
        if arch in ["efficientnet", "efficientnetv2"]:
            arch = "efficientnetv2_rw_s"
        elif arch == "mobilenet":
            arch = "mobilenetv3_large_100"
        elif arch == "vit":
            arch = "vit_tiny_patch16_224"
        elif arch == "cnn":
            arch = "resnet18"

        self.backbone = create_model(
            arch,
            pretrained=pretrained,
            num_classes=num_classes,
        )

    def freeze_backbone(self):
        for name, param in self.named_parameters():
            if name.startswith("backbone.") and not any(name.endswith(s) for s in ["classifier.weight", "classifier.bias", "fc.weight", "fc.bias", "head.weight", "head.bias"]):
                param.requires_grad = False

    def unfreeze_backbone(self):
        for param in self.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.backbone(x)


class EndoscopyMLP(nn.Module):
    def __init__(self, num_classes=9, image_size=224, dropout=0.35, **kwargs):
        super().__init__()
        in_dim = 3 * image_size * image_size
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def get_model(model_name="efficientnet", num_classes=9, pretrained=False):
    model_name_lower = str(model_name).lower()
    if model_name_lower == "mlp":
        return EndoscopyMLP(num_classes=num_classes)
    elif model_name_lower == "ensemble":
        from src.models.ensemble import EnsembleModel
        m1 = EndoscopyClassifier(num_classes=num_classes, model_name="mobilenet", pretrained=pretrained)
        m2 = EndoscopyClassifier(num_classes=num_classes, model_name="efficientnet", pretrained=pretrained)
        m3 = EndoscopyClassifier(num_classes=num_classes, model_name="vit", pretrained=pretrained)
        return EnsembleModel([m1, m2, m3], weights=[0.2, 0.4, 0.4])
    else:
        return EndoscopyClassifier(num_classes=num_classes, model_name=model_name_lower, pretrained=pretrained)