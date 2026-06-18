import torch
from torch import nn
from torchvision import models
from torchvision.models import ResNet18_Weights


def create_model(num_classes: int = 2, freeze_backbone: bool = True) -> nn.Module:
    """
    Creates a ResNet18 model for bird/drone classification.

    Args:
        num_classes: Number of output classes.
        freeze_backbone: If True, freezes all pretrained layers except the final classifier.

    Returns:
        A PyTorch model.
    """

    weights = ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)

    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False

    input_features = model.fc.in_features

    model.fc = nn.Linear(
        in_features=input_features,
        out_features=num_classes,
    )

    return model