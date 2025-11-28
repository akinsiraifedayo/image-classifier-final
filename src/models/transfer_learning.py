"""Transfer Learning Models"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional, List


class TransferLearningModel(nn.Module):
    """
    Wrapper for transfer learning with pretrained models
    """

    def __init__(
        self,
        model_name: str,
        num_classes: int = 10,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        fine_tune_layers: Optional[int] = None
    ):
        super(TransferLearningModel, self).__init__()

        self.model_name = model_name
        self.num_classes = num_classes

        # Load pretrained model
        self.backbone = self._get_backbone(model_name, pretrained)

        # Freeze/unfreeze layers
        if freeze_backbone:
            self._freeze_backbone()

        if fine_tune_layers is not None:
            self._fine_tune_last_n_layers(fine_tune_layers)

        # Replace classifier
        self._replace_classifier()

    def _get_backbone(self, model_name: str, pretrained: bool):
        """Get pretrained backbone model"""
        model_name = model_name.lower()

        if model_name == "resnet18":
            return models.resnet18(pretrained=pretrained)
        elif model_name == "resnet34":
            return models.resnet34(pretrained=pretrained)
        elif model_name == "resnet50":
            return models.resnet50(pretrained=pretrained)
        elif model_name == "resnet101":
            return models.resnet101(pretrained=pretrained)
        elif model_name == "vgg16":
            return models.vgg16(pretrained=pretrained)
        elif model_name == "vgg19":
            return models.vgg19(pretrained=pretrained)
        elif model_name == "efficientnet_b0":
            return models.efficientnet_b0(pretrained=pretrained)
        elif model_name == "efficientnet_b1":
            return models.efficientnet_b1(pretrained=pretrained)
        elif model_name == "mobilenet_v2":
            return models.mobilenet_v2(pretrained=pretrained)
        elif model_name == "densenet121":
            return models.densenet121(pretrained=pretrained)
        else:
            raise ValueError(f"Unknown model: {model_name}")

    def _freeze_backbone(self):
        """Freeze all backbone parameters"""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def _fine_tune_last_n_layers(self, n: int):
        """Unfreeze last n layers for fine-tuning"""
        # First freeze all
        self._freeze_backbone()

        # Get all layers
        all_params = list(self.backbone.parameters())

        # Unfreeze last n layers
        for param in all_params[-n:]:
            param.requires_grad = True

    def _replace_classifier(self):
        """Replace final classification layer"""
        model_name = self.model_name.lower()

        if "resnet" in model_name:
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Linear(num_features, self.num_classes)

        elif "vgg" in model_name:
            num_features = self.backbone.classifier[6].in_features
            self.backbone.classifier[6] = nn.Linear(num_features, self.num_classes)

        elif "efficientnet" in model_name:
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier[1] = nn.Linear(num_features, self.num_classes)

        elif "mobilenet" in model_name:
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier[1] = nn.Linear(num_features, self.num_classes)

        elif "densenet" in model_name:
            num_features = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Linear(num_features, self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_trainable_params(self) -> int:
        """Count trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_total_params(self) -> int:
        """Count total parameters"""
        return sum(p.numel() for p in self.parameters())


def get_pretrained_model(
    model_name: str,
    num_classes: int = 10,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    fine_tune_layers: Optional[int] = None
) -> TransferLearningModel:
    """
    Factory function to create transfer learning model

    Args:
        model_name: Name of pretrained model
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        freeze_backbone: Whether to freeze backbone weights
        fine_tune_layers: Number of layers to fine-tune

    Returns:
        TransferLearningModel instance
    """
    return TransferLearningModel(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
        fine_tune_layers=fine_tune_layers
    )


class EnsembleModel(nn.Module):
    """
    Ensemble of multiple models for improved performance
    """

    def __init__(self, models: List[nn.Module], weights: Optional[List[float]] = None):
        super(EnsembleModel, self).__init__()

        self.models = nn.ModuleList(models)

        if weights is None:
            self.weights = [1.0 / len(models)] * len(models)
        else:
            assert len(weights) == len(models), "Number of weights must match number of models"
            # Normalize weights
            total = sum(weights)
            self.weights = [w / total for w in weights]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []

        for model in self.models:
            with torch.no_grad():
                output = model(x)
            outputs.append(output)

        # Weighted average
        ensemble_output = sum(w * out for w, out in zip(self.weights, outputs))

        return ensemble_output


def create_ensemble(
    model_names: List[str],
    num_classes: int = 10,
    weights: Optional[List[float]] = None
) -> EnsembleModel:
    """
    Create ensemble of pretrained models

    Args:
        model_names: List of model names
        num_classes: Number of output classes
        weights: Optional weights for each model

    Returns:
        EnsembleModel instance
    """
    models = [
        get_pretrained_model(name, num_classes, pretrained=True)
        for name in model_names
    ]

    return EnsembleModel(models, weights)


if __name__ == "__main__":
    # Test transfer learning models
    print("Testing ResNet50...")
    model = get_pretrained_model("resnet50", num_classes=10, pretrained=True)
    print(f"Total params: {model.get_total_params():,}")
    print(f"Trainable params: {model.get_trainable_params():,}")

    # Test forward pass
    x = torch.randn(2, 3, 32, 32)
    out = model(x)
    print(f"Output shape: {out.shape}")
