"""Model factory for creating different architectures"""

import torch.nn as nn
from typing import Dict, Any
from .custom_cnn import CustomAttentionCNN, CustomCNNNoAttention
from .transfer_learning import get_pretrained_model, create_ensemble


def create_model(
    model_type: str,
    model_config: Dict[str, Any],
    num_classes: int,
    input_channels: int = 3
) -> nn.Module:
    """
    Factory function to create models based on configuration

    Args:
        model_type: Type of model ('custom', 'transfer', 'ensemble')
        model_config: Model configuration dictionary
        num_classes: Number of output classes
        input_channels: Number of input channels

    Returns:
        PyTorch model
    """
    model_type = model_type.lower()

    if model_type == "custom" or model_type == "custom_cnn":
        model = CustomAttentionCNN(
            num_classes=num_classes,
            input_channels=input_channels,
            base_filters=model_config.get("base_filters", 64),
            num_blocks=model_config.get("num_blocks", [2, 2, 2, 2]),
            use_attention=model_config.get("use_attention", True),
            dropout=model_config.get("dropout", 0.3)
        )

    elif model_type == "custom_no_attention" or model_type == "ablation":
        # Ablation study: same architecture without attention
        model = CustomCNNNoAttention(
            num_classes=num_classes,
            input_channels=input_channels,
            base_filters=model_config.get("base_filters", 64),
            num_blocks=model_config.get("num_blocks", [2, 2, 2, 2]),
            dropout=model_config.get("dropout", 0.3)
        )

    elif model_type == "transfer" or model_type == "transfer_learning":
        model_name = model_config.get("model_name", "resnet50")
        model = get_pretrained_model(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=model_config.get("pretrained", True),
            freeze_backbone=model_config.get("freeze_backbone", False),
            fine_tune_layers=model_config.get("fine_tune_layers", None)
        )

    elif model_type == "ensemble":
        model_names = model_config.get("model_names", ["resnet50", "efficientnet_b0"])
        weights = model_config.get("weights", None)
        model = create_ensemble(
            model_names=model_names,
            num_classes=num_classes,
            weights=weights
        )

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return model


def get_model_info(model: nn.Module) -> Dict[str, Any]:
    """
    Get model information

    Args:
        model: PyTorch model

    Returns:
        Dictionary with model info
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "model_size_mb": total_params * 4 / (1024 ** 2),
        "architecture": model.__class__.__name__
    }
