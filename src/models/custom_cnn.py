"""Custom CNN Architecture with Attention Mechanisms"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List


class AttentionModule(nn.Module):
    """
    Channel and Spatial Attention Module
    Inspired by CBAM (Convolutional Block Attention Module)
    """

    def __init__(self, channels: int, reduction: int = 16):
        super(AttentionModule, self).__init__()

        # Channel Attention
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )

        # Spatial Attention
        self.conv_spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Channel Attention
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        channel_att = self.sigmoid(avg_out + max_out)
        x = x * channel_att

        # Spatial Attention
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_att = torch.cat([avg_out, max_out], dim=1)
        spatial_att = self.sigmoid(self.conv_spatial(spatial_att))
        x = x * spatial_att

        return x


class ResidualBlock(nn.Module):
    """
    Residual Block with optional attention mechanism
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        use_attention: bool = True,
        dropout: float = 0.0
    ):
        super(ResidualBlock, self).__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None

        # Shortcut connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

        # Attention mechanism
        self.attention = AttentionModule(out_channels) if use_attention else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out, inplace=True)

        if self.dropout:
            out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.attention:
            out = self.attention(out)

        out += identity
        out = F.relu(out, inplace=True)

        return out


class CustomAttentionCNN(nn.Module):
    """
    Custom CNN with Attention Mechanisms and Skip Connections

    This architecture incorporates:
    - Residual connections for better gradient flow
    - Channel and spatial attention for feature refinement
    - Progressive feature extraction
    - Dropout for regularization
    """

    def __init__(
        self,
        num_classes: int = 10,
        input_channels: int = 3,
        base_filters: int = 64,
        num_blocks: List[int] = [2, 2, 2, 2],
        use_attention: bool = True,
        dropout: float = 0.3
    ):
        super(CustomAttentionCNN, self).__init__()

        self.in_channels = base_filters

        # Initial convolution
        self.conv1 = nn.Conv2d(
            input_channels, base_filters,
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(base_filters)

        # Residual blocks
        self.layer1 = self._make_layer(
            base_filters, num_blocks[0], stride=1,
            use_attention=use_attention, dropout=dropout
        )
        self.layer2 = self._make_layer(
            base_filters * 2, num_blocks[1], stride=2,
            use_attention=use_attention, dropout=dropout
        )
        self.layer3 = self._make_layer(
            base_filters * 4, num_blocks[2], stride=2,
            use_attention=use_attention, dropout=dropout
        )
        self.layer4 = self._make_layer(
            base_filters * 8, num_blocks[3], stride=2,
            use_attention=use_attention, dropout=dropout
        )

        # Global pooling and classifier
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(base_filters * 8, num_classes)

        # Initialize weights
        self._initialize_weights()

    def _make_layer(
        self,
        out_channels: int,
        num_blocks: int,
        stride: int,
        use_attention: bool,
        dropout: float
    ) -> nn.Sequential:
        layers = []

        # First block with potential downsampling
        layers.append(
            ResidualBlock(
                self.in_channels, out_channels, stride,
                use_attention, dropout
            )
        )
        self.in_channels = out_channels

        # Remaining blocks
        for _ in range(1, num_blocks):
            layers.append(
                ResidualBlock(
                    out_channels, out_channels, 1,
                    use_attention, dropout
                )
            )

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        """Initialize model weights using Kaiming initialization"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Initial convolution
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x, inplace=True)

        # Residual blocks
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # Global pooling and classification
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)

        return x

    def get_feature_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Extract feature maps from each layer for visualization

        Args:
            x: Input tensor

        Returns:
            List of feature maps from each layer
        """
        features = []

        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x, inplace=True)
        features.append(x)

        x = self.layer1(x)
        features.append(x)

        x = self.layer2(x)
        features.append(x)

        x = self.layer3(x)
        features.append(x)

        x = self.layer4(x)
        features.append(x)

        return features


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model: nn.Module, input_size: tuple = (3, 32, 32)) -> dict:
    """
    Generate model summary

    Args:
        model: PyTorch model
        input_size: Input tensor size (C, H, W)

    Returns:
        Dictionary with model statistics
    """
    total_params = count_parameters(model)
    total_size_mb = total_params * 4 / (1024 ** 2)  # Assuming float32

    # Test forward pass
    device = next(model.parameters()).device
    dummy_input = torch.randn(1, *input_size).to(device)

    try:
        with torch.no_grad():
            output = model(dummy_input)
        output_shape = output.shape
    except Exception as e:
        output_shape = f"Error: {str(e)}"

    return {
        "total_parameters": total_params,
        "model_size_mb": total_size_mb,
        "input_shape": input_size,
        "output_shape": output_shape
    }


class CustomCNNNoAttention(CustomAttentionCNN):
    """
    Ablation study variant: Same architecture but WITHOUT attention
    This proves the contribution of attention mechanisms
    """

    def __init__(
        self,
        num_classes: int = 10,
        input_channels: int = 3,
        base_filters: int = 64,
        num_blocks: List[int] = [2, 2, 2, 2],
        dropout: float = 0.3
    ):
        # Initialize parent with use_attention=False
        super().__init__(
            num_classes=num_classes,
            input_channels=input_channels,
            base_filters=base_filters,
            num_blocks=num_blocks,
            use_attention=False,  # KEY DIFFERENCE!
            dropout=dropout
        )


if __name__ == "__main__":
    # Test the model
    print("="*60)
    print("CustomAttentionCNN (WITH Attention)")
    print("="*60)
    model = CustomAttentionCNN(num_classes=10, input_channels=3)
    print(model)
    print("\nModel Summary:")
    summary = model_summary(model)
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\n" + "="*60)
    print("CustomCNNNoAttention (WITHOUT Attention - Ablation)")
    print("="*60)
    model_no_att = CustomCNNNoAttention(num_classes=10, input_channels=3)
    print(model_no_att)
    print("\nModel Summary:")
    summary_no_att = model_summary(model_no_att)
    for key, value in summary_no_att.items():
        print(f"{key}: {value}")
