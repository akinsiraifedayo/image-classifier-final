"""
Advanced data augmentation techniques for training
Includes MixUp and CutMix implementations
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Tuple


def apply_mixup(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Apply MixUp augmentation to a batch

    MixUp: Beyond Empirical Risk Minimization (Zhang et al., 2018)
    https://arxiv.org/abs/1710.09412

    Args:
        x: Input batch of images [B, C, H, W]
        y: Target labels [B]
        alpha: Beta distribution parameter (default: 1.0)

    Returns:
        Tuple of (mixed_x, y_a, y_b, lam):
            mixed_x: Mixed images
            y_a: First set of labels
            y_b: Second set of labels
            lam: Mixing coefficient
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]

    return mixed_x, y_a, y_b, lam


def apply_cutmix(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Apply CutMix augmentation to a batch

    CutMix: Regularization Strategy to Train Strong Classifiers (Yun et al., 2019)
    https://arxiv.org/abs/1905.04899

    Args:
        x: Input batch of images [B, C, H, W]
        y: Target labels [B]
        alpha: Beta distribution parameter (default: 1.0)

    Returns:
        Tuple of (mixed_x, y_a, y_b, lam):
            mixed_x: Mixed images with cut-and-paste
            y_a: First set of labels
            y_b: Second set of labels
            lam: Mixing coefficient (based on box area)
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    y_a, y_b = y, y[index]

    # Get bounding box
    bbx1, bby1, bbx2, bby2 = _rand_bbox(x.size(), lam)

    # Apply CutMix
    x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]

    # Adjust lambda to match pixel ratio
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size(-1) * x.size(-2)))

    return x, y_a, y_b, lam


def _rand_bbox(size: torch.Size, lam: float) -> Tuple[int, int, int, int]:
    """
    Generate random bounding box for CutMix

    Args:
        size: Image size (B, C, H, W)
        lam: Lambda parameter

    Returns:
        Tuple of (x1, y1, x2, y2) coordinates
    """
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    # Uniform sampling
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2


def apply_random_augmentation(x: torch.Tensor, y: torch.Tensor,
                              mixup_prob: float = 0.5,
                              cutmix_prob: float = 0.5,
                              alpha: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Randomly apply either MixUp or CutMix augmentation

    Args:
        x: Input batch of images
        y: Target labels
        mixup_prob: Probability of applying MixUp
        cutmix_prob: Probability of applying CutMix (when not applying MixUp)
        alpha: Beta distribution parameter

    Returns:
        Tuple of (mixed_x, y_a, y_b, lam)
    """
    rand = np.random.random()

    if rand < mixup_prob:
        return apply_mixup(x, y, alpha)
    elif rand < mixup_prob + cutmix_prob:
        return apply_cutmix(x, y, alpha)
    else:
        # No augmentation
        return x, y, y, 1.0
