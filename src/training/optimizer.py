"""Optimizer and scheduler utilities"""

import torch
import torch.nn as nn
from torch.optim import Optimizer, Adam, AdamW, SGD
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    StepLR,
    ReduceLROnPlateau,
    OneCycleLR
)
from typing import Optional, Dict, Any


def get_optimizer(
    model: nn.Module,
    optimizer_name: str = "adam",
    learning_rate: float = 0.001,
    weight_decay: float = 0.0001,
    momentum: float = 0.9,
    **kwargs
) -> Optimizer:
    """
    Get optimizer by name

    Args:
        model: PyTorch model
        optimizer_name: Name of optimizer ('adam', 'adamw', 'sgd')
        learning_rate: Learning rate
        weight_decay: Weight decay (L2 regularization)
        momentum: Momentum for SGD
        **kwargs: Additional optimizer parameters

    Returns:
        PyTorch optimizer
    """
    optimizer_name = optimizer_name.lower()

    if optimizer_name == "adam":
        optimizer = Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            **kwargs
        )

    elif optimizer_name == "adamw":
        optimizer = AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            **kwargs
        )

    elif optimizer_name == "sgd":
        optimizer = SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=momentum,
            weight_decay=weight_decay,
            **kwargs
        )

    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    return optimizer


def get_scheduler(
    optimizer: Optimizer,
    scheduler_name: str = "cosine",
    epochs: int = 100,
    steps_per_epoch: Optional[int] = None,
    **kwargs
) -> Optional[Any]:
    """
    Get learning rate scheduler

    Args:
        optimizer: PyTorch optimizer
        scheduler_name: Name of scheduler ('cosine', 'step', 'plateau', 'onecycle')
        epochs: Total number of epochs
        steps_per_epoch: Steps per epoch (for OneCycleLR)
        **kwargs: Additional scheduler parameters

    Returns:
        Learning rate scheduler
    """
    scheduler_name = scheduler_name.lower()

    if scheduler_name == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            **kwargs
        )

    elif scheduler_name == "step":
        step_size = kwargs.get('step_size', 30)
        gamma = kwargs.get('gamma', 0.1)
        scheduler = StepLR(
            optimizer,
            step_size=step_size,
            gamma=gamma
        )

    elif scheduler_name == "plateau":
        patience = kwargs.get('patience', 7)
        factor = kwargs.get('factor', 0.5)
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            patience=patience,
            factor=factor,
            verbose=True
        )

    elif scheduler_name == "onecycle":
        if steps_per_epoch is None:
            raise ValueError("steps_per_epoch required for OneCycleLR")

        max_lr = optimizer.param_groups[0]['lr']
        scheduler = OneCycleLR(
            optimizer,
            max_lr=max_lr,
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            **kwargs
        )

    elif scheduler_name == "none":
        scheduler = None

    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")

    return scheduler


class WarmupScheduler:
    """
    Learning rate warmup scheduler
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_epochs: int,
        base_scheduler: Optional[Any] = None
    ):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.base_scheduler = base_scheduler
        self.base_lr = optimizer.param_groups[0]['lr']
        self.current_epoch = 0

    def step(self, epoch: Optional[int] = None):
        if epoch is None:
            epoch = self.current_epoch + 1
        self.current_epoch = epoch

        if epoch < self.warmup_epochs:
            # Linear warmup
            lr = self.base_lr * (epoch + 1) / self.warmup_epochs
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
        else:
            # Use base scheduler
            if self.base_scheduler:
                self.base_scheduler.step()

    def state_dict(self):
        state = {
            'warmup_epochs': self.warmup_epochs,
            'base_lr': self.base_lr,
            'current_epoch': self.current_epoch
        }
        if self.base_scheduler:
            state['base_scheduler'] = self.base_scheduler.state_dict()
        return state

    def load_state_dict(self, state_dict):
        self.warmup_epochs = state_dict['warmup_epochs']
        self.base_lr = state_dict['base_lr']
        self.current_epoch = state_dict['current_epoch']
        if self.base_scheduler and 'base_scheduler' in state_dict:
            self.base_scheduler.load_state_dict(state_dict['base_scheduler'])
