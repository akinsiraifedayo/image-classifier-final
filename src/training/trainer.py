"""Training loop implementation"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Optional, Callable, Any
from tqdm import tqdm
import time
from pathlib import Path
import numpy as np

from ..data.augmentation import apply_mixup, apply_cutmix
from .losses import mixup_criterion


class Trainer:
    """
    Advanced trainer with support for:
    - Mixed precision training
    - Gradient clipping
    - MixUp/CutMix augmentation
    - Learning rate scheduling
    - Early stopping
    - Checkpointing
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        scheduler: Optional[Any] = None,
        config: Optional[Dict] = None,
        logger: Optional[Any] = None
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.scheduler = scheduler
        self.config = config or {}
        self.logger = logger

        # Training parameters
        self.epochs = self.config.get('epochs', 100)
        self.gradient_clip = self.config.get('gradient_clip', None)
        self.mixed_precision = self.config.get('mixed_precision', False)
        self.gradient_accumulation_steps = self.config.get('gradient_accumulation_steps', 1)

        # Augmentation
        self.use_mixup = self.config.get('use_mixup', False)
        self.mixup_alpha = self.config.get('mixup_alpha', 0.2)
        self.use_cutmix = self.config.get('use_cutmix', False)
        self.cutmix_alpha = self.config.get('cutmix_alpha', 1.0)
        self.aug_prob = self.config.get('aug_prob', 0.5)

        # Early stopping
        self.early_stopping_patience = self.config.get('early_stopping_patience', 15)
        self.best_val_loss = float('inf')
        self.patience_counter = 0

        # Mixed precision scaler (updated for PyTorch 2.0+)
        if self.mixed_precision:
            try:
                # PyTorch 2.0+ API
                self.scaler = torch.amp.GradScaler('cuda')
            except (TypeError, AttributeError):
                # Fallback for older PyTorch versions
                self.scaler = torch.cuda.amp.GradScaler()
        else:
            self.scaler = None

        # History
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rate': []
        }

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc='Training')

        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            # Apply MixUp or CutMix
            use_aug = np.random.rand() < self.aug_prob
            if use_aug and self.use_mixup and np.random.rand() < 0.5:
                inputs, targets_a, targets_b, lam = apply_mixup(
                    inputs, targets, self.mixup_alpha
                )
                aug_type = 'mixup'
            elif use_aug and self.use_cutmix:
                inputs, targets_a, targets_b, lam = apply_cutmix(
                    inputs, targets, self.cutmix_alpha
                )
                aug_type = 'cutmix'
            else:
                targets_a, targets_b, lam = targets, targets, 1.0
                aug_type = None

            # Forward pass with mixed precision
            if self.mixed_precision:
                try:
                    # PyTorch 2.0+ API
                    with torch.amp.autocast('cuda'):
                        outputs = self.model(inputs)
                        if aug_type:
                            loss = mixup_criterion(
                                self.criterion, outputs, targets_a, targets_b, lam
                            )
                        else:
                            loss = self.criterion(outputs, targets)
                except (TypeError, AttributeError):
                    # Fallback for older PyTorch versions
                    with torch.cuda.amp.autocast():
                        outputs = self.model(inputs)
                        if aug_type:
                            loss = mixup_criterion(
                                self.criterion, outputs, targets_a, targets_b, lam
                            )
                        else:
                            loss = self.criterion(outputs, targets)
            else:
                outputs = self.model(inputs)
                if aug_type:
                    loss = mixup_criterion(
                        self.criterion, outputs, targets_a, targets_b, lam
                    )
                else:
                    loss = self.criterion(outputs, targets)

            # Scale loss for gradient accumulation
            loss = loss / self.gradient_accumulation_steps

            # Backward pass
            if self.mixed_precision:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # Gradient accumulation: only update weights every N steps
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                if self.mixed_precision:
                    # Gradient clipping
                    if self.gradient_clip:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.gradient_clip
                        )

                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    # Gradient clipping
                    if self.gradient_clip:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.gradient_clip
                        )

                    self.optimizer.step()

                # Zero gradients after update
                self.optimizer.zero_grad()

            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{running_loss / (batch_idx + 1):.4f}',
                'acc': f'{100. * correct / total:.2f}%'
            })

            # Clear MPS cache periodically to prevent OOM on Mac
            if (batch_idx + 1) % 100 == 0 and self.device.type == 'mps':
                torch.mps.empty_cache()

        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total

        return {'loss': epoch_loss, 'accuracy': epoch_acc}

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate the model"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.val_loader, desc='Validation')

        for inputs, targets in pbar:
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            pbar.set_postfix({
                'loss': f'{running_loss / (len(pbar)):.4f}',
                'acc': f'{100. * correct / total:.2f}%'
            })

        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total

        return {'loss': epoch_loss, 'accuracy': epoch_acc}

    def train(self, save_dir: str = 'checkpoints', resume: bool = True) -> Dict[str, list]:
        """
        Full training loop

        Args:
            save_dir: Directory to save checkpoints
            resume: Whether to resume from last checkpoint if available

        Returns:
            Training history
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        best_acc = 0.0
        start_epoch = 1

        # Check for existing checkpoint to resume from
        last_checkpoint = save_path / 'last_checkpoint.pth'
        if resume and last_checkpoint.exists():
            print(f"Found checkpoint at {last_checkpoint}, resuming training...")
            checkpoint = torch.load(last_checkpoint, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if self.scheduler and 'scheduler_state_dict' in checkpoint:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_acc = checkpoint.get('best_acc', 0.0)
            self.history = checkpoint.get('history', self.history)
            self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
            self.patience_counter = checkpoint.get('patience_counter', 0)
            print(f"Resuming from epoch {start_epoch} (best acc: {best_acc:.2f}%)")

        start_time = time.time()

        print(f"\nStarting training for {self.epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Model: {self.model.__class__.__name__}")
        print(f"Mixed Precision: {self.mixed_precision}")
        print(f"MixUp: {self.use_mixup}, CutMix: {self.use_cutmix}\n")

        for epoch in range(start_epoch, self.epochs + 1):
            print(f"\nEpoch {epoch}/{self.epochs}")
            print("-" * 50)

            # Train
            train_metrics = self.train_epoch()
            print(f"Train Loss: {train_metrics['loss']:.4f} | "
                  f"Train Acc: {train_metrics['accuracy']:.2f}%")

            # Validate
            val_metrics = self.validate()
            print(f"Val Loss: {val_metrics['loss']:.4f} | "
                  f"Val Acc: {val_metrics['accuracy']:.2f}%")

            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['accuracy'])

            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['loss'])
                else:
                    self.scheduler.step()

                current_lr = self.optimizer.param_groups[0]['lr']
                self.history['learning_rate'].append(current_lr)
                print(f"Learning Rate: {current_lr:.6f}")

            # Save best model
            if val_metrics['accuracy'] > best_acc:
                best_acc = val_metrics['accuracy']
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_metrics['accuracy'],
                    'val_loss': val_metrics['loss'],
                }
                torch.save(checkpoint, save_path / 'best_model.pth')
                print(f"✓ Saved best model (acc: {best_acc:.2f}%)")

            # Early stopping
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            if self.patience_counter >= self.early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch} epochs")
                break

            # Save last checkpoint (for resuming)
            last_checkpoint = {
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'best_acc': best_acc,
                'history': self.history,
                'best_val_loss': self.best_val_loss,
                'patience_counter': self.patience_counter,
            }
            if self.scheduler:
                last_checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
            torch.save(last_checkpoint, save_path / 'last_checkpoint.pth')

            # Save checkpoint every 10 epochs
            if epoch % 10 == 0:
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                }
                torch.save(checkpoint, save_path / f'checkpoint_epoch_{epoch}.pth')

        # Training complete
        total_time = time.time() - start_time
        print(f"\n{'='*50}")
        print(f"Training completed in {total_time / 60:.2f} minutes")
        print(f"Best validation accuracy: {best_acc:.2f}%")
        print(f"{'='*50}\n")

        return self.history

    def load_checkpoint(self, checkpoint_path: str):
        """Load model from checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Loaded checkpoint from {checkpoint_path}")

        return checkpoint
