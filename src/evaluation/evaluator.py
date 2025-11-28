"""Model evaluator"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple
import numpy as np
from tqdm import tqdm

from .metrics import compute_metrics, plot_confusion_matrix, print_classification_report


class Evaluator:
    """
    Model evaluation with comprehensive metrics
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        class_names: Optional[list] = None
    ):
        self.model = model
        self.device = device
        self.class_names = class_names

    @torch.no_grad()
    def evaluate(
        self,
        dataloader: DataLoader,
        return_predictions: bool = False
    ) -> Dict:
        """
        Evaluate model on dataset

        Args:
            dataloader: DataLoader for evaluation
            return_predictions: Whether to return predictions

        Returns:
            Dictionary with metrics and optionally predictions
        """
        self.model.eval()

        all_preds = []
        all_labels = []
        all_probs = []

        pbar = tqdm(dataloader, desc='Evaluating')

        for inputs, labels in pbar:
            inputs = inputs.to(self.device)

            outputs = self.model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

        # Convert to numpy
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)

        # Compute metrics
        metrics = compute_metrics(
            all_labels,
            all_preds,
            all_probs,
            num_classes=len(np.unique(all_labels))
        )

        # Print report
        print_classification_report(all_labels, all_preds, self.class_names)

        result = {'metrics': metrics}

        if return_predictions:
            result['predictions'] = all_preds
            result['labels'] = all_labels
            result['probabilities'] = all_probs

        return result

    def test_time_augmentation(
        self,
        dataloader: DataLoader,
        num_augmentations: int = 5
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform test-time augmentation

        Args:
            dataloader: DataLoader for evaluation
            num_augmentations: Number of augmentations

        Returns:
            Averaged predictions and labels
        """
        self.model.eval()

        all_labels = []
        all_probs_list = []

        # Collect original predictions
        for inputs, labels in tqdm(dataloader, desc='TTA'):
            inputs = inputs.to(self.device)

            # Original prediction
            with torch.no_grad():
                outputs = self.model(inputs)
                probs = torch.softmax(outputs, dim=1)

            all_probs_list.append(probs.cpu().numpy())
            all_labels.extend(labels.numpy())

        # Average predictions
        avg_probs = np.mean(all_probs_list, axis=0)
        predictions = np.argmax(avg_probs, axis=1)

        return predictions, np.array(all_labels)
