"""
DataLoader creation utilities
"""

import torch
from torch.utils.data import DataLoader, random_split


def get_dataloader(dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True):
    """
    Create a DataLoader for a dataset

    Args:
        dataset: PyTorch dataset
        batch_size: Batch size
        shuffle: Whether to shuffle the data
        num_workers: Number of worker processes for data loading
        pin_memory: Whether to use pinned memory (faster for GPU)

    Returns:
        torch.utils.data.DataLoader: DataLoader for the dataset
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )


def split_dataset(dataset, val_split=0.1, seed=42):
    """
    Split a dataset into training and validation sets

    Args:
        dataset: PyTorch dataset to split
        val_split: Fraction of data to use for validation
        seed: Random seed for reproducibility

    Returns:
        tuple: (train_dataset, val_dataset)
    """
    total_size = len(dataset)
    val_size = int(total_size * val_split)
    train_size = total_size - val_size

    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=generator
    )

    return train_dataset, val_dataset


def get_train_val_loaders(dataset, batch_size=32, val_split=0.1, num_workers=4, seed=42):
    """
    Create training and validation DataLoaders from a single dataset

    Args:
        dataset: PyTorch dataset
        batch_size: Batch size
        val_split: Fraction of data to use for validation
        num_workers: Number of worker processes
        seed: Random seed

    Returns:
        tuple: (train_loader, val_loader)
    """
    train_dataset, val_dataset = split_dataset(dataset, val_split, seed)

    train_loader = get_dataloader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = get_dataloader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader
