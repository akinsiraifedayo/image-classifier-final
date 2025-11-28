"""
Dataset loading utilities
"""

import torch
from torchvision import datasets
from pathlib import Path


def get_dataset(dataset_name, root='./data', train=True, transform=None, download=True):
    """
    Get a dataset by name

    Args:
        dataset_name: Name of the dataset ('mnist', 'cifar10', 'cifar100', etc.)
        root: Root directory for dataset storage
        train: Whether to load training or test set
        transform: Transforms to apply
        download: Whether to download if not present

    Returns:
        torch.utils.data.Dataset: The requested dataset
    """
    dataset_name = dataset_name.lower()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    if dataset_name == 'mnist':
        return datasets.MNIST(
            root=root,
            train=train,
            transform=transform,
            download=download
        )

    elif dataset_name == 'cifar10':
        return datasets.CIFAR10(
            root=root,
            train=train,
            transform=transform,
            download=download
        )

    elif dataset_name == 'cifar100':
        return datasets.CIFAR100(
            root=root,
            train=train,
            transform=transform,
            download=download
        )

    elif dataset_name == 'fashionmnist':
        return datasets.FashionMNIST(
            root=root,
            train=train,
            transform=transform,
            download=download
        )

    elif dataset_name == 'svhn':
        split = 'train' if train else 'test'
        return datasets.SVHN(
            root=root,
            split=split,
            transform=transform,
            download=download
        )

    else:
        raise ValueError(
            f"Unknown dataset: {dataset_name}. "
            f"Supported: mnist, cifar10, cifar100, fashionmnist, svhn"
        )


def get_num_classes(dataset_name):
    """
    Get the number of classes for a dataset

    Args:
        dataset_name: Name of the dataset

    Returns:
        int: Number of classes
    """
    dataset_name = dataset_name.lower()

    classes_map = {
        'mnist': 10,
        'fashionmnist': 10,
        'cifar10': 10,
        'svhn': 10,
        'cifar100': 100,
    }

    if dataset_name not in classes_map:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    return classes_map[dataset_name]


def get_input_channels(dataset_name):
    """
    Get the number of input channels for a dataset

    Args:
        dataset_name: Name of the dataset

    Returns:
        int: Number of input channels
    """
    dataset_name = dataset_name.lower()

    # Most datasets are RGB (3 channels)
    # MNIST variants are grayscale (1 channel), but we convert to 3 in transforms
    return 3
