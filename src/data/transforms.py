"""
Data augmentation and preprocessing transformations
"""

import torch
from torchvision import transforms


def get_train_transforms(dataset_name='cifar10', img_size=224):
    """
    Get training data augmentation pipeline

    Args:
        dataset_name: Name of the dataset ('mnist', 'cifar10', etc.)
        img_size: Target image size

    Returns:
        torchvision.transforms.Compose: Training transforms
    """
    if dataset_name.lower() == 'mnist':
        # MNIST is grayscale, simpler augmentation
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.Grayscale(num_output_channels=3),  # Convert to 3-channel for pretrained models
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    elif dataset_name.lower() in ['cifar10', 'cifar100']:
        # CIFAR with standard augmentation
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    else:
        # Generic RGB augmentation (ImageNet-style)
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def get_test_transforms(dataset_name='cifar10', img_size=224):
    """
    Get test/validation data preprocessing pipeline

    Args:
        dataset_name: Name of the dataset
        img_size: Target image size

    Returns:
        torchvision.transforms.Compose: Test transforms
    """
    if dataset_name.lower() == 'mnist':
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    elif dataset_name.lower() in ['cifar10', 'cifar100']:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    else:
        # Generic RGB normalization
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
