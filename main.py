#!/usr/bin/env python3
"""
Advanced Multi-Class Image Classification Research Project

This is the main entry point for training, evaluating, and deploying deep learning models
for image classification across multiple datasets.

Research Questions:
1. How do custom CNNs compare against transfer learning approaches?
2. What is the relationship between dataset size and model performance?
3. Can attention mechanisms improve both accuracy and interpretability?
4. How well do models generalize across different visual domains?

Author: PhD Candidate
University: University of East London
"""

import argparse
import sys
from pathlib import Path
import torch
import yaml
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.utils import load_config, set_seed, get_device, setup_logger
from src.data import get_dataset, get_dataloader, get_train_transforms, get_test_transforms
from src.models import create_model, get_model_info
from src.training import Trainer, get_optimizer, get_scheduler, get_loss_function
from src.evaluation import Evaluator, plot_confusion_matrix, plot_training_history


def train_model(args):
    """Train a model"""
    print("\n" + "="*70)
    print(" ADVANCED IMAGE CLASSIFICATION - TRAINING MODE")
    print("="*70 + "\n")

    # Load configuration
    config = load_config(args.config)

    # Setup
    set_seed(config['project']['seed'])
    device = get_device(config['project'].get('device', 'cuda'))
    logger = setup_logger(log_file=f"logs/train_{args.dataset}.log")

    logger.info(f"Training on dataset: {args.dataset}")
    logger.info(f"Model type: {args.model_type}")
    logger.info(f"Device: {device}")

    # Load dataset
    print(f"\nLoading {args.dataset} dataset...")
    train_transforms = get_train_transforms(args.dataset)
    test_transforms = get_test_transforms(args.dataset)

    train_dataset = get_dataset(args.dataset, train=True, transform=train_transforms)
    val_dataset = get_dataset(args.dataset, train=False, transform=test_transforms)

    # Create dataloaders
    batch_size = config['training']['batch_size']
    num_workers = config['training'].get('num_workers', 2)  # Default 2 for Colab
    pin_memory = config['training'].get('pin_memory', False)  # Get from config (false for MPS)
    train_loader = get_dataloader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    val_loader = get_dataloader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

    print(f" Train samples: {len(train_dataset)}")
    print(f" Validation samples: {len(val_dataset)}")

    # Get dataset info
    # NOTE: MNIST is converted to 3 channels in transforms for compatibility with pretrained models
    if args.dataset == "cifar10":
        num_classes = 10
        input_channels = 3
    elif args.dataset == "mnist":
        num_classes = 10
        input_channels = 3  # Converted from grayscale in transforms
    elif args.dataset == "cifar100":
        num_classes = 100
        input_channels = 3
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    # Create model
    print(f"\nCreating {args.model_type} model...")

    if args.model_type == "custom":
        model_config = config['models']['custom_cnn']
    elif args.model_type in ["custom_no_attention", "ablation"]:
        model_config = config['models']['custom_cnn'].copy()
        model_config['use_attention'] = False  # Disable attention for ablation
    elif args.model_type == "transfer":
        model_config = {
            'model_name': args.transfer_model or 'resnet50',
            'pretrained': True,
            'freeze_backbone': False,
            'fine_tune_layers': config['models']['transfer_learning'].get('fine_tune_layers', 20)
        }
    else:
        model_config = config['models'].get(args.model_type, {})

    model = create_model(
        model_type=args.model_type,
        model_config=model_config,
        num_classes=num_classes,
        input_channels=input_channels
    )
    model = model.to(device)

    # Print model info
    model_info = get_model_info(model)
    print(f" Model: {model_info['architecture']}")
    print(f" Total parameters: {model_info['total_parameters']:,}")
    print(f" Trainable parameters: {model_info['trainable_parameters']:,}")
    print(f" Model size: {model_info['model_size_mb']:.2f} MB")

    # Setup training
    criterion = get_loss_function(
        config['training'].get('loss', 'cross_entropy'),
        label_smoothing=0.1
    )

    optimizer = get_optimizer(
        model,
        optimizer_name=config['training']['optimizer'],
        learning_rate=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )

    scheduler = get_scheduler(
        optimizer,
        scheduler_name=config['training']['scheduler'],
        epochs=config['training']['epochs']
    )

    # Training configuration
    train_config = {
        'epochs': config['training']['epochs'],
        'gradient_clip': config['training'].get('gradient_clip'),
        'mixed_precision': config['training'].get('mixed_precision', False),
        'use_mixup': config['augmentation']['advanced'].get('use_mixup', True),
        'mixup_alpha': config['augmentation']['advanced'].get('mixup_alpha', 0.2),
        'use_cutmix': config['augmentation']['advanced'].get('use_cutmix', True),
        'cutmix_alpha': config['augmentation']['advanced'].get('cutmix_alpha', 1.0),
        'aug_prob': 0.5,
        'early_stopping_patience': config['training'].get('early_stopping_patience', 15)
    }

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        scheduler=scheduler,
        config=train_config,
        logger=logger
    )

    # Train (with auto-resume from checkpoints)
    print("\nStarting training...\n")

    # CRITICAL FIX: Include seed in checkpoint path to prevent overwrites between seeds!
    seed = config['project']['seed']

    # Create unique checkpoint directory for each model AND seed
    if args.model_type == 'transfer' and args.transfer_model:
        checkpoint_dir = f'checkpoints/{args.dataset}_{args.transfer_model}_seed{seed}'
        experiment_name = f'{args.dataset}_{args.transfer_model}_seed{seed}'
    else:
        checkpoint_dir = f'checkpoints/{args.dataset}_{args.model_type}_seed{seed}'
        experiment_name = f'{args.dataset}_{args.model_type}_seed{seed}'

    history = trainer.train(save_dir=checkpoint_dir, resume=True)  # Auto-resume if checkpoint exists

    # Save history
    history_path = f'experiments/{experiment_name}_history.json'
    Path(history_path).parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)

    # Plot training history
    plot_training_history(
        history,
        save_path=f'reports/figures/{args.dataset}_{args.model_type}_history.png'
    )

    print(f"\n Training completed!")
    print(f" Checkpoints saved to: checkpoints/{args.dataset}_{args.model_type}/")
    print(f" History saved to: {history_path}")


def evaluate_model(args):
    """Evaluate a trained model"""
    print("\n" + "="*70)
    print(" ADVANCED IMAGE CLASSIFICATION - EVALUATION MODE")
    print("="*70 + "\n")

    config = load_config(args.config)
    device = get_device(config['project'].get('device', 'cuda'))

    # Load dataset
    print(f"Loading {args.dataset} test dataset...")
    test_transforms = get_test_transforms(args.dataset)
    test_dataset = get_dataset(args.dataset, train=False, transform=test_transforms)
    test_loader = get_dataloader(test_dataset, batch_size=128, shuffle=False, pin_memory=False)

    # Dataset info
    # NOTE: MNIST is converted to 3 channels in transforms for compatibility with pretrained models
    if args.dataset == "cifar10":
        num_classes = 10
        input_channels = 3
        class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                      'dog', 'frog', 'horse', 'ship', 'truck']
    elif args.dataset == "mnist":
        num_classes = 10
        input_channels = 3  # Converted from grayscale in transforms
        class_names = [str(i) for i in range(10)]
    else:
        num_classes = 10
        input_channels = 3
        class_names = None

    # Load model
    print(f"Loading model from {args.checkpoint}...")

    if args.model_type == "custom":
        model_config = config['models']['custom_cnn']
    else:
        model_config = {'model_name': args.transfer_model or 'resnet50'}

    model = create_model(
        model_type=args.model_type,
        model_config=model_config,
        num_classes=num_classes,
        input_channels=input_channels
    )

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)

    print(f" Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")

    # Evaluate
    evaluator = Evaluator(model, device, class_names)
    print("\nEvaluating model...")
    results = evaluator.evaluate(test_loader, return_predictions=True)

    # Print metrics
    metrics = results['metrics']
    print(f"\n{'='*60}")
    print(" EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"Precision (Macro): {metrics['precision_macro']*100:.2f}%")
    print(f"Recall (Macro): {metrics['recall_macro']*100:.2f}%")
    print(f"F1 Score (Macro): {metrics['f1_macro']*100:.2f}%")
    if 'auc_ovr' in metrics:
        print(f"AUC (OvR): {metrics['auc_ovr']:.4f}")

    # Plot confusion matrix
    plot_confusion_matrix(
        metrics['confusion_matrix'],
        class_names=class_names,
        save_path=f'reports/figures/{args.dataset}_{args.transfer_model if args.transfer_model else args.model_type}_seed{config["project"]["seed"]}_confusion_matrix.png',
        normalize=True
    )

    print(f"\n Confusion matrix saved to reports/figures/")

    # Save results (include seed for consistency with training)
    seed = config['project']['seed']
    if args.model_type == 'transfer' and args.transfer_model:
        results_path = f'experiments/{args.dataset}_{args.transfer_model}_seed{seed}_results.json'
    else:
        results_path = f'experiments/{args.dataset}_{args.model_type}_seed{seed}_results.json'
    with open(results_path, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        json_metrics = {k: v.tolist() if hasattr(v, 'tolist') else v
                       for k, v in metrics.items()
                       if k != 'confusion_matrix'}
        json.dump(json_metrics, f, indent=2)

    print(f" Results saved to {results_path}")


def run_experiments(args):
    """Run comprehensive experiments across datasets and models"""
    print("\n" + "="*70)
    print(" RUNNING COMPREHENSIVE EXPERIMENTS")
    print("="*70 + "\n")

    datasets = ['cifar10', 'mnist']
    models = ['custom', 'transfer']

    for dataset in datasets:
        for model_type in models:
            print(f"\n{'='*70}")
            print(f" Experiment: {dataset.upper()} + {model_type.upper()}")
            print(f"{'='*70}\n")

            # Update args
            args.dataset = dataset
            args.model_type = model_type

            try:
                train_model(args)
            except Exception as e:
                print(f"Error in experiment: {e}")
                continue

    print("\n" + "="*70)
    print(" ALL EXPERIMENTS COMPLETED")
    print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Advanced Multi-Class Image Classification',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        '--mode',
        type=str,
        default='train',
        choices=['train', 'evaluate', 'experiments'],
        help='Operation mode'
    )

    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )

    parser.add_argument(
        '--dataset',
        type=str,
        default='cifar10',
        choices=['cifar10', 'mnist', 'fashion_mnist', 'cifar100'],
        help='Dataset to use'
    )

    parser.add_argument(
        '--model-type',
        type=str,
        default='custom',
        choices=['custom', 'transfer', 'ensemble', 'custom_no_attention', 'ablation'],
        help='Type of model to use'
    )

    parser.add_argument(
        '--transfer-model',
        type=str,
        default='resnet50',
        choices=['resnet18', 'resnet34', 'resnet50', 'resnet101',
                'vgg16', 'vgg19', 'efficientnet_b0', 'mobilenet_v2'],
        help='Pretrained model for transfer learning'
    )

    parser.add_argument(
        '--checkpoint',
        type=str,
        help='Path to model checkpoint for evaluation'
    )

    args = parser.parse_args()

    # Create directories
    Path('checkpoints').mkdir(exist_ok=True)
    Path('experiments').mkdir(exist_ok=True)
    Path('logs').mkdir(exist_ok=True)
    Path('reports/figures').mkdir(parents=True, exist_ok=True)

    # Run mode
    if args.mode == 'train':
        train_model(args)
    elif args.mode == 'evaluate':
        if not args.checkpoint:
            print("Error: --checkpoint required for evaluation mode")
            sys.exit(1)
        evaluate_model(args)
    elif args.mode == 'experiments':
        run_experiments(args)


if __name__ == "__main__":
    main()
