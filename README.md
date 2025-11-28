# Multi-Class Image Classification

Final report and implementation for image classification using custom CNN and transfer learning models.

## Project Overview

This project compares custom CNN architectures with transfer learning approaches on MNIST and CIFAR-10 datasets. All experiments use 3 random seeds (42, 123, 456) for statistical reliability.

## Datasets

- **CIFAR-10**: 60,000 32x32 color images across 10 classes
- **MNIST**: 70,000 28x28 grayscale handwritten digits

## Models

### Custom CNN
- Residual blocks with skip connections
- CBAM-style attention module (channel + spatial attention)
- Dropout regularization

### Transfer Learning
- ResNet50
- EfficientNet-B0
- VGG16
- MobileNetV2

All pretrained models use ImageNet weights with modified classifiers for the target datasets.

## Project Structure

```
image-classifier-final/
├── Final_Image_Classifier.ipynb   # My Main notebook (run on Google Colab)
├── main.py                        # Training/evaluation entry point
├── run_experiments_with_permanent_backup.py   # Multi-seed experiment runner
├── evaluate_completed.py          # Evaluation script
├── analyze_seed_results.py        # Statistical analysis
├── src/
│   ├── models/                    # Model architectures
│   ├── data/                      # Data loading and augmentation
│   ├── training/                  # Training loop and optimizers
│   ├── evaluation/                # Metrics and evaluation
│   └── utils/                     # Config, logging, seed utilities
├── checkpoints/                   # Saved model weights
├── experiments/                   # Experiment results (JSON)
└── reports/                       # Figures and LaTeX tables
```

## Running Experiments

The notebook is designed to run on Google Colab with GPU support.

### Full Pipeline

1. Upload and extract the project zip file
2. Mount Google Drive for auto-backup
3. Run the experiment script:
   ```
   !python run_experiments_with_permanent_backup.py
   ```
4. Evaluate completed experiments:
   ```
   !python evaluate_completed.py
   ```
5. Generate statistical analysis:
   ```
   !python analyze_seed_results.py
   ```

### Single Experiment

```bash
python main.py --mode train --dataset cifar10 --model-type transfer --transfer-model resnet50
python main.py --mode evaluate --dataset cifar10 --model-type transfer --transfer-model resnet50 --checkpoint checkpoints/cifar10_resnet50/best_model.pth
```

## Outputs

- `experiments/statistical_summary.csv` - Mean and standard deviation for all metrics
- `experiments/significance_tests.json` - Pairwise t-tests between models
- `reports/figures/*_statistical_comparison.png` - Bar charts with error bars
- `reports/results_table.tex` - LaTeX table for the report

## Requirements

- PyTorch
- torchvision
- numpy
- pandas
- matplotlib
- seaborn
- scipy
- PyYAML

## Notes

- Experiments auto-backup to Google Drive every 10 minutes
- Completed experiments are moved to a permanent backup folder
- The script automatically resumes from the last checkpoint if interrupted
