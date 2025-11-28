"""
Run experiments with TWO-TIER backup system:
1. Permanent Drive: Completed experiments (never re-backed up)
2. Temporary Backups: In-progress experiments only

Usage:
  python run_experiments_with_permanent_backup.py
  python run_experiments_with_permanent_backup.py --permanent-drive /content/drive/MyDrive/permanent_backup
  python run_experiments_with_permanent_backup.py --force
  python run_experiments_with_permanent_backup.py --start-from mnist_vgg16_seed123
"""

import subprocess
import sys
import os
from pathlib import Path
import json
from datetime import datetime
import argparse
import shutil
import threading
import time

# Parse command-line arguments
parser = argparse.ArgumentParser(description='Run multi-seed experiments with permanent backup')
parser.add_argument('--force', action='store_true', help='Force rerun completed experiments')
parser.add_argument('--start-from', type=str, default=None, help='Resume from specific experiment')
parser.add_argument('--permanent-drive', type=str,
                    default='/content/drive/MyDrive/permanent_image_classifier_backup',
                    help='Path to permanent backup drive')
parser.add_argument('--temp-backup', type=str,
                    default='/content/drive/MyDrive/image_classifier_backup',
                    help='Path to temporary backup drive (for in-progress)')
parser.add_argument('--backup-interval', type=int, default=10,
                    help='Backup interval in minutes (default: 10)')
args = parser.parse_args()

# Global flag for backup thread
backup_thread_running = True

# Configuration
DATASETS = ['mnist', 'cifar10']
MODELS = {
    'custom': None,
    'transfer': ['resnet50', 'efficientnet_b0', 'vgg16', 'mobilenet_v2']
}
SEEDS = [42, 123, 456]

print("="*80)
print("  MULTI-SEED EXPERIMENTAL SUITE WITH TWO-TIER BACKUP")
print("="*80)
print(f"\nBackup Configuration:")
print(f"  Permanent Drive: {args.permanent_drive}")
print(f"  Temporary Backups: {args.temp_backup}")
print(f"  Auto-Backup Interval: Every {args.backup_interval} minutes ⏰")
print(f"\nExperiments: {len(DATASETS)} datasets × {sum(len(v) if v else 1 for v in MODELS.values())} models × {len(SEEDS)} seeds")
print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80 + "\n")


def restore_from_permanent_drive():
    """Restore completed experiments from permanent drive to local instance"""
    permanent_drive = Path(args.permanent_drive)

    if not permanent_drive.exists():
        print(f"⚠️  Permanent drive not found at {permanent_drive}")
        print(f"   Creating new permanent drive folder...")
        permanent_drive.mkdir(parents=True, exist_ok=True)
        return

    print(f"\n📥 Restoring from permanent drive...")

    # Restore checkpoints/seeds/
    permanent_checkpoints = permanent_drive / 'checkpoints' / 'seeds'
    local_checkpoints = Path('checkpoints/seeds')

    if permanent_checkpoints.exists():
        local_checkpoints.mkdir(parents=True, exist_ok=True)

        restored = 0
        for exp_dir in permanent_checkpoints.iterdir():
            if exp_dir.is_dir():
                target = local_checkpoints / exp_dir.name
                if not target.exists():
                    print(f"   📦 Restoring {exp_dir.name}")
                    shutil.copytree(exp_dir, target)
                    restored += 1

        print(f"   ✅ Restored {restored} completed experiments from permanent drive")

    # Restore experiments/seeds/
    permanent_experiments = permanent_drive / 'experiments' / 'seeds'
    local_experiments = Path('experiments/seeds')

    if permanent_experiments.exists():
        local_experiments.mkdir(parents=True, exist_ok=True)

        for json_file in permanent_experiments.glob('*.json'):
            target = local_experiments / json_file.name
            if not target.exists():
                shutil.copy2(json_file, target)

        print(f"   ✅ Restored experiment results from permanent drive")


def move_to_permanent_drive(exp_name):
    """Move completed experiment to permanent drive"""
    permanent_drive = Path(args.permanent_drive)
    permanent_drive.mkdir(parents=True, exist_ok=True)

    print(f"\n💾 Moving {exp_name} to permanent drive...")

    # Move checkpoint
    source_checkpoint = Path(f'checkpoints/seeds/{exp_name}')
    target_checkpoint = permanent_drive / 'checkpoints' / 'seeds' / exp_name

    if source_checkpoint.exists():
        target_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        if target_checkpoint.exists():
            shutil.rmtree(target_checkpoint)
        shutil.move(str(source_checkpoint), str(target_checkpoint))
        print(f"   ✅ Checkpoint moved to permanent drive")

    # Move experiment results
    for pattern in [f'{exp_name}_history.json', f'{exp_name}_results.json']:
        source_file = Path(f'experiments/seeds/{pattern}')
        if source_file.exists():
            target_file = permanent_drive / 'experiments' / 'seeds' / pattern
            target_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source_file), str(target_file))

    print(f"   ✅ Results moved to permanent drive")

    # Move confusion matrix and other figures
    permanent_figures = permanent_drive / 'reports' / 'figures'
    permanent_figures.mkdir(parents=True, exist_ok=True)

    # Check for confusion matrix with seed in name
    cm_file = Path(f'reports/figures/{exp_name}_confusion_matrix.png')
    if cm_file.exists():
        target_cm = permanent_figures / f'{exp_name}_confusion_matrix.png'
        shutil.move(str(cm_file), str(target_cm))
        print(f"   ✅ Confusion matrix moved to permanent drive")

    # Also check for history plot
    history_plot = Path(f'reports/figures/{exp_name}_history.png')
    if history_plot.exists():
        target_hist = permanent_figures / f'{exp_name}_history.png'
        shutil.move(str(history_plot), str(target_hist))
        print(f"   ✅ History plot moved to permanent drive")

    print(f"   📍 Location: {target_checkpoint}")


def backup_in_progress_only(silent=False):
    """Backup only in-progress experiments (not in permanent drive)"""
    permanent_drive = Path(args.permanent_drive)
    temp_backup = Path(args.temp_backup)

    # Get list of completed experiments in permanent drive
    completed_in_permanent = set()
    if permanent_drive.exists():
        permanent_checkpoints = permanent_drive / 'checkpoints' / 'seeds'
        if permanent_checkpoints.exists():
            completed_in_permanent = {d.name for d in permanent_checkpoints.iterdir() if d.is_dir()}

    if not silent:
        print(f"\n💾 Backing up in-progress experiments...")
        print(f"   (Skipping {len(completed_in_permanent)} experiments already in permanent drive)")

    # Create timestamped backup
    timestamp = datetime.now().strftime('%Y%m%d_%H%M')
    backup_dir = temp_backup / f'backup_{timestamp}'

    # Check if backup already exists (avoid duplicates within same minute)
    if backup_dir.exists():
        if not silent:
            print(f"   ⏭️  Backup already exists for this minute")
        return

    backup_dir.mkdir(parents=True, exist_ok=True)

    backed_up = 0

    # Backup in-progress checkpoints (root level only)
    checkpoints_dir = Path('checkpoints')
    if checkpoints_dir.exists():
        for exp_dir in checkpoints_dir.iterdir():
            if exp_dir.is_dir() and exp_dir.name != 'seeds':
                # This is in-progress
                target = backup_dir / 'checkpoints' / exp_dir.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(exp_dir, target)
                backed_up += 1

    # Backup in-progress results in experiments/ (not seeds/)
    experiments_dir = Path('experiments')
    if experiments_dir.exists():
        for json_file in experiments_dir.glob('*.json'):
            if 'seeds' not in str(json_file):
                target = backup_dir / 'experiments' / json_file.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(json_file, target)

    if not silent:
        if backed_up > 0:
            print(f"   ✅ Backed up {backed_up} in-progress experiments at {timestamp}")
        else:
            print(f"   ℹ️  No in-progress experiments to backup")

    # Clean up old temp backups (keep last 5 for more safety with 10-min intervals)
    if temp_backup.exists():
        backups = sorted([d for d in temp_backup.iterdir() if d.is_dir() and d.name.startswith('backup_')])
        if len(backups) > 5:
            for old_backup in backups[:-5]:
                if not silent:
                    print(f"   🗑️  Removing old backup: {old_backup.name}")
                shutil.rmtree(old_backup)


def auto_backup_thread():
    """Background thread that backs up in-progress experiments every N minutes"""
    global backup_thread_running

    interval_seconds = args.backup_interval * 60  # Convert minutes to seconds

    while backup_thread_running:
        time.sleep(interval_seconds)

        if not backup_thread_running:
            break

        try:
            # Silent backup (doesn't print to console during training)
            current_time = datetime.now().strftime('%H:%M:%S')
            print(f"\n⏰ [{current_time}] Auto-backup triggered...")
            backup_in_progress_only(silent=False)
        except Exception as e:
            print(f"\n⚠️  Auto-backup error: {e}")
            # Continue running even if backup fails


# Create directories
for directory in ['checkpoints', 'checkpoints/seeds', 'experiments/seeds', 'logs', 'reports/figures']:
    Path(directory).mkdir(parents=True, exist_ok=True)

# Restore from permanent drive first
restore_from_permanent_drive()

# Track results
all_results = []
failed_experiments = []
skipped_experiments = []
completed_experiments = []

experiment_num = 0
total_experiments = len(DATASETS) * len(SEEDS) * sum(len(v) if v else 1 for v in MODELS.values())

# Initial backup of in-progress
backup_in_progress_only()

# Start automatic backup thread
print(f"\n🔄 Starting automatic backup service (every {args.backup_interval} minutes)...")
backup_thread = threading.Thread(target=auto_backup_thread, daemon=True)
backup_thread.start()
print(f"✅ Backup service running in background\n")

try:
    for dataset in DATASETS:
        for model_type, transfer_models in MODELS.items():

            # Handle transfer learning models
            model_list = transfer_models if transfer_models else [None]

            for transfer_model in model_list:
                for seed in SEEDS:
                    experiment_num += 1

                    # Create experiment name
                    model_name = transfer_model if transfer_model else 'custom'
                    exp_name = f"{dataset}_{model_name}_seed{seed}"

                    print("\n" + "="*80)
                    print(f"EXPERIMENT {experiment_num}/{total_experiments}: {exp_name}")
                    print("="*80)

                    # Skip experiments before start-from point
                    if args.start_from:
                        if exp_name != args.start_from:
                            print(f"⏭️  SKIPPING - Waiting for {args.start_from}")
                            continue
                        else:
                            print(f"▶️  STARTING FROM HERE (--start-from {args.start_from})")
                            args.start_from = None

                    # CHECK IF ALREADY COMPLETED
                    if not args.force:
                        # Check permanent drive first
                        permanent_checkpoint = Path(args.permanent_drive) / 'checkpoints' / 'seeds' / exp_name
                        permanent_results = Path(args.permanent_drive) / 'experiments' / 'seeds' / f'{exp_name}_results.json'

                        if permanent_checkpoint.exists() or permanent_results.exists():
                            print(f"✅ SKIPPING - Found in permanent drive")
                            print(f"   Location: {permanent_checkpoint}")
                            skipped_experiments.append(exp_name)
                            continue

                        # Check local seeds/ folder
                        checkpoint_in_seeds = f'checkpoints/seeds/{exp_name}'
                        results_in_seeds = f'experiments/seeds/{exp_name}_results.json'

                        checkpoint_complete = False
                        if os.path.exists(checkpoint_in_seeds):
                            if (os.path.exists(f'{checkpoint_in_seeds}/best_model.pth') or
                                os.path.exists(f'{checkpoint_in_seeds}/best_checkpoint.pth')):
                                checkpoint_complete = True
                                print(f"✅ SKIPPING - Found completed checkpoint locally")

                        results_complete = os.path.exists(results_in_seeds)
                        if results_complete and not checkpoint_complete:
                            print(f"✅ SKIPPING - Found results locally")

                        if checkpoint_complete or results_complete:
                            skipped_experiments.append(exp_name)
                            continue

                        # Check if in-progress
                        checkpoint_in_root = f'checkpoints/{exp_name}'
                        if os.path.exists(checkpoint_in_root):
                            if os.path.exists(f'{checkpoint_in_root}/last_checkpoint.pth'):
                                print(f"🔄 RESUMING - Found in-progress checkpoint")

                    # Update seed in config temporarily
                    import yaml

                    config_file = 'config_mac.yaml' if os.path.exists('config_mac.yaml') else 'config.yaml'

                    with open(config_file, 'r') as f:
                        config = yaml.safe_load(f)

                    original_seed = config['project']['seed']
                    config['project']['seed'] = seed

                    # Memory optimizations for Colab/CUDA
                    if config.get('project', {}).get('device') == 'cuda':
                        config['training']['num_workers'] = 2
                        config['training']['batch_size'] = 32
                        config['training']['val_batch_size'] = 32
                        config['training']['pin_memory'] = False
                        config['training']['gradient_accumulation_steps'] = 4

                    # Save temporary config
                    temp_config = f'config_seed{seed}.yaml'
                    with open(temp_config, 'w') as f:
                        yaml.dump(config, f)

                    # Build command
                    cmd = [
                        sys.executable, 'main.py',
                        '--mode', 'train',
                        '--dataset', dataset,
                        '--model-type', model_type,
                        '--config', temp_config
                    ]

                    if transfer_model:
                        cmd.extend(['--transfer-model', transfer_model])

                    try:
                        # Run training
                        print(f"Starting training...")
                        result = subprocess.run(cmd, capture_output=False, text=True, timeout=10800)

                        # Check for best model and run evaluation
                        checkpoint_dir = f'checkpoints/{exp_name}'
                        best_model_path = f'{checkpoint_dir}/best_model.pth'
                        history_file = f'experiments/{exp_name}_history.json'
                        results_file = f'experiments/{exp_name}_results.json'

                        # Run evaluation if training produced a best model (creates results.json)
                        if os.path.exists(best_model_path) and not os.path.exists(results_file):
                            print(f"📊 Running evaluation on best model...")
                            eval_cmd = [
                                sys.executable, 'main.py',
                                '--mode', 'evaluate',
                                '--dataset', dataset,
                                '--model-type', model_type,
                                '--config', temp_config,
                                '--checkpoint', best_model_path
                            ]
                            if transfer_model:
                                eval_cmd.extend(['--transfer-model', transfer_model])

                            try:
                                eval_result = subprocess.run(eval_cmd, capture_output=False, text=True, timeout=1800)
                                print(f"✓ Evaluation completed")
                            except Exception as eval_e:
                                print(f"⚠️  Evaluation failed: {eval_e}")

                        if os.path.exists(results_file) or os.path.exists(history_file) or os.path.exists(best_model_path):
                            print(f"✓ {exp_name} completed successfully")
                            completed_experiments.append(exp_name)

                            # Move results to seeds/ directory first
                            if os.path.exists(history_file):
                                new_path = f'experiments/seeds/{exp_name}_history.json'
                                os.rename(history_file, new_path)

                            if os.path.exists(results_file):
                                new_path = f'experiments/seeds/{exp_name}_results.json'
                                os.rename(results_file, new_path)

                                # Load and track results
                                with open(new_path, 'r') as f:
                                    exp_results = json.load(f)
                                    exp_results['experiment'] = exp_name
                                    exp_results['dataset'] = dataset
                                    exp_results['model'] = model_name
                                    exp_results['seed'] = seed
                                    all_results.append(exp_results)

                            # Move checkpoint to seeds/
                            checkpoint_dir = f'checkpoints/{exp_name}'
                            if os.path.exists(checkpoint_dir):
                                new_checkpoint_dir = f'checkpoints/seeds/{exp_name}'
                                os.makedirs(os.path.dirname(new_checkpoint_dir), exist_ok=True)
                                if os.path.exists(new_checkpoint_dir):
                                    shutil.rmtree(new_checkpoint_dir)
                                os.rename(checkpoint_dir, new_checkpoint_dir)

                            # Move to PERMANENT DRIVE
                            move_to_permanent_drive(exp_name)

                            # Backup in-progress only
                            backup_in_progress_only()

                        else:
                            print(f"✗ {exp_name} failed")
                            failed_experiments.append(exp_name)

                    except subprocess.TimeoutExpired:
                        print(f"✗ {exp_name} timed out")
                        failed_experiments.append(exp_name)

                    except Exception as e:
                        print(f"✗ {exp_name} error: {e}")
                        failed_experiments.append(exp_name)

                    finally:
                        # Clean up temp config
                        if os.path.exists(temp_config):
                            os.remove(temp_config)

finally:
    # Stop backup thread
    print("\n🛑 Stopping automatic backup service...")
    backup_thread_running = False
    if 'backup_thread' in locals():
        backup_thread.join(timeout=5)

# Final backup
backup_in_progress_only()

# Save all results
results_summary_file = 'experiments/seeds/all_results.json'
with open(results_summary_file, 'w') as f:
    json.dump(all_results, f, indent=2)

print("\n" + "="*80)
print("  MULTI-SEED EXPERIMENTS COMPLETE")
print("="*80)
print(f"\nTotal Experiments: {total_experiments}")
print(f"  ✅ Skipped (already complete): {len(skipped_experiments)}")
print(f"  ✅ Completed (this run): {len(completed_experiments)}")
print(f"  ❌ Failed: {len(failed_experiments)}")
print(f"  📊 Overall Progress: {len(skipped_experiments) + len(completed_experiments)}/{total_experiments} ({100*(len(skipped_experiments) + len(completed_experiments))/total_experiments:.1f}%)")

if skipped_experiments:
    print(f"\n✅ Skipped Experiments (already complete):")
    for exp in skipped_experiments[:5]:
        print(f"  - {exp}")
    if len(skipped_experiments) > 5:
        print(f"  ... and {len(skipped_experiments) - 5} more")

if completed_experiments:
    print(f"\n✅ Completed This Run:")
    for exp in completed_experiments:
        print(f"  - {exp}")

if failed_experiments:
    print(f"\n❌ Failed Experiments:")
    for exp in failed_experiments:
        print(f"  - {exp}")

print(f"\n💾 Backup Summary:")
print(f"  Permanent Drive: {args.permanent_drive}")
print(f"  Completed Experiments: {len(completed_experiments)} moved to permanent")
print(f"  Temporary Backups: {args.temp_backup} (in-progress only)")

print(f"\nResults saved to: {results_summary_file}")
print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if len(skipped_experiments) + len(completed_experiments) == total_experiments:
    print("\n🎉 ALL EXPERIMENTS COMPLETE!")
    print("Run 'python analyze_seed_results.py' to generate statistical analysis")
else:
    remaining = total_experiments - len(skipped_experiments) - len(completed_experiments) - len(failed_experiments)
    print(f"\n📝 {remaining} experiments remaining")
    print("Rerun this script to continue")

print("="*80)
