# evaluate_completed.py - Run evaluation on completed experiments
# Generates results.json files from existing best_model.pth checkpoints
import subprocess
import sys
import shutil
import os
import yaml
from pathlib import Path

PERMANENT_DRIVE = '/content/drive/MyDrive/permanent_image_classifier_backup'

# Find all completed experiments with best_model but no results
checkpoints_dir = Path(PERMANENT_DRIVE) / 'checkpoints' / 'seeds'
experiments_dir = Path(PERMANENT_DRIVE) / 'experiments' / 'seeds'

# Ensure experiments dir exists
experiments_dir.mkdir(parents=True, exist_ok=True)

evaluated = 0
skipped = 0
failed = 0

for exp_dir in sorted(checkpoints_dir.iterdir()):
    if not exp_dir.is_dir():
        continue

    exp_name = exp_dir.name
    best_model = exp_dir / 'best_model.pth'
    results_file = experiments_dir / f'{exp_name}_results.json'

    if not best_model.exists():
        print(f"⏭️  Skipping {exp_name} - no best_model.pth")
        skipped += 1
        continue

    if results_file.exists():
        print(f"✅ Already done: {exp_name}")
        skipped += 1
        continue

    print(f"\n📊 Evaluating {exp_name}...")

    # Parse exp_name: dataset_model_seed##
    parts = exp_name.split('_')
    dataset = parts[0]
    seed_idx = next(i for i, p in enumerate(parts) if p.startswith('seed'))
    model = '_'.join(parts[1:seed_idx])
    seed = int(parts[seed_idx].replace('seed', ''))

    # Determine model type
    model_type = 'custom' if model == 'custom' else 'transfer'

    # Create temporary config with correct seed (CRITICAL!)
    config_file = 'config.yaml'
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)

    config['project']['seed'] = seed  # Set correct seed!

    temp_config = f'config_eval_seed{seed}.yaml'
    with open(temp_config, 'w') as f:
        yaml.dump(config, f)

    cmd = [
        sys.executable, 'main.py',
        '--mode', 'evaluate',
        '--dataset', dataset,
        '--model-type', model_type,
        '--config', temp_config,  # Use config with correct seed
        '--checkpoint', str(best_model),
    ]
    if model_type == 'transfer':
        cmd.extend(['--transfer-model', model])

    try:
        result = subprocess.run(cmd, capture_output=False, text=True, timeout=600)

        # Move results to permanent drive (use shutil.move for cross-device)
        local_results = Path(f'experiments/{exp_name}_results.json')
        if local_results.exists():
            shutil.move(str(local_results), str(results_file))
            print(f"✓ Saved results to {results_file}")
            evaluated += 1

            # Also move confusion matrix to permanent drive
            permanent_figures = Path(PERMANENT_DRIVE) / 'reports' / 'figures'
            permanent_figures.mkdir(parents=True, exist_ok=True)

            # Find confusion matrix (new naming with seed)
            cm_file = Path(f'reports/figures/{exp_name}_confusion_matrix.png')
            # Also check old naming pattern without seed
            cm_file_old = Path(f'reports/figures/{dataset}_{model}_confusion_matrix.png')

            if cm_file.exists():
                dest = permanent_figures / f'{exp_name}_confusion_matrix.png'
                shutil.move(str(cm_file), str(dest))
                print(f"✓ Saved confusion matrix to {dest}")
            elif cm_file_old.exists():
                dest = permanent_figures / f'{exp_name}_confusion_matrix.png'
                shutil.copy2(str(cm_file_old), str(dest))  # Copy (don't move) in case other seeds need it
                print(f"✓ Copied confusion matrix to {dest}")
        else:
            print(f"⚠️  No results file generated for {exp_name}")
            failed += 1

    except subprocess.TimeoutExpired:
        print(f"❌ Timeout evaluating {exp_name}")
        failed += 1
    except Exception as e:
        print(f"❌ Error evaluating {exp_name}: {e}")
        failed += 1
    finally:
        # Clean up temp config
        if os.path.exists(temp_config):
            os.remove(temp_config)

print("\n" + "="*60)
print("EVALUATION COMPLETE")
print("="*60)
print(f"✅ Evaluated: {evaluated}")
print(f"⏭️  Skipped: {skipped}")
print(f"❌ Failed: {failed}")
print("\nNow run: python analyze_seed_results.py")
